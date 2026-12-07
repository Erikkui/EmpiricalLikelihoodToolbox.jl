using EmpiricalLikelihoodToolbox
using Test
using Random
using LinearAlgebra
using Statistics
using StableRNGs
using Distributions

using EmpiricalLikelihoodToolbox:
    DataContainer, BufferContainer, MCMCState, ResultsBuffer,
    calculate_diffs, calculate_diffs!, recursive_welford!, regularized_cholesky,
    donsker_covariance, contract, contract!, invcdf, standardize,
    update_model_parameters, initial_state, solve_model!, create_simulated_data,
    calculate_simulated_statistics, fit_scaling, apply_scaling!,
    empcdf_raw, empcdf_raw!, empcdf_kernelsmoothed, empcdf_kernelsmoothed!, resolve_ecdf,
    empcdf_kernelsmoothed_adaptive!, silverman_bandwidth,
    chamfer_distance, chamfer_distance!,
    _bin_select, _calculate_bin_bounds, create_bins,
    resample_sizes, get_index_size,
    allocate_buffer, get_summary_length, required_diff_order, generate_stat_name,
    finalize_summary, get_bin_quantity, calculate_summary_statistic!,
    StandardECDFMultiDimensional, StandardECDFDiffMultiDimensional,
    evaluate_log_prior, evaluate_single_prior, evaluate_log_target,
    allocate_buffers, initialize_datacontainer, train_target, compute_log_path, scale_loss,
    AbstractResampler, LengthPreservingSampler, LengthChangingSampler, ResultsBuffer,
    TwoSetSummary, ChamferECDFSummary, step!

"Deterministic 1xN row vector of Float64, the shape every model's `solve_model` returns."
row(v) = reshape(Float64.(collect(v)), 1, :)

"""
A deterministic random walk. Use wherever a summary needs *non-degenerate* data: derivative-based
neighbour summaries (ID/IDDiff) collapse on a linear ramp, because a constant derivative makes every
pairwise distance zero and every intrinsic-dimension ratio non-finite.
"""
wiggly(n::Int; seed::Int = 17) = row(cumsum(randn(StableRNG(seed), n)))

"""
    make_options(; N_obs, kwargs...)

`MethodsOptions` with test-friendly defaults: quiet, few resamplings, deterministic resampler.
"""
make_options(; N_obs::Int, kwargs...) =
    MethodsOptions(; N_obs = N_obs, verbose = false, training_resamplings = 50,
                     bins_resamplings = 10, kwargs...)

"""
    make_container(data; kwargs...)

A bare `DataContainer` over `data` with no derivative data. For summaries that need derivatives or
allocated buffers, go through `make_target` instead.
"""
function make_container(data::AbstractMatrix{Float64}; kwargs...)
    opts = make_options(; N_obs = size(data, 2), kwargs...)
    no_differences = Vector{Matrix{Float64}}(undef, 0)
    return DataContainer(observations = data, differences = no_differences, options = opts)
end

"""
    make_target(data, stats...; priors=nothing, model=NormalModel(), kwargs...)

Build a `TargetData` the same way the real pipeline does. The model supplies `dt_obs` (1.0 by
default), the time step of the derivative summaries, and is the one `mcmcrun(target, opts)` runs. Always construct the summary statistics
fresh at the call site: `finalize_summary` binds a summary instance to one `BufferContainer`, so a
shared instance would alias buffers across tests.
"""
function make_target(data::AbstractMatrix{Float64}, stats...;
                     priors = nothing, model = NormalModel(), kwargs...)
    opts = make_options(; N_obs = size(data, 2), kwargs...)
    return TargetData(data, JointSummaryStatistics(stats...), opts, model; priors = priors)
end

"Every concrete simulation model, with parameters left at their defaults."
all_models() = (
    Lorenz63Model(), OUModel(), NormalModel(),
    BlowflyModel(), NegExpModel(), RickerModel(),
)

"Models whose parameters can be updated, i.e. those usable as an MCMC target."
updatable_models() = (
    Lorenz63Model(), OUModel(), NormalModel(), BlowflyModel(), NegExpModel(), RickerModel(),
)

"""
    prepare_summary(data, stat; dt_obs=1.0, kwargs...) -> (stat, data_container, buffers, summary_length)

Run the parts of `TargetData` that allocate and finalize a single summary, with derivatives taken at
step `dt_obs`. Bins are auto-selected
only when the summary carries an uninitialized `bins` field, so explicitly-constructed bins survive
intact -- which is what makes hand-calculated expectations possible.
"""
function prepare_summary(data::AbstractMatrix{Float64}, stat; dt_obs::Float64 = 1.0, kwargs...)
    opts = make_options(; N_obs = size(data, 2), kwargs...)
    stats = (stat,)
    diff_orders = map(required_diff_order, stats)
    dc = initialize_datacontainer(data, opts, diff_orders, dt_obs)
    # `data` is not embedded here, so the raw series and the observations are the same matrix
    buffers, dc, len = allocate_buffers(stats, data, dc, opts, diff_orders)

    if hasproperty(stat, :bins) && isnothing(getproperty(stat, :bins))
        stat = create_bins(dc, stat, opts, buffers.index_cache)
    end

    return finalize_summary(stat, dc, buffers), dc, buffers, len
end

"""
    summarize(data, stat; kwargs...) -> Vector{Float64}

`prepare_summary` followed by one training-mode evaluation. The index sets come from the configured
resampler, because every summary buffer is sized from `resample_sizes` -- passing the full cache to a
length-changing resampler's buffers would be a dimension mismatch. Under `NoResampling` the split is
the whole cache, twice.
"""
function summarize(data::AbstractMatrix{Float64}, stat; kwargs...)
    stat, dc, buffers, len = prepare_summary(data, stat; kwargs...)
    x_inds, y_inds = dc.options.resampling_type(dc, dc.options, buffers.index_cache)
    out = fill(NaN, len)
    calculate_summary_statistic!(out, stat, x_inds, y_inds, dc, buffers)
    return out
end

"""
    with_priors(target, priors)

Copy a `TargetData` changing only its priors, so two losses can be compared with an identical
likelihood term. Rebuilding via `make_target` would re-run the randomized training and change
`obs_mean`/`cov_factorization` too.
"""
with_priors(t::TargetData, priors) = TargetData(
    t.data, t.summary_statistics, priors, t.options, t.buffers,
    t.obs_mean, t.cov_factorization, t.summary_length,
    t.standardization_mean, t.standardization_sd, t.model,
)

# A model with real active_parameters but no solve_model/step! method, for proving a prior of
# -Inf short-circuits evaluate_log_target before any simulation is attempted (accessing
# active_parameters, to resolve the log-prior, is not itself "touching" the model).
struct NeverSimulatedModel <: AbstractSimulationModel
    active_parameters::Tuple{Vararg{Symbol}}
end

# A model whose loss throws part-way through a chain, for exercising mcmcrun's recovery path.
struct ExplodingModel <: AbstractSimulationModel
    p1::Float64
    p2::Float64
    all_parameters::Tuple{Vararg{Symbol}}
    active_parameters::Tuple{Vararg{Symbol}}
    dt_obs::Float64     # TargetData reads the derivative step from the model
end
ExplodingModel() = ExplodingModel(0.0, 0.0, (:p1, :p2), (:p1, :p2), 1.0)

const EXPLODE_AFTER = Ref(20)
const EXPLODE_CALLS = Ref(0)

function EmpiricalLikelihoodToolbox.log_likelihood!(
        method_data, ::GSL, inference_state, target, model::ExplodingModel, mcmc_options, rng)
    EXPLODE_CALLS[] += 1
    EXPLODE_CALLS[] > EXPLODE_AFTER[] && error("simulated mid-chain failure")
    return -0.5 * (model.p1^2 + model.p2^2)
end
