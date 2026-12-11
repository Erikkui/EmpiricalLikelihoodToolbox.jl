# Abstract types
abstract type AbstractSummaryStatistic end

abstract type AbstractInferenceMethod end

abstract type AbstractECDFSummary <: AbstractSummaryStatistic end
abstract type AbstractChamferSummary <: AbstractSummaryStatistic end
abstract type AbstractCumulativeSumSummary <: AbstractSummaryStatistic end

abstract type StandardECDFSummary <: AbstractECDFSummary end
abstract type TwoSetSummary <: AbstractECDFSummary end

abstract type CILSummary <: TwoSetSummary end
abstract type IDSummary <: TwoSetSummary end
abstract type ChamferECDFSummary <: TwoSetSummary end

abstract type AbstractSimulationModel end

# Fill the `name` field of a summary statistic, once its other fields are set
with_name( stat ) = @set stat.name = generate_stat_name( stat )


# Container structs
#------------Main options struct
Base.@kwdef struct MethodsOptions{R, F, E, IM, SC}
    axis_uniform::Symbol = :xax
    covariance_type::Symbol = :cov
    bins_resamplings::Int = 40
    resampling_type::R = RademacherSplit()
    training_resamplings::Int = 1000
    N_obs::Int = 0                  # Raw series length, filled in by TargetData from the data
    effective_N_obs::Int = N_obs    # Post-embedding, post-trim length, filled in by TargetData
    mcmc_resamplings::Int = training_resamplings
    n_summaries::Int = 1
    n_loss_evals::Int = 1
    standardize::Bool = false
    verbose::Bool = false
    ecdf_calculation_type::Symbol = :default    # :default, :kernel_smoothed
    ecdf_function::F = resolve_ecdf( ecdf_calculation_type )
    embedding_dim::E = 0
    embedding_type::Symbol = :delay    # :delay, :diff
    inference_method::IM = GSL()
    apply_debias::Bool = false
    scaling::SC = RobustScaling()    # point scaling of the clouds (src/utils/scaling.jl); fitted by TargetData
    # GSL with n_loss_evals > 1: draw the observed index set once per evaluation and share it between the
    # n_loss_evals simulated clouds (as in the draft); only the simulated index set is drawn per cloud.
    # false: every cloud gets its own observed index set.
    shared_observed_half::Bool = false
end

#------------Buffer container for non-allocating in-place computations
struct BufferContainer{S, I, M, SB, SD, ST, SC, MB}
    summary_buffers::S
    training_buffer::M
    mcmc_buffer::M
    solver::SB
    simulations::SB
    simulation_diffs::SD
    simulation_statistic::ST
    simulation_containers::SC
    index_cache::I
    method_buffer::MB    # Inference-method specific scratch space, see allocate_method_buffer
end

#------------Container for passing data, differences and options to functions
Base.@kwdef struct DataContainer{M, D, O, P}
    observations::M
    differences::D
    difference_orders::O = [0]
    options::P = MethodsOptions()
end

#------------MCMC options struct
# The noisy-likelihood options below are honoured by AM and DRAM (see src/mcmc/noisy_likelihood_policy.jl):
# - `update_interval`: the "noisy likelihood" heuristic kicks the chain (re-evaluates the current
#   loss) after this many consecutive rejections. `update_interval <= 0` disables the heuristic.
# - `discard_noisy_updates`: on a kick, instead rewind to the last known good state and repeat the step.
# - `reevaluate_current_loss`: re-evaluate the current state's loss at every step.
#   BSL and ABC are exact pseudo-marginal methods only with the heuristic off (`update_interval <= 0`)
#   and `reevaluate_current_loss = false`. ABC also needs a fixed ε: with ε adaptation
#   (`EpsilonAdaptation`, AM only), only the chain after the adaptation phase is a valid ABC-MCMC
#   chain, at the final ε (`results.epsilon`).
# - `likelihood_noise_scale`: sd of Gaussian noise added to each log-target evaluation (testing aid).
#   Under ABC ε adaptation, the recomputed current log-target does not get this noise again.
# - `loss_function`: `nothing` (default) uses the loss stored in `target.options.inference_method`
#   (ABC has no loss, so it must stay `nothing`).
#   If given, it must equal that loss, otherwise `mcmcrun` throws.
# - `early_rejection` (AM only): draw the uniform of the accept/reject step before the proposal is
#   evaluated, and skip the simulation when even the largest possible log-likelihood of the method
#   (`max_log_likelihood`) could not get the proposal accepted. Exact: a skipped proposal would have
#   been rejected. Gains come only from informative priors (with uniform priors the prior ratio is 1
#   inside the support, so nothing is skipped). It never triggers for GSL and BSL (no bound known);
#   it is off with `likelihood_noise_scale > 0`, during ABC ε adaptation, and in DRAM. Chains with it
#   on and off are bit-identical only when the per-step evaluation draws no global random numbers,
#   eg. with a `LengthPreservingSampler` (`NoResampling`, ...) and `n_summaries = 1`. The resamplers
#   use the global RNG, and `calculate_simulated_statistics` calls the resampler when
#   `n_summaries > 1` or the sampler is length-changing (eg. the default `RademacherSplit`); the
#   chains are then identical in distribution only.
Base.@kwdef struct MCMCOptions{A, G, F}
    nsteps::Int = 1000
    update_interval::Int = 50
    discard_noisy_updates::Bool = false
    reevaluate_current_loss::Bool = false
    mcmc_algorithm::A
    initial_params::G = nothing
    loss_function::F = nothing
    likelihood_noise_scale::Float64 = 0.0
    early_rejection::Bool = true
    sandwich_adjust::Bool = false    # mcmcrun calls sandwich_adjust after sampling (GSL only)
    sandwich_burnin::Int = 0         # samples dropped before the sandwich adjustment
end

#------------MCMC target
struct TargetData{C, S, P, O, B, T, OM, IC, SL, M, N}
    data::C
    summary_statistics::S
    priors::P
    options::O
    buffers::B
    obs_mean::OM
    cov_factorization::IC
    summary_length::SL
    standardization_mean::T
    standardization_sd::T
    model::M    # The simulator: mcmcrun starts from it, and its dt_obs is the step of the observed data's differences
    active_names::N    # Val( model.active_parameters ): the names as a type, so the per-step parameter update and prior are type-stable
end

# All fields but active_names, which is derived from the model
function TargetData( data, summary_statistics, priors, options, buffers, obs_mean, cov_factorization,
                     summary_length, standardization_mean, standardization_sd, model )
    return TargetData( data, summary_statistics, priors, options, buffers, obs_mean, cov_factorization,
                       summary_length, standardization_mean, standardization_sd, model,
                       Val( model.active_parameters ) )
end
