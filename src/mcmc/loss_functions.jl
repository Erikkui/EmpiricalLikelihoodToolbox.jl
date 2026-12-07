# Loss functions: raw callables `loss( sim, obs, cov_factorization )` returning the unscaled,
# unstandardized loss ℓ ≥ 0 (smaller is a better fit). Sign convention as in the generalized
# posterior π_T(θ | x) ∝ exp{ -ℓ(θ; x) / T } π(θ): the inference methods return the log-likelihood
# term -ℓ/T, negating once after `scale_loss`, which applies standardization and `inverse_scaling`
# (= 1/T) to ℓ (see src/inference/).
@kwdef struct LogLikelihood
    scaling_parameter::Float64 = 1.0
    inverse_scaling::Float64 = 1.0/scaling_parameter
end

function LogLikelihood( scaling_parameter::Real )
    scaling = Float64( scaling_parameter )
    inverse_scaling = 1.0/Float64( scaling_parameter )
    return LogLikelihood( scaling, inverse_scaling )
end

# ℓ = ½ (x - x*)ᵀ Σ⁻¹ (x - x*): minus the Gaussian log-likelihood, up to its normalizing constant.
function (loss::LogLikelihood)( x::AbstractVector, x_star::AbstractVector, cov_factorization )
    delta = x - x_star
    ell = 0.5*dot( delta, cov_factorization \ delta )
    return ell
end


@kwdef struct RobustChamfer
    scaling_parameter::Float64 = 1.0
    inverse_scaling::Float64 = 1/scaling_parameter
end

function RobustChamfer( scaling_parameter::Real )
    scaling = Float64( scaling_parameter )
    inverse_scaling = 1.0/scaling
    return RobustChamfer( scaling, inverse_scaling )
end

# ℓ = Σ_k ρ_k: the sum of the Chamfer distances ρ(x̃, ỹ) in the summary (one per neighbour index k).
# The summary already compares observed and simulated points, so x_star and cov_factorization are unused.
function (loss::RobustChamfer)( x::AbstractVector, x_star::AbstractVector, cov_factorization )
    ell = sum( x )
    return ell
end


# Apply the target's standardization (only if requested in the options) and then the loss's
# `inverse_scaling` (1/T) to a raw loss value ℓ. Returns ℓ/T (standardized if requested), still a
# loss: the caller negates it to get the log-likelihood term.
function scale_loss( loss, raw_value, target )
    scaled_value = raw_value
    if target.options.standardize
        scaled_value = standardize( scaled_value, target.standardization_mean, target.standardization_sd )
    end
    scaled_value *= loss.inverse_scaling
    return scaled_value
end

# Compact, stable text for a loss, used in the inference methods' `show`: `LogLikelihood(2.0)`.
function _loss_string( loss::Union{LogLikelihood, RobustChamfer} )
    loss_name = nameof( typeof( loss ) )
    return "$(loss_name)($(loss.scaling_parameter))"
end
_loss_string( loss ) = string( loss )


# Energy-score correction of the averaged GSL loss (draft eq. 3), applied only with
# options.apply_debias. `sim_statistics` holds the R simulated summaries of one evaluation, one per
# column. Subtracts half the mean loss between the R/2 disjoint pairs (S_{2i-1}, S_{2i}):
#     ℓ = (1/R) Σ_r loss( S_r, m ) − ½ (2/R) Σ_i loss( S_{2i-1}, S_{2i} ).
# For LogLikelihood, E[ loss( S_r, m ) ] = ½ (s̄ - m)ᵀ Σ⁻¹ (s̄ - m) + ½ tr( Σ⁻¹ Σ_θ ) and
# E[ loss( S_{2i-1}, S_{2i} ) ] = tr( Σ⁻¹ Σ_θ ), with s̄ and Σ_θ the mean and covariance of the
# simulated summary at θ: the correction removes the simulator variance term, which otherwise makes
# under-dispersed simulators look better. Runs before standardization; TargetData halves the
# training mean for it.
function apply_debias( loss, sim_statistics, loss_function, target, rng::AbstractRNG = Random.default_rng() )
    if !target.options.apply_debias
        return loss
    end

    n_pairs = size( sim_statistics, 2 ) / 2 |> Int
    pair_sum = 0.0
    for pair in 1:n_pairs
        pair_sum += pair_loss( loss_function, sim_statistics, pair, target, rng )
    end

    pair_mean = pair_sum / n_pairs
    debiased_loss = loss - 0.5*pair_mean
    return debiased_loss
end

# Pair term of the correction for a loss that compares a summary with a reference (eg.
# LogLikelihood): the loss between the summaries of simulations 2i-1 and 2i (draft eq. 9).
function pair_loss( loss_function, sim_statistics, pair, target, rng )
    statistic_odd = @view sim_statistics[ :, 2*pair - 1 ]
    statistic_even = @view sim_statistics[ :, 2*pair ]
    value = loss_function( statistic_odd, statistic_even, target.cov_factorization )
    return value
end

# Pair term for RobustChamfer: its summary already compares two clouds and the loss sums it, so the
# pair term is Σ_k ρ_k( y_{2i-1}, y_{2i} ), the summary computed between the two simulations
# themselves (two-container form; TargetData checks that every summary has it). The index sets are
# chosen as in calculate_simulated_statistics. Uses buffers.simulation_statistic, free after the
# cross term.
function pair_loss( loss_function::RobustChamfer, sim_statistics, pair, target, rng )
    buffers = target.buffers
    options = target.options
    summaries = target.summary_statistics
    resampler = options.resampling_type
    n_summaries = options.n_summaries
    index_cache = buffers.index_cache
    resample_buffer = buffers.mcmc_buffer
    pair_statistic = buffers.simulation_statistic

    simulation_odd = buffers.simulation_containers[ 2*pair - 1 ]
    simulation_even = buffers.simulation_containers[ 2*pair ]

    if n_summaries <= 1 && isa( resampler, LengthPreservingSampler )
        view_in = @view resample_buffer[ :, 1 ]
        summaries( view_in, index_cache, index_cache, simulation_odd, simulation_even, buffers )
    else
        for ii in 1:n_summaries
            view_in = @view resample_buffer[ :, ii ]
            x_inds, y_inds = resampler( target.data, options, index_cache, rng )
            summaries( view_in, x_inds, y_inds, simulation_odd, simulation_even, buffers )
        end
    end
    mean!( pair_statistic, resample_buffer )

    value = loss_function( pair_statistic, target.obs_mean, target.cov_factorization )
    return value
end
