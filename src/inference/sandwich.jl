#------------Open-faced sandwich adjustment of a GSL chain (draft, "Noise floor and data-based calibration")
"""
    sandwich_adjust( results, target; burnin, n_hessian_draws = 200, n_cross_draws = 100,
                     n_replicates = 100, n_gradient_seeds = 20, step_scale = 0.75,
                     identified_threshold = 0.05 ) -> NamedTuple

Rescale a GSL chain run below the noise floor (small T) so that its covariance matches the sandwich
covariance `H⁻¹ J H⁻¹` along the identified directions.

- `H`: curvature of the expected raw loss ℓ(θ) at the chain mean θ₀ (finite differences at ±δ, ±2δ
  along each parameter with δ = `step_scale`·sd, weighted least squares over `n_hessian_draws`
  draws; mixed differences over `n_cross_draws` draws for the off-diagonal).
- `J`: covariance of the loss gradient at θ₀ over `n_replicates` replicates of the observed data,
  drawn with the target's own resampler (eg. `MovingBlockBootstrap`). One-cloud summaries compare
  the simulations with `S(x_b)` of the replicate instead of the fixed target mean; two-cloud
  summaries see the replicate through their observed index set. The gradient is the central
  difference averaged over `n_gradient_seeds` simulation seeds, and the Monte Carlo part of `J` is
  removed with a Richardson step over the odd and even seeds. For a length-changing resampler the
  simulated index set is drawn afresh for every seed (shared by all replicates), so that only the
  observed data differ between replicates.

The samples `z = (θ - θ₀)/sd` are rescaled along the eigenvectors `v_k` of the scaled curvature
`H_z = D H D` (`D = diag(sd)`): a direction with eigenvalue `λ_k > identified_threshold · max λ`
gets the factor `c_k = min( 1, sqrt( v_kᵀ J_z v_k / λ_k² ) / sd( v_kᵀ z ) )`. The adjustment never
widens the chain and keeps its mean. A coordinate pushed past a prior bound is reflected at it.

The loss is the raw GSL loss (no standardization, no 1/T, with the energy-score correction if
`apply_debias`); `H⁻¹ J H⁻¹` does not depend on its scale. All losses at one point and seed share the
same simulations (common random numbers). Simulations are seeded from the global RNG, and the
resamplers draw from it too: call `Random.seed!` first for a reproducible result.

Samples `1:burnin` are dropped.

Returns a `NamedTuple`:
- `samples`: the adjusted samples (npar × kept).
- `raw_samples`: the kept samples before the adjustment.
- `center`, `posterior_sd`: θ₀ and the sd of the kept samples.
- `hessian`, `gradient_cov`, `sandwich_cov`: `H`, `J` and `H⁻¹ J H⁻¹` (raw loss scale).
- `directions`, `eigenvalues`, `identified`, `scale_factors`: `v_k`, `λ_k` (of `H_z`), which are
  identified and `c_k`.
- `T_cal`: `tr( H⁻¹ J H⁻¹ ) / tr( H⁻¹ )` on the chain's loss scale (divided by the standardization sd
  when `standardize = true`); `NaN` if `H` is not positive definite.
- `mc_fraction`: the share of `tr J` (before the Richardson step) that was Monte Carlo noise.
- `n_reflected`: the number of samples with a reflected coordinate.

Throws an `ArgumentError` for a target that is not GSL, for `n_summaries > 1`, for a `ChamferECDF`
summary (its MCMC form resamples the observed data itself), for a `burnin` that leaves fewer than
two samples, and if a simulation at a stencil point fails.
"""
function sandwich_adjust( results, target; burnin::Integer,
                          n_hessian_draws::Integer = 200, n_cross_draws::Integer = 100,
                          n_replicates::Integer = 100, n_gradient_seeds::Integer = 20,
                          step_scale::Real = 0.75, identified_threshold::Real = 0.05 )

    _check_sandwich_target( target )
    n_samples = size( results.chain, 2 )
    if !( 0 <= burnin <= n_samples - 2 )
        throw( ArgumentError( "burnin must leave at least two samples: got burnin = $(burnin) for a chain of $(n_samples)." ) )
    end
    if n_gradient_seeds < 2 || n_replicates < 2
        throw( ArgumentError( "n_gradient_seeds and n_replicates must be at least 2." ) )
    end

    raw_samples = results.chain[ :, (burnin + 1):end ]
    center = vec( mean( raw_samples, dims = 2 ) )
    posterior_sd = vec( std( raw_samples, dims = 2 ) )

    lower, upper = _prior_bounds( target )
    steps = _sandwich_steps( center, posterior_sd, lower, upper, step_scale )

    evaluator = _SandwichEvaluator( target )

    hessian = _sandwich_hessian( evaluator, center, steps, n_hessian_draws, n_cross_draws )
    gradient_cov, mc_fraction = _sandwich_gradient_cov( evaluator, center, steps, n_replicates, n_gradient_seeds )

    rescaled = _sandwich_rescale( raw_samples, center, posterior_sd, hessian, gradient_cov,
                                  lower, upper, identified_threshold )

    sandwich_cov, T_cal = _sandwich_cov_and_temperature( hessian, gradient_cov )
    if target.options.standardize
        T_cal = T_cal / target.standardization_sd
    end

    sandwich = (
        samples = rescaled.samples,
        raw_samples = raw_samples,
        center = center,
        posterior_sd = posterior_sd,
        hessian = hessian,
        gradient_cov = gradient_cov,
        sandwich_cov = sandwich_cov,
        directions = rescaled.directions,
        eigenvalues = rescaled.eigenvalues,
        identified = rescaled.identified,
        scale_factors = rescaled.scale_factors,
        T_cal = T_cal,
        mc_fraction = mc_fraction,
        n_reflected = rescaled.n_reflected,
    )
    return sandwich
end

# The adjustment needs GSL's fixed target (mean and covariance), one summary call per simulation and
# summaries that read the observed data only through the index sets they are given.
function _check_sandwich_target( target )
    method = target.options.inference_method
    if !( method isa GSL )
        throw( ArgumentError( "The sandwich adjustment needs a GSL target, got $(method)." ) )
    end
    if target.options.n_summaries != 1
        throw( ArgumentError( "The sandwich adjustment needs n_summaries = 1, got $(target.options.n_summaries)." ) )
    end
    if any( stat -> stat isa ChamferECDFSummary, target.summary_statistics.statistics )
        throw( ArgumentError( "The sandwich adjustment does not support ChamferECDF (its MCMC form resamples the observed data itself, so data replicates cannot reach it)." ) )
    end
    return nothing
end

# Bounds of the prior of every active parameter; ±Inf without a prior.
function _prior_bounds( target )
    names = target.model.active_parameters
    priors = target.priors
    lower = fill( -Inf, length( names ) )
    upper = fill( Inf, length( names ) )

    if isnothing( priors )
        return lower, upper
    end

    for (ii, name) in enumerate( names )
        if haskey( priors, name )
            lower[ii] = minimum( priors[ name ] )
            upper[ii] = maximum( priors[ name ] )
        end
    end
    return lower, upper
end

# δ_j = step_scale · sd_j, reduced so that θ₀ ± 2δ_j stays inside the prior bounds.
function _sandwich_steps( center, posterior_sd, lower, upper, step_scale )
    steps = step_scale .* posterior_sd
    for ii in eachindex( steps )
        room = min( upper[ii] - center[ii], center[ii] - lower[ii] )
        steps[ii] = min( steps[ii], 0.99 * room / 2 )
        if !( steps[ii] > 0 )
            throw( ArgumentError( "Parameter $(ii) has no room for a finite-difference step (sd = $(posterior_sd[ii]), distance to the prior bound = $(room))." ) )
        end
    end
    return steps
end



#------------Loss evaluation at one point for several observed draws

# One observed draw: the index sets of the summary call and the reference the simulated summary is
# compared with. `one_cloud_inds` (if not empty) is used for a second call whose one-cloud slices
# replace those of the first (a length-preserving resampler: one-cloud summaries read the whole
# simulation, two-cloud ones the replicate).
struct _ObservedDraw
    x_inds::Vector{Int}
    y_inds::Vector{Int}
    one_cloud_inds::Vector{Int}
    reference::Vector{Float64}
end

struct _SandwichEvaluator{T}
    target::T
    one_cloud_slices::Vector{UnitRange{Int}}
    two_cloud_slices::Vector{UnitRange{Int}}
    statistics::Matrix{Float64}     # summary_length × n_loss_evals
    scratch::Vector{Float64}
end

function _SandwichEvaluator( target )
    one_cloud_slices = UnitRange{Int}[]
    two_cloud_slices = UnitRange{Int}[]
    start_ind = 1
    for stat in target.summary_statistics.statistics
        slice = start_ind:( start_ind + stat.summary_length - 1 )
        if stat isa Union{ StandardECDFSummary, AbstractCumulativeSumSummary }
            push!( one_cloud_slices, slice )
        else
            push!( two_cloud_slices, slice )
        end
        start_ind += stat.summary_length
    end

    statistics = zeros( target.summary_length, target.options.n_loss_evals )
    scratch = zeros( target.summary_length )
    return _SandwichEvaluator( target, one_cloud_slices, two_cloud_slices, statistics, scratch )
end

# The raw GSL loss of one evaluation: (1/R) Σ_r loss( S_r, reference ), then the energy-score
# correction (if apply_debias). The same formula as log_likelihood! for GSL, before scale_loss.
function _gsl_raw_loss( sim_statistics, reference, loss_function, target, rng )
    n_loss_evals = size( sim_statistics, 2 )
    loss = 0.0
    for ii in 1:n_loss_evals
        statistic = @view sim_statistics[ :, ii ]
        loss += loss_function( statistic, reference, target.cov_factorization )
    end
    loss /= n_loss_evals

    loss = apply_debias( loss, sim_statistics, loss_function, target, rng )
    return loss
end

# Raw losses at θ for every draw, all on the same n_loss_evals simulations (seed).
function _losses_at!( losses, evaluator, params, seed, draws )
    target = evaluator.target
    buffers = target.buffers
    summaries = target.summary_statistics
    loss_function = target.options.inference_method.loss

    model = update_model_parameters( target.model, params, target.active_names )
    rng = Xoshiro( seed )
    resampler_rng = _resampler_rng( rng )
    sim_containers = create_simulated_data( model, target, buffers, target.options, rng )
    for sim_container in sim_containers
        if isinf( sim_container.observations[1] )
            throw( ArgumentError( "A simulation failed at θ = $(params) in the sandwich adjustment; the finite-difference points must stay where the model simulates (lower step_scale)." ) )
        end
    end

    for (dd, draw) in enumerate( draws )
        for (rr, sim_container) in enumerate( sim_containers )
            statistic = @view evaluator.statistics[ :, rr ]
            summaries( statistic, draw.x_inds, draw.y_inds, target, sim_container, buffers )

            if !isempty( draw.one_cloud_inds )
                inds = draw.one_cloud_inds
                summaries( evaluator.scratch, inds, inds, target, sim_container, buffers )
                for slice in evaluator.one_cloud_slices
                    statistic[ slice ] .= @view evaluator.scratch[ slice ]
                end
            end
        end
        losses[ dd ] = _gsl_raw_loss( evaluator.statistics, draw.reference, loss_function, target, copy( resampler_rng ) )
    end
    return losses
end

function _loss_at( evaluator, params, seed, draw )
    losses = zeros( 1 )
    _losses_at!( losses, evaluator, params, seed, ( draw, ) )
    loss = losses[1]
    return loss
end

# A draw as in MCMC: the full simulation against obs_mean for a length-preserving resampler, else
# one resampler draw (copied: resamplers return views of shared buffers).
function _mcmc_draw( target )
    options = target.options
    resampler = options.resampling_type
    index_cache = target.buffers.index_cache

    if resampler isa LengthPreservingSampler
        x_inds = collect( index_cache )
        y_inds = collect( index_cache )
    else
        x_inds, y_inds = resampler( target.data, options, index_cache ) .|> collect
    end

    draw = _ObservedDraw( x_inds, y_inds, Int[], copy( target.obs_mean ) )
    return draw
end

# A replicate of the observed data. The one-cloud slices of the reference become S(x_b) of the
# replicate (training form); two-cloud summaries get the replicate as their observed index set.
function _replicate_draw( evaluator )
    target = evaluator.target
    options = target.options
    resampler = options.resampling_type
    index_cache = target.buffers.index_cache

    x_b, y_b = resampler( target.data, options, index_cache ) .|> collect

    reference = copy( target.obs_mean )
    if !isempty( evaluator.one_cloud_slices )
        target.summary_statistics( evaluator.scratch, x_b, x_b, target.data, target.buffers )
        for slice in evaluator.one_cloud_slices
            reference[ slice ] .= @view evaluator.scratch[ slice ]
        end
    end

    if !( resampler isa LengthPreservingSampler )
        draw = _ObservedDraw( x_b, y_b, Int[], reference )
    elseif isempty( evaluator.two_cloud_slices )
        whole = collect( index_cache )
        draw = _ObservedDraw( whole, whole, Int[], reference )
    elseif isempty( evaluator.one_cloud_slices )
        draw = _ObservedDraw( x_b, collect( index_cache ), Int[], reference )
    else
        draw = _ObservedDraw( x_b, collect( index_cache ), collect( index_cache ), reference )
    end
    return draw
end

_unit_step( npar, ii, step ) = [ jj == ii ? step : 0.0 for jj in 1:npar ]



#------------Curvature H

function _sandwich_hessian( evaluator, center, steps, n_hessian_draws, n_cross_draws )
    npar = length( center )
    hessian = zeros( npar, npar )
    seed_offset = rand( UInt64 )
    multipliers = ( -2, -1, 1, 2 )

    # Diagonal: per draw, D_k = ℓ(θ₀ + kδ e_j) - ℓ(θ₀) on common simulations
    differences = zeros( n_hessian_draws, length( multipliers ), npar )
    for dd in 1:n_hessian_draws
        seed = seed_offset + UInt64( dd )
        draw = _mcmc_draw( evaluator.target )
        base_loss = _loss_at( evaluator, center, seed, draw )

        for jj in 1:npar, (kk, multiplier) in enumerate( multipliers )
            point = center .+ _unit_step( npar, jj, multiplier * steps[jj] )
            differences[ dd, kk, jj ] = _loss_at( evaluator, point, seed, draw ) - base_loss
        end
    end

    for jj in 1:npar
        offsets = [ multiplier * steps[jj] for multiplier in multipliers ]
        mean_differences = vec( mean( differences[ :, :, jj ], dims = 1 ) )
        variances = vec( var( differences[ :, :, jj ], dims = 1 ) )
        hessian[ jj, jj ] = _curvature_fit( offsets, mean_differences, variances )
    end

    # Off-diagonal: mixed central differences, same seed and draw at the four corners
    for ii in 1:npar, jj in (ii + 1):npar
        mixed = zeros( n_cross_draws )
        for dd in 1:n_cross_draws
            seed = seed_offset + UInt64( n_hessian_draws + dd )
            draw = _mcmc_draw( evaluator.target )
            step_i = _unit_step( npar, ii, steps[ii] )
            step_j = _unit_step( npar, jj, steps[jj] )

            loss_pp = _loss_at( evaluator, center .+ step_i .+ step_j, seed, draw )
            loss_pm = _loss_at( evaluator, center .+ step_i .- step_j, seed, draw )
            loss_mp = _loss_at( evaluator, center .- step_i .+ step_j, seed, draw )
            loss_mm = _loss_at( evaluator, center .- step_i .- step_j, seed, draw )

            mixed[ dd ] = ( loss_pp - loss_pm - loss_mp + loss_mm ) / ( 4 * steps[ii] * steps[jj] )
        end
        hessian[ ii, jj ] = mean( mixed )
        hessian[ jj, ii ] = hessian[ ii, jj ]
    end

    return hessian
end

# Weighted least squares of D(u) = g u + ½ h u² through the origin, weights 1/var; returns h.
function _curvature_fit( offsets, mean_differences, variances )
    positive = filter( >(0), variances )
    floor_variance = isempty( positive ) ? 1.0 : 1e-12 * maximum( positive )
    weights = 1 ./ max.( variances, floor_variance )

    design = hcat( offsets, 0.5 .* offsets .^ 2 )
    weighted_design = design .* weights
    normal_matrix = design' * weighted_design
    normal_rhs = weighted_design' * mean_differences
    coefficients = normal_matrix \ normal_rhs

    curvature = coefficients[2]
    return curvature
end



#------------Gradient covariance J

function _sandwich_gradient_cov( evaluator, center, steps, n_replicates, n_gradient_seeds )
    npar = length( center )
    seed_offset = rand( UInt64 )
    draws = [ _replicate_draw( evaluator ) for _ in 1:n_replicates ]

    # A replicate fixes the observed data only. The simulated index set belongs to the simulation:
    # it is drawn afresh for every seed and shared by all replicates. Kept fixed per replicate, its
    # effect on the gradient would not average out over the seeds and would be counted as data
    # variance (on L63 Chamfer this made J 1.4-3x too large).
    resampler = evaluator.target.options.resampling_type
    fresh_simulated_inds = !( resampler isa LengthPreservingSampler )

    # gradients[ b, j, s ]: central difference of replicate b along j with seed s
    gradients = zeros( n_replicates, npar, n_gradient_seeds )
    losses_plus = zeros( n_replicates )
    losses_minus = zeros( n_replicates )
    for ss in 1:n_gradient_seeds
        seed = seed_offset + UInt64( ss )

        seed_draws = draws
        if fresh_simulated_inds
            simulated_inds = _simulated_inds( evaluator.target, seed )
            seed_draws = [ _ObservedDraw( draw.x_inds, simulated_inds, draw.one_cloud_inds, draw.reference ) for draw in draws ]
        end

        for jj in 1:npar
            step = _unit_step( npar, jj, steps[jj] )
            _losses_at!( losses_plus, evaluator, center .+ step, seed, seed_draws )
            _losses_at!( losses_minus, evaluator, center .- step, seed, seed_draws )
            gradients[ :, jj, ss ] .= ( losses_plus .- losses_minus ) ./ ( 2 * steps[jj] )
        end
    end

    gradient_cov, mc_fraction = _richardson_gradient_cov( gradients )
    return gradient_cov, mc_fraction
end

# The simulated index set of one seed: the y set of a resampler draw from an RNG derived from the
# seed (separate from the simulation stream), on a copy of the index cache.
function _simulated_inds( target, seed )
    rng = Xoshiro( hash( seed, UInt64( 0x5eed ) ) )
    index_cache = copy( target.buffers.index_cache )
    _, y_inds = target.options.resampling_type( target.data, target.options, index_cache, rng )
    simulated_inds = collect( y_inds )
    return simulated_inds
end

# J from the seed-averaged gradients, with the Monte Carlo part (∝ 1/n_seeds) removed:
# J = 2 J_all - ( J_odd + J_even ) / 2.
function _richardson_gradient_cov( gradients )
    n_seeds = size( gradients, 3 )
    odd_seeds = 1:2:n_seeds
    even_seeds = 2:2:n_seeds

    gradient_all = dropdims( mean( gradients, dims = 3 ), dims = 3 )
    gradient_odd = dropdims( mean( gradients[ :, :, odd_seeds ], dims = 3 ), dims = 3 )
    gradient_even = dropdims( mean( gradients[ :, :, even_seeds ], dims = 3 ), dims = 3 )

    cov_all = cov( gradient_all )
    cov_odd = cov( gradient_odd )
    cov_even = cov( gradient_even )

    gradient_cov = 2 .* cov_all .- ( cov_odd .+ cov_even ) ./ 2
    gradient_cov = ( gradient_cov .+ gradient_cov' ) ./ 2
    mc_fraction = 1 - tr( gradient_cov ) / tr( cov_all )
    return gradient_cov, mc_fraction
end



#------------Rescaling

function _sandwich_rescale( samples, center, posterior_sd, hessian, gradient_cov, lower, upper, identified_threshold )
    scaling = Diagonal( posterior_sd )
    hessian_z = Symmetric( scaling * hessian * scaling )
    gradient_cov_z = scaling * gradient_cov * scaling

    decomposition = eigen( hessian_z )
    eigenvalues = decomposition.values
    directions = decomposition.vectors
    largest = maximum( eigenvalues )

    z_samples = ( samples .- center ) ./ posterior_sd
    npar = length( center )
    scale_factors = ones( npar )
    identified = falses( npar )

    for kk in 1:npar
        eigenvalue = eigenvalues[kk]
        direction = directions[ :, kk ]
        identified[kk] = largest > 0 && eigenvalue > identified_threshold * largest

        target_variance = dot( direction, gradient_cov_z, direction ) / eigenvalue^2
        projections = direction' * z_samples
        current_sd = std( projections )

        if identified[kk] && target_variance > 0 && current_sd > 0
            scale_factors[kk] = min( 1.0, sqrt( target_variance ) / current_sd )
        end
    end

    # z' = z + Σ_k ( c_k - 1 )( v_kᵀ z ) v_k
    shrink = directions * Diagonal( scale_factors .- 1 ) * directions'
    adjusted_z = z_samples .+ shrink * z_samples
    adjusted = center .+ posterior_sd .* adjusted_z

    n_reflected = _reflect_at_bounds!( adjusted, lower, upper )

    rescaled = (
        samples = adjusted,
        directions = directions,
        eigenvalues = eigenvalues,
        identified = identified,
        scale_factors = scale_factors,
        n_reflected = n_reflected,
    )
    return rescaled
end

# Reflect each coordinate past a bound once, then clamp; returns the number of samples changed.
function _reflect_at_bounds!( samples, lower, upper )
    n_reflected = 0
    for column in eachcol( samples )
        reflected = false
        for ii in eachindex( column )
            if column[ii] > upper[ii]
                column[ii] = 2 * upper[ii] - column[ii]
                reflected = true
            elseif column[ii] < lower[ii]
                column[ii] = 2 * lower[ii] - column[ii]
                reflected = true
            end
            column[ii] = clamp( column[ii], lower[ii], upper[ii] )
        end
        n_reflected += reflected
    end
    return n_reflected
end

# H⁻¹ J H⁻¹ and T_cal = tr( H⁻¹ J H⁻¹ ) / tr( H⁻¹ ); NaN if H is not positive definite.
function _sandwich_cov_and_temperature( hessian, gradient_cov )
    symmetric_hessian = Symmetric( hessian )
    if !isposdef( symmetric_hessian )
        npar = size( hessian, 1 )
        sandwich_cov = fill( NaN, npar, npar )
        return sandwich_cov, NaN
    end

    hessian_inverse = inv( symmetric_hessian )
    sandwich_cov = hessian_inverse * gradient_cov * hessian_inverse
    T_cal = tr( sandwich_cov ) / tr( hessian_inverse )
    return sandwich_cov, T_cal
end
