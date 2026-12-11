#------------Gaussian Subset Likelihood (Haario et al., 2015): the target mean/covariance are
# estimated once from the observed data (via resampling), and compared against a single simulated
# summary at each MCMC step. The `loss` is applied to the (simulated, target) summary pair.
struct GSL{L} <: AbstractInferenceMethod
    loss::L
end
GSL(; loss = LogLikelihood()) = GSL( loss )

# `GSL()` for the default loss, `GSL(RobustChamfer(1.0))` otherwise. Stable: used in file names.
function Base.show( io::IO, method::GSL )
    if method.loss == LogLikelihood()
        print( io, "GSL()" )
    else
        print( io, "GSL(", _loss_string( method.loss ), ")" )
    end
end

function train_target( ::GSL, statistics, data_container, buffer_container, options )
    training_summaries = buffer_container.training_buffer
    index_cache = buffer_container.index_cache

    resampling_type = options.resampling_type
    training_resamplings = options.training_resamplings
    cov_type = options.covariance_type

    if options.verbose
        println( "Resampling data for target mean and covariance, ndata = $(size(data_container.observations, 2))" )
        iter = ProgressBar( 1:training_resamplings, printing_delay=0.1 )
    else
        iter = 1:training_resamplings
    end

    for ii in iter
        x_inds, y_inds = resampling_type( data_container, options, index_cache )

        view_in = @view training_summaries[:, ii]
        statistics( view_in, x_inds, y_inds, data_container, buffer_container )
    end

    mean_summary = mean( training_summaries, dims=2 ) |> vec

    C = nothing
    if cov_type == :cov
        C = cov( training_summaries' )
    elseif cov_type == :donsker
        ndata = size( data_container.observations, 2 )
        C = donsker_covariance( mean_summary, ndata )
    else
        throw( ArgumentError( "Unknown covariance_type $(cov_type). Must be :cov or :donsker." ) )
    end

    return mean_summary, C, training_summaries
end

# GSL's target covariance is fixed for the whole run, so it is factorized once here.
finalize_target_covariance( ::GSL, cov_mat, summary_length ) = regularized_cholesky( cov_mat )

# GSL needs no extra buffer, except with apply_debias: then it keeps the n_loss_evals simulated
# summaries of one evaluation, one per column, for the pair term (see apply_debias).
allocate_method_buffer( ::GSL, summary_length ) = Matrix{Float64}( undef, 0, 0 )

function allocate_method_buffer( gsl::GSL, summary_length, options )
    if options.apply_debias
        method_buffer = zeros( summary_length, options.n_loss_evals )
    else
        method_buffer = allocate_method_buffer( gsl, summary_length )
    end
    return method_buffer
end

# Standardization is calibrated from the spread of losses across training_summaries. NoResampling
# is deterministic, so every training draw is identical (the loop runs training_resamplings times
# over the same fixed indices) - the resulting spread is degenerate (zero variance), so
# standardization is meaningless and disallowed under NoResampling.
#
# apply_debias pairs the n_loss_evals simulations, so it needs an even number of at least 2. Which
# summaries the RobustChamfer correction accepts is checked in TargetData (_check_debias_summaries).
function check_method_options( gsl::GSL, options )
    if options.resampling_type isa NoResampling && options.standardize
        throw( ArgumentError( "standardize=true is not supported with NoResampling (no variability to standardize against)." ) )
    end
    if options.apply_debias
        n_loss_evals = options.n_loss_evals
        if n_loss_evals < 2 || isodd( n_loss_evals )
            throw( ArgumentError( "apply_debias=true needs an even n_loss_evals ≥ 2 (the simulations are paired), got $(n_loss_evals)." ) )
        end
    end
    return nothing
end

# Simulate once (or n_loss_evals = R times, averaging), and compare against the fixed target
# mean/covariance estimated once from the observed data (see train_target/TargetData). Returns the
# log-likelihood term -ℓ/T with ℓ = (1/R) Σ_r loss( ỹ^(r) ). With apply_debias, ℓ also subtracts
# half the mean loss between the R/2 disjoint pairs of simulated summaries (draft eq. 3; see
# apply_debias). GSL keeps no per-state data (method_data is nothing).
function log_likelihood!( method_data, gsl::GSL, inference_state, target, model, mcmc_options, rng )
    loss_function = gsl.loss
    options = target.options
    summaries = target.summary_statistics
    buffers = target.buffers

    loss = 0.0

    # Index sets from their own stream, derived from the step seed (common random numbers)
    resampler_rng = _resampler_rng( rng )

    # With shared_observed_half, one observed index set for all clouds of this evaluation (copied: the
    # resampler returns views of the index cache, which the per-cloud draws reshuffle)
    shared_x_inds = nothing
    if options.shared_observed_half
        x_inds, _ = options.resampling_type( target.data, options, buffers.index_cache, resampler_rng )
        shared_x_inds = collect( x_inds )
    end

    # n_loss_evals is the number of times to evaluate the loss function on new simulations and average the result to reduce the effect of noise.
    Rsim_container_all = create_simulated_data( model, target, buffers, options, rng )
    for ii in 1:options.n_loss_evals
        Rsim_container_ii = Rsim_container_all[ii]
        # If the simulation failed (e.g. due to numerical instability) and returned NaNs, we can
        # return -Inf for the likelihood to reject this parameter proposal
        if isinf( Rsim_container_ii.observations[1] )
            return -Inf
        end

        sim_statistic = calculate_simulated_statistics( target, Rsim_container_ii, summaries, buffers, options, resampler_rng;
                                                        shared_x_inds = shared_x_inds )
        loss += loss_function( sim_statistic, target.obs_mean, target.cov_factorization )

        # sim_statistic is a shared buffer, overwritten by the next evaluation: keep a copy
        if options.apply_debias
            buffers.method_buffer[ :, ii ] .= sim_statistic
        end
    end
    loss /= options.n_loss_evals

    loss = apply_debias( loss, buffers.method_buffer, loss_function, target, resampler_rng )

    log_likelihood = -scale_loss( loss_function, loss, target )

    return log_likelihood
end
