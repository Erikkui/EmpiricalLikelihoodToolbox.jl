function create_simulated_data( model, target, buffers, options, rng )
    diff_orders = target.data.difference_orders
    ndata = options.N_obs
    embedding_dim = options.embedding_dim
    embedding_type = options.embedding_type
    n_loss_evals = options.n_loss_evals
    Rsim_sol_buffer = buffers.solver
    Rsim_buffer = buffers.simulations
    Rsim_diff_buffer = buffers.simulation_diffs
    Rsim_container_all = buffers.simulation_containers
    dt_obs = model.dt_obs

    for ii in 1:n_loss_evals
        Rsim_sol = Rsim_sol_buffer[ii]
        Rsim = Rsim_buffer[ii]
        Rsim_diff = Rsim_diff_buffer[ii]

        solve_model!( Rsim_sol, model, ndata*dt_obs; rng = rng )

        # If non-finite, the data is invalid; the -Inf marks it for the caller
        if !all( isfinite, Rsim_sol )
            Rsim .= -Inf
        else
            embedding!( Rsim, Rsim_sol, embedding_dim, embedding_type )
            apply_scaling!( options.scaling, Rsim )    # the constants fitted on the observed cloud
            if maximum( diff_orders ) > 0
                calculate_diffs!( Rsim_diff, Rsim, diff_orders, dt_obs )
            end
        end
    end

    return Rsim_container_all
end

# `rng` drives the resampler draws (index sets); see _resampler_rng. With `shared_x_inds` (a vector of
# observed indices), the resampler's observed set is replaced by it and only the simulated set is drawn
# (see MethodsOptions.shared_observed_half). Not used on the fast path of a length-preserving resampler.
function calculate_simulated_statistics( target, Rsim_container, summaries, buffers, options,
                                         rng::AbstractRNG = Random.default_rng(); shared_x_inds = nothing )
    resampler = options.resampling_type
    n_summaries = options.n_summaries

    resample_buffer = buffers.mcmc_buffer
    index_cache = buffers.index_cache
    sim_statistic = buffers.simulation_statistic

    if n_summaries <= 1 && isa(resampler, LengthPreservingSampler )
        view_in = @view resample_buffer[:, 1]
        summaries( view_in, index_cache, index_cache, target, Rsim_container, buffers
        )
    else
        for ii in 1:n_summaries
            view_in = @view resample_buffer[ :, ii ]
            x_inds, y_inds = resampler( target.data, options, index_cache, rng )
            if !isnothing( shared_x_inds )
                x_inds = shared_x_inds
            end
            summaries( view_in, x_inds, y_inds, target, Rsim_container, buffers )
        end
    end

    # Average the resampled summaries to get the final simulated statistic which is then
    # compared to the target statistic to calculate the loss.
    mean!( sim_statistic, resample_buffer )

    return sim_statistic
end

# The stream for the resampler draws of one evaluation, derived from the evaluation's rng without
# consuming it: the simulations are the same as without resampling, and current and proposal
# (evaluated with the same seed) get the same index sets. Xoshiro hashes the seed, so the stream is
# independent of the simulation stream.
function _resampler_rng( rng::AbstractRNG )
    stream_seed = rand( copy( rng ), UInt64 )
    resampler_rng = Xoshiro( stream_seed )
    return resampler_rng
end
