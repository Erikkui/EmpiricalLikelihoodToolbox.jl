# Solver for models that can be solved using Euler-Maryama.
# In-place version: writes every observed state (every dt_obs/dt_sol-th solver step, starting from
# the initial state) into the columns of Rsim, which must be model.dim × length(1:obs_every:steps).
function solve_model!( Rsim, model::AbstractSimulationModel, t_end::Float64; rng=Random.default_rng() )
    dt_obs = model.dt_obs
    dt_sol = model.dt_sol

    steps = round(Int, t_end/dt_sol)
    obs_every = round(Int, dt_obs/dt_sol)

    current_state = initial_state( model )
    Rsim[:, 1] .= current_state

    obs_column = 1
    cumulative_t = 0.0
    for ii in 2:steps
        cumulative_t += dt_sol
        current_state = step!(rng, model, current_state, dt_sol, cumulative_t)
        # Solver step ii is observed when it is in 1:obs_every:steps
        if (ii - 1) % obs_every == 0
            obs_column += 1
            Rsim[:, obs_column] .= current_state
        end
    end

    return Rsim
end

function solve_model( model::AbstractSimulationModel, t_end::Float64; rng=Random.default_rng() )
    steps = round(Int, t_end/model.dt_sol)
    obs_every = round(Int, model.dt_obs/model.dt_sol)
    n_observations = length( 1:obs_every:steps )

    Rsim = Matrix{Float64}(undef, model.dim, n_observations)
    solve_model!( Rsim, model, t_end; rng=rng )
    return Rsim
end
