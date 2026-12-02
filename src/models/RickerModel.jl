Base.@kwdef struct RickerModel{T} <: AbstractSimulationModel
    r::Float64 = log(44.7)
    sigma::Float64 = log(0.3)
    phi::Float64 = log(10.0)
    x0::T    = 1.0 # Initial condition
    dt_obs::Float64 = 1.0
    dt_sol::Float64 = dt_obs
    active_parameters::Tuple{Vararg{Symbol}} = (:r, :sigma, :phi)
    all_parameters::Tuple{Vararg{Symbol}} = (:r, :sigma, :phi)
end


function step!(rng::AbstractRNG, m::RickerModel, n )
    # Ricker map

    r = exp( m.r )
    sigma = exp( m.sigma )
    phi = exp( m.phi )

    z_t = sigma*randn( rng )
    n = r * n * exp( -n + z_t )

    lambda = phi*n

    y_t = rand( rng, Poisson( lambda ) )

    return y_t, n
end



function solve_model!( Rsim, model::RickerModel, t_end::Float64; rng=Random.default_rng(), transient_time = 100.0, transform_log1p=false, return_hidden_states=false )
    dt_obs = model.dt_obs
    dt_sol = model.dt_sol

    end_time_total = t_end + transient_time
    steps = round(Int, end_time_total/dt_sol )

    obs_start_ind = round( Int, (transient_time+dt_obs)/dt_sol )
    obs_end_ind = steps
    obs_ind_step = round( Int, dt_obs/dt_sol )
    obs_inds = obs_start_ind:obs_ind_step:obs_end_ind

    current_state = initial_state( model )
    trajectory = zeros( 1, steps )
    trajectory[ :, 1 ] .= rand( rng, Poisson( current_state*exp(model.phi) ) )

    if return_hidden_states
        hidden_states = zeros( 1, steps )
        hidden_states[ :, 1 ] .= current_state
    end

    for ii in 2:steps
        y_t, current_state = step!( rng, model, current_state )
        trajectory[ :, ii ] .= y_t
        if return_hidden_states
            hidden_states[ :, ii ] .= current_state
        end
    end

    Rsim .= trajectory[ :, obs_inds ]

    if transform_log1p
        Rsim .= log1p.( Rsim )
    end

    if return_hidden_states
        hidden_states = hidden_states[ :, obs_inds ]
        return Rsim, hidden_states
    else
        return Rsim
    end
end

function solve_model( model::RickerModel, t_end::Float64; rng=Random.default_rng(), transient_time = 100.0, transform_log1p=false, return_hidden_states=false )
    Rsim = zeros( 1, round(Int, t_end/model.dt_obs) )
    if return_hidden_states
        Rsim, hidden_states = solve_model!( Rsim, model, t_end; rng=rng, transient_time=transient_time, transform_log1p=transform_log1p, return_hidden_states=true )
        return Rsim, hidden_states
    else
        solve_model!( Rsim, model, t_end; rng=rng, transient_time=transient_time, transform_log1p=transform_log1p )
        return Rsim
    end
end
