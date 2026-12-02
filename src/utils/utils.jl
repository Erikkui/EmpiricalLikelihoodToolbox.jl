# Calculate central differences of the data for given orders. Pads boundaries with nearest
# neighbor values to keep size constant.
function calculate_diffs(R, diff_order::Tuple{Vararg{Int}}, dt_obs::Float64)
    order_max = maximum(diff_order)
    R_diffs = Vector{Matrix{Float64}}(undef, order_max)

    # Do not mutate the input R. Use alternating buffers to avoid allocations.
    current_diff = copy(R)
    next_diff = similar(R)

    for ii in 1:order_max
        # Calculate central difference keeping size constant
        @inbounds for j in 2:(size(R, 2) - 1)
            for i in axes(R, 1)
                next_diff[i, j] = (current_diff[i, j+1] - current_diff[i, j-1]) / (2 * dt_obs)
            end
        end

        # Pad boundaries (zero-order extrapolation / nearest neighbor)
        @inbounds for i in axes(R, 1)
            next_diff[i, 1] = next_diff[i, 2]
            next_diff[i, end] = next_diff[i, end-1]
        end

        # Store if the order is requested
        if ii in diff_order
            R_diffs[ii] = copy(next_diff)
        else
            R_diffs[ii] = Matrix{Float64}(undef, 0, 0)
        end

        # Swap buffers for the next iteration (pointers only, zero allocation)
        current_diff, next_diff = next_diff, current_diff
    end

    return R_diffs
end


# Same as above but mutates the provided buffer instead of allocating new matrices.
# This is used in the MCMC loop to avoid allocations.
function calculate_diffs!( diff_buffer, R, diff_order::Tuple{Vararg{Int}}, dt_obs::Float64)
    order_max = maximum(diff_order)

    # Do not mutate the input R. Use alternating buffers to avoid allocations.
    current_diff = diff_buffer[end-1]
    next_diff = diff_buffer[end]

    current_diff .= R
    for ii in 1:order_max
        # Calculate central difference keeping size constant
        @inbounds for j in 2:(size(R, 2) - 1)
            for i in axes(R, 1)
                next_diff[i, j] = (current_diff[i, j+1] - current_diff[i, j-1]) / (2 * dt_obs)
            end
        end

        # Pad boundaries (zero-order extrapolation / nearest neighbor)
        @inbounds for i in axes(R, 1)
            next_diff[i, 1] = next_diff[i, 2]
            next_diff[i, end] = next_diff[i, end-1]
        end

        # Store if the order is requested
        if ii in diff_order
            diff_buffer[ii] .= next_diff
        end

        # Swap buffers for the next iteration (pointers only, zero allocation)
        current_diff, next_diff = next_diff, current_diff
    end

    return nothing
end


# Target levels of invcdf: equal-mass midpoints (i - 0.5)/nr spread over the range of the cdf, so the first and
# last levels never sit on the ends of the cdf, where the inverted point would lie outside the data.
function invcdf_levels( cdf, nr )
    cmin, cmax = minimum(cdf), maximum(cdf)
    return cmin .+ ( cmax - cmin ) .* ( (1:nr) .- 0.5 ) ./ nr
end

# Inverse CDF function: the points of x where cdf crosses the invcdf_levels. cont=1 interpolates linearly between
# grid points, cont=2 returns the grid point verbatim.
function invcdf( x, cdf, nr, cont=1 )::Vector{Float64}
    xi = vec(x)
    cdfi = vec(cdf)
    rr = invcdf_levels( cdfi, nr )
    r = zeros( Float64, nr )
    n_xi = length(xi)

    @inbounds for i in 1:nr

        arg = sum( rr[i] .> cdfi ) + 1
        ind = min( arg, n_xi )

        if ind == 1 || cont == 2
            r[i] = xi[ind]
        else
            r[i] = ( xi[ind] - xi[ind-1] ) / ( cdfi[ind] - cdfi[ind-1] ) *
                   ( rr[i] - cdfi[ind-1] ) + xi[ind-1]
        end
    end

    return r
end


# Recursive Welford's algorithm for online mean and covariance estimation.
# This is used in the adaptive MCMC loops to update the mean and covariance of the parameters without storing all samples.
function recursive_welford!( running_mean, running_cov, current_params, diff1, diff2, npar, ii )
    if ii == 1
        running_mean .= current_params
    else
        # diff1 = x_t - mean_{t-1}
        @inbounds for j in 1:npar
            diff1[j] = current_params[j] - running_mean[j]
        end

        # mean_t = mean_{t-1} + diff1 / t
        @inbounds for j in 1:npar
            running_mean[j] += diff1[j] / ii
        end

        # diff2 = x_t - mean_t
        @inbounds for j in 1:npar
            diff2[j] = current_params[j] - running_mean[j]
        end

        # C_t = ((t-2)/(t-1)) * C_{t-1} + (diff1 * diff2^T) / (t-1)
        weight1 = (ii - 2) / (ii - 1)
        weight2 = 1 / (ii - 1)
        @inbounds for col in 1:npar
            @inbounds for row in 1:npar
                running_cov[row, col] = weight1 * running_cov[row, col] + weight2 * diff1[row] * diff2[col]
            end
        end
    end
end


# Helper to get all parameters of a model as a NamedTuple.
function get_all_model_params(m::AbstractSimulationModel)
    npar = length(m.all_parameters)
    parameter_names = m.all_parameters
    param_values = [ getfield( m, parameter_names[ii] ) for ii in 1:npar ]
    return parameter_names, param_values
end

# Helper to get active parameters (ie. those that are being estimated) of a model as a NamedTuple.
function get_active_model_params(m::AbstractSimulationModel)
    npar = length( m.active_parameters )
    parameter_names = m.active_parameters
    param_values = [ getfield( m, parameter_names[ii] ) for ii in 1:npar ]
    return parameter_names, param_values
end

# Helper to update the parameters of a model with new values. Returns a new model instance with updated parameters.
function update_model_parameters( m::AbstractSimulationModel, new_params::AbstractVector{<:Real} )
    return update_model_parameters( m, new_params, Val( m.active_parameters ) )
end

# Same, with the active parameter names as a type (TargetData.active_names). The NamedTuple type is
# then known at compile time, so the update is type-stable. Used in the MCMC hot loop.
function update_model_parameters( m::AbstractSimulationModel, new_params::AbstractVector{<:Real},
                                  ::Val{active_params_names} ) where {active_params_names}
    npar = length( active_params_names )
    active_param_values = ntuple( ii -> new_params[ii], Val( npar ) )
    new_param_tuple = NamedTuple{ active_params_names }( active_param_values )
    m_updated = setproperties( m, new_param_tuple )
    return m_updated
end


# Get the initial state of a model.
initial_state( m::AbstractSimulationModel ) = copy( m.x0 )

# Standardize summary statistics using provided mean and standard deviation.
standardize( ss, standard_mean, standard_sd ) = ( ss .- standard_mean ) ./ standard_sd


# Clean "show" method for printing summary statistic objects without printing the entire
# structure including type signatures. This works for string() and print() commands.
function Base.show( io::IO, summary::AbstractSummaryStatistic )
    # Get the name without the {Type} brackets
    summary_type = typeof(summary)
    type_name = nameof( summary_type )

    # Get all field values as a tuple (the derived `name` is left out)
    field_values = ( something( getfield( summary, field ), "-") for field in fieldnames( summary_type ) if field !== :name )

    # Print it in the format: Name(val1, val2, ...)
    print( io, "$type_name(", join(field_values, ", "), ")")
end

# Same as above, but prints stuff prettily in the REPL
Base.show(io::IO, ::MIME"text/plain", x::AbstractSummaryStatistic) = show( io, x )

# Ridge-regularize a covariance matrix and return its inverse. Shared by GSL's one-time target
# covariance (computed once in TargetData) and BSL's per-iteration simulated covariance (computed
# fresh in log_likelihood! at every MCMC step).
function regularized_cholesky( cov_mat::AbstractMatrix{<:Real} )
    cov_mat_reg = cov_mat +
                    1e-2 * Diagonal(diag(cov_mat)) +
                    1e-6*I # Regularization to avoid singularity
    return cholesky!( Symmetric( cov_mat_reg ) )
end

function donsker_covariance( ecdf, ndata::Int )
    # Calculate the Donsker covariance matrix for a given ECDF and number of data points.

    nbin = length( ecdf )
    cov_matrix = zeros( nbin, nbin )
    inv_ndata = 1.0 / ndata

    for ii in 1:nbin
        for jj in 1:nbin
            F_i, F_j = ecdf[ii], ecdf[jj]
            min_FiFj = min( F_i, F_j )
            cov_matrix[ ii, jj ] = min_FiFj - F_i*F_j
        end
    end

    cov_matrix .*= inv_ndata

    return cov_matrix
end

function embedding!( data_out, data_in, embedding_dims, embedding_type::Symbol = :delay )
    if embedding_dims == 0 || isempty(embedding_dims)
        return copyto!( data_out, data_in )
    end

    if embedding_type == :delay
        return _delay_embedding!( data_out, data_in, embedding_dims )
    elseif embedding_type == :diff
        return _diff_embedding!( data_out, data_in, embedding_dims )
    else
        throw( ArgumentError( "Unknown embedding_type $(embedding_type). Must be :delay or :diff." ) )
    end
end

function embedding( data_in, embedding_dims, embedding_type::Symbol = :delay )
    if embedding_dims == 0 || isempty(embedding_dims)
        return data_in
    end

    if embedding_type == :delay
        return _delay_embedding( data_in, embedding_dims )
    elseif embedding_type == :diff
        return _diff_embedding( data_in, embedding_dims )
    else
        throw( ArgumentError( "Unknown embedding_type $(embedding_type). Must be :delay or :diff." ) )
    end
end

function _delay_embedding( data_in::AbstractMatrix, embedding_dims )
    size( data_in, 1 ) == 1 || throw( ArgumentError(
        "embedding is only supported for one-dimensional data (got $(size(data_in, 1)) rows); multidimensional trajectories should not be embedded." ) )
    return _delay_embedding( vec(data_in), embedding_dims )
end

function _delay_embedding!( data_out, data_in::AbstractMatrix, embedding_dims )
    size( data_in, 1 ) == 1 || throw( ArgumentError(
        "embedding is only supported for one-dimensional data (got $(size(data_in, 1)) rows); multidimensional trajectories should not be embedded." ) )
    return _delay_embedding!( data_out, vec(data_in), embedding_dims )
end

function _delay_embedding( data_in, embedding_dims )
    Nobs = length( data_in )
    max_embed = maximum( embedding_dims )
    output_dim = 1 + length( embedding_dims )
    output_length = Nobs - max_embed
    output_data = zeros( output_dim, output_length )

    _delay_embedding!( output_data, data_in, embedding_dims )
    return output_data
end

function _delay_embedding!( output_data, data_in, embedding_dims )
    Nobs = length( data_in )
    max_embed = maximum( embedding_dims )

    output_data[1, :] = data_in[ max_embed+1:end ]

    for (ii, tau) in enumerate( embedding_dims )
        start_ind = max_embed - tau + 1
        end_ind = Nobs - tau

        embedding_temp = @view data_in[ start_ind:end_ind ]
        output_data[ ii+1, :] = embedding_temp
    end

    return nothing
end

# Diff embedding: (y_t, y_t - y_{t-tau}), i.e. the series paired with its own lag-tau difference.
function _diff_embedding( data_in::AbstractMatrix, embedding_dims )
    size( data_in, 1 ) == 1 || throw( ArgumentError(
        "embedding is only supported for one-dimensional data (got $(size(data_in, 1)) rows); multidimensional trajectories should not be embedded." ) )
    return _diff_embedding( vec(data_in), embedding_dims )
end

function _diff_embedding!( data_out, data_in::AbstractMatrix, embedding_dims )
    size( data_in, 1 ) == 1 || throw( ArgumentError(
        "embedding is only supported for one-dimensional data (got $(size(data_in, 1)) rows); multidimensional trajectories should not be embedded." ) )
    return _diff_embedding!( data_out, vec(data_in), embedding_dims )
end

function _diff_embedding!( data_out, data_in, embedding_dims )
    tau = embedding_dims isa Integer ? embedding_dims : only( embedding_dims )
    tau > 0 || throw( ArgumentError( "Diff embedding requires a positive lag, got $(tau)." ) )

    Nobs = length( data_in )
    y1 = @view data_in[ tau+1:end ]
    y0 = @view data_in[ 1:Nobs-tau ]

    data_out[1, :] = y1
    data_out[2, :] = y1 .- y0

    return nothing
end

function _diff_embedding( data_in, embedding_dims )
    tau = embedding_dims isa Integer ? embedding_dims : only( embedding_dims )
    tau > 0 || throw( ArgumentError( "Diff embedding requires a positive lag, got $(tau)." ) )
    Nobs = length( data_in )
    output_data = zeros( 2, Nobs - tau )
    _diff_embedding!( output_data, data_in, embedding_dims )
    return output_data
end


# Sum each row of `input` in non-overlapping windows of `window_size` columns. One method serves
# 1-D data (a single row) and n-D data alike. The windows of row 1 are written first, then those of
# row 2, and so on, so `output[(r-1)*n_windows + w]` is the sum of row `r` over columns
# `(w-1)*window_size+1 : w*window_size`, with `n_windows = div(length(output), nrows)`. For a single
# row this is simply `output[w]`. Nothing is allocated, and no reshaping of `output` is needed.
function contract!( output::AbstractVector{<:Real}, input::AbstractMatrix{<:Real}, window_size::Int )

    nrows, ncols = size( input )

    @assert ncols > window_size  "Window size is too large for the input data."
    length( output ) % nrows == 0 || throw( DimensionMismatch(
        "output length $(length( output )) is not a multiple of the $nrows rows of input" ) )

    n_windows = div( length( output ), nrows )
    n_windows * window_size <= ncols || throw( ArgumentError( "Window size is too large for the input data." ) )

    # The checks above guarantee every index below is in bounds, so @inbounds is safe. The window
    # sum is accumulated in a register and stored once, which is several times faster than
    # read-modify-writing `output` for every element. Summation order within a window is unchanged.
    @inbounds for rr in 1:nrows, ww in 1:n_windows
        start_ind = (ww - 1) * window_size
        acc = zero( eltype( output ) )
        for cc in (start_ind + 1):(start_ind + window_size)
            acc += input[ rr, cc ]
        end
        output[ (rr - 1) * n_windows + ww ] = acc
    end

    return nothing
end

# Allocating version: returns the `nrows * div(ncols, window_size)` contracted values, laid out as
# described for `contract!`.
function contract( input::AbstractMatrix{<:Real}, window_size::Int )
    nrows, ncols = size( input )
    n_windows = div( ncols, window_size )

    @assert ncols > window_size  "Window size is too large for the input data."

    output = zeros( nrows * n_windows )
    contract!( output, input, window_size )

    return output
end

# Move the `count` smallest entries of `values` into values[1:count], in ascending order by `isless`:
# the same first `count` entries as partialsort!( values, 1:count ), whose order of the remaining
# entries differs. Selection sort, O(count * length(values)), and allocation-free, unlike
# partialsort!, which allocates scratch space on every call. Meant for small counts, eg. the
# nearest-neighbour ranks of ID / IDDiff.
function partialsort_smallest!( values::AbstractVector, count::Int )
    first_ind = firstindex( values )
    last_ind = lastindex( values )

    for target_ind in first_ind:( first_ind + count - 1 )
        min_ind = target_ind
        for candidate_ind in ( target_ind + 1 ):last_ind
            if isless( values[ candidate_ind ], values[ min_ind ] )
                min_ind = candidate_ind
            end
        end
        values[ target_ind ], values[ min_ind ] = values[ min_ind ], values[ target_ind ]
    end

    return values
end
