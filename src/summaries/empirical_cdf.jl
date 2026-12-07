# Every ECDF function takes a kernel bandwidth as its last argument (`NaN`: none fixed). The raw ECDF
# ignores it; the kernel-smoothed one uses it if it is finite, else the per-cloud Silverman rule.
function empcdf_raw!( out_view::AbstractVector, data, nbins::Int, bins::AbstractVector, bandwidth::Real = NaN )
    n_data = length(data)

    # Precompute the inverse to use multiplication instead of division in the loop
    # Multiplication is significantly faster on the CPU
    inv_n = 1.0 / n_data

    @inbounds for ii in 1:nbins
        b = bins[ii]
        c = 0

        @inbounds @simd for jj in eachindex(data)
            c += data[jj] <= b
        end

        out_view[ii] = c * inv_n
    end

    return out_view
end

function empcdf_raw( data::AbstractArray{<:Real}, nbins::Int, bins::Vector{Float64} )

    cdf_out = similar( bins, typeof( 1.0/first(data) ) )
    empcdf_raw!( cdf_out, data, nbins, bins )

    return cdf_out
end



# Kernel-smoothed ECDF with a Gaussian kernel of bandwidth h. A finite `bandwidth` is used as given
# (fixed once from the observed data, see `silverman_bandwidth`); `NaN` recomputes h from this cloud
# (the old, cloud-dependent rule, kept as ecdf_calculation_type = :kernel_smoothed_adaptive).
function empcdf_kernelsmoothed!(
    out_view::AbstractVector,
    data,
    nbins::Int,
    bins::AbstractVector,
    bandwidth::Real = NaN
)

    n = length(data)

    if n == 0
        fill!(out_view, 0.0)
        return nothing
    end

    if isnan( bandwidth )
        h = silverman_bandwidth( data, n )
    else
        h = bandwidth
    end
    inv_n = 1.0 / n
    inv_sqrt2 = inv( sqrt(2.0) )

    @inbounds for ii in eachindex(bins)
        b = bins[ii]
        acc = 0.0

        @inbounds @simd for jj in eachindex(data)
            z = (b - data[jj]) / h
            acc += 0.5 * (1.0 + erf(z * inv_sqrt2))
        end

        out_view[ii] = acc * inv_n
    end

    return out_view
end

function empcdf_kernelsmoothed(
    data::AbstractArray{<:Real},
    nbins::Int,
    bins::AbstractVector
)

    cdf_out = similar( bins, typeof( 1.0/first(data) ) )
    empcdf_kernelsmoothed!( cdf_out, data, nbins, bins )

    return cdf_out
end



# Silverman's rule h = 1.06 σ̂ m^(-1/5), with σ̂ the sd of `values` and m the number of values one ECDF
# call receives. Guarded against a zero sd.
function silverman_bandwidth( values, n_points::Integer )
    s = std( values, corrected=false )
    h = 1.06 * (s + 1e-12) * n_points^(-1/5) + 1e-12
    return h
end

# The kernel-smoothed ECDF that ignores the fixed bandwidth and recomputes it from every cloud.
function empcdf_kernelsmoothed_adaptive!(
    out_view::AbstractVector,
    data,
    nbins::Int,
    bins::AbstractVector,
    bandwidth::Real = NaN
)
    return empcdf_kernelsmoothed!( out_view, data, nbins, bins, NaN )
end

# The bandwidth of ECDF number `ii` of a summary: NaN when the summary has none fixed.
_bandwidth( ::Nothing, ii ) = NaN
_bandwidth( bandwidths::AbstractVector, ii ) = bandwidths[ ii ]

function resolve_ecdf( type::Symbol )
    if type === :default
        return empcdf_raw!
    elseif type === :kernel_smoothed
        return empcdf_kernelsmoothed!
    elseif type === :kernel_smoothed_adaptive
        return empcdf_kernelsmoothed_adaptive!
    else
        throw(ArgumentError("Unknown ecdf_calculation_type: $(repr(type)). Expected :default, :kernel_smoothed or :kernel_smoothed_adaptive."))
    end
end
