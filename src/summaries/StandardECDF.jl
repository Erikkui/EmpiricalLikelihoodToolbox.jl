"""
    StandardECDF{B}

Standard empirical cumulative distribution function summary statistic, with a fixed number of bins.

# Fields
- `bins::B`: The bin edges for the ECDF. If `nothing`, the bins will be automatically calculated from the data.
- `bandwidths::BW`: The kernel bandwidth of the ECDF (used with `ecdf_calculation_type = :kernel_smoothed`),
  fixed by `TargetData` from the observed data. `nothing` until then.
- `nbin::Int`: The number of bins for the ECDF. Mandatory if `bins` is `nothing`.
- `summary_length::Int`: The length of the summary statistic vector, equal to `nbin`.
- `name::String`: The statistic's name from `generate_stat_name`, set by the constructors.

# Examples
```julia
stat = StandardECDF(10)  # Create a StandardECDF with 10 bins
stat = StandardECDF([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])  # Create a StandardECDF with specified bin edges
```

See also [`StandardECDFDiff`](@ref), [`StandardECDFMultiDimensional`](@ref), [`CIL`](@ref).
"""
struct StandardECDF{B, BW} <: StandardECDFSummary
    bins::B
    bandwidths::BW
    nbin::Int
    summary_length::Int
    name::String
end

function StandardECDF( nbin::Int)
    return with_name( StandardECDF( nothing, nothing, nbin, nbin, "" ) )
end

function StandardECDF( bins::AbstractVector{<:Real} )
    bins_vec = collect( vec(bins) )
    return with_name( StandardECDF( [bins_vec], nothing, length(bins_vec), length(bins_vec), "" ) )
end

function calculate_summary_statistic!(  # To be used in target and bin initialization
    view_out::AbstractVector{Float64},
    summary_statistic::StandardECDF,
    x_inds::AbstractVector{<:Integer},
    y_inds::AbstractVector{<:Integer},
    data::DataContainer,
    buffers::BufferContainer )

    empcdf! = data.options.ecdf_function

    nbins = summary_statistic.nbin
    bins = summary_statistic.bins[1]

    bandwidth = _bandwidth( summary_statistic.bandwidths, 1 )

    data_X = @view data.observations[ :, x_inds ]

    empcdf!( view_out, data_X, nbins, bins, bandwidth )

    return nothing
end

function calculate_summary_statistic!(  # To be used in MCMC
    view_out::AbstractVector{Float64},
    summary_statistic::StandardECDF,
    x_inds::AbstractVector{<:Integer},
    y_inds::AbstractVector{<:Integer},
    target::TargetData,
    sim_data_all::DataContainer,
    buffers::BufferContainer )

    empcdf! = target.data.options.ecdf_function

    Rsim = sim_data_all.observations

    nbins = summary_statistic.nbin
    bins = summary_statistic.bins[1]

    bandwidth = _bandwidth( summary_statistic.bandwidths, 1 )

    data_X = @view Rsim[ :, x_inds ]
    empcdf!( view_out, data_X, nbins, bins, bandwidth )

    return nothing
end

function get_bin_quantity( summary_statistic::StandardECDF, data::DataContainer, inds_X, inds_Y )
    data_X = @view data.observations[ :, inds_X ]
    return vec( data_X )
end

function allocate_buffer( statistic::StandardECDF, data::DataContainer )
    buffer = Vector{Float64}( undef, statistic.summary_length )
    return buffer
end

required_diff_order(stat::StandardECDF) = 0

function generate_stat_name( stat::StandardECDF )
    return "ECDF_nbin=$(stat.nbin)"
end

function finalize_summary( stat::StandardECDF, data::DataContainer, buffers::BufferContainer )
    return stat
end

get_summary_length(stat::StandardECDF, data::DataContainer) = stat.summary_length
