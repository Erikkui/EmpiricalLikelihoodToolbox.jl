#------------SummaryStatistics: wrapping all summary statistics into one struct
"""
    JointSummaryStatistics{T<:Tuple}

Container that concatenates several summary statistics into one vector.

Every summary is evaluated in the order given and written into consecutive slices of the output,
each `summary.summary_length` long, so the combined summary has length
`sum(s.summary_length for s in statistics)`. `TargetData` requires its summaries wrapped in this
type even when there is only one.

Slicing uses the `summary_length` *field*, which for [`CumulativeSum`](@ref) is only correct after
`TargetData` has finalized it. Constructing a `JointSummaryStatistics` by hand and evaluating it
without going through `TargetData` can therefore produce zero-width slices.

!!! warning "Summaries must have distinct names"
    Buffers are keyed by the summary's `name`, so two summaries that generate the same name
    collide. `JointSummaryStatistics(StandardECDF(5), StandardECDF(5))` throws when passed to
    `TargetData`. Vary the parameters, or use a single summary.

# Fields
- `statistics::T`: A tuple of the wrapped summary statistics, in output order.

# Examples
```julia
stats = JointSummaryStatistics(CIL(10), CILDiff(10, 1, 1.0))
stats = JointSummaryStatistics(StandardECDF(10))   # required even for a single summary
```
"""
struct JointSummaryStatistics{T<:Tuple}
    statistics::T
end

# Slurps all summary statistics into a single tuple when calling SummaryStatistics
function JointSummaryStatistics( args::AbstractSummaryStatistic... )
    return JointSummaryStatistics( args )
end

# Called during training
function (SS::JointSummaryStatistics)(
    view_in,
    x_inds::AbstractVector{<:Integer},
    y_inds::AbstractVector{<:Integer},
    data::DataContainer,
    buffers::BufferContainer )

    summary_args = ( x_inds, y_inds, data, buffers )
    _summarize_each!( view_in, 1, SS.statistics, summary_args )

    return nothing
end

# Called during MCMC. obs_data is the full TargetData (not just its DataContainer), since summaries
# need access to the fixed observed data alongside options/buffers, eg. R0 = target.data.observations.
function (SS::JointSummaryStatistics)(
    view_in,
    x_inds::AbstractVector{<:Integer},
    y_inds::AbstractVector{<:Integer},
    obs_data::TargetData,
    sim_data::DataContainer,
    buffers::BufferContainer )

    summary_args = ( x_inds, y_inds, obs_data, sim_data, buffers )
    _summarize_each!( view_in, 1, SS.statistics, summary_args )

    return nothing
end

# Two containers: the "x" set from data_A, the "y" set from data_B (eg. two simulations, for the
# energy-score correction of RobustChamfer). Only valid when every summary has the two-container form.
function (SS::JointSummaryStatistics)(
    view_in,
    x_inds::AbstractVector{<:Integer},
    y_inds::AbstractVector{<:Integer},
    data_A::DataContainer,
    data_B::DataContainer,
    buffers::BufferContainer )

    summary_args = ( x_inds, y_inds, data_A, data_B, buffers )
    _summarize_each!( view_in, 1, SS.statistics, summary_args )

    return nothing
end

# Writes each summary into its slice of view_in, in order. Recursion over the tuple instead of a
# foreach closure: the closure boxed the mutated start index, and the compiler unrolls the recursion
# so every calculate_summary_statistic! call dispatches statically.
_summarize_each!( view_in, start_ind::Int, summaries::Tuple{}, summary_args::Tuple ) = nothing

function _summarize_each!( view_in, start_ind::Int, summaries::Tuple, summary_args::Tuple )
    summary = first( summaries )
    end_ind = start_ind + summary.summary_length - 1
    view_out = @view view_in[ start_ind:end_ind ]

    calculate_summary_statistic!( view_out, summary, summary_args... )

    remaining_summaries = Base.tail( summaries )
    return _summarize_each!( view_in, end_ind + 1, remaining_summaries, summary_args )
end
