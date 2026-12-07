#------------Point scaling of the clouds
# A point scaling is fitted once, on the embedded observed cloud (`dimension × n_points`), and then
# applied unchanged to the observed cloud and to every simulated cloud, before differences and
# summaries are computed. To add one: subtype `AbstractPointScaling` and implement
#   fit_scaling( scaling, observations ) -> fitted scaling (same type, constants filled in)
#   apply_scaling!( fitted, cloud ) -> cloud, scaled in place
abstract type AbstractPointScaling end

"""
    NoScaling()

Leave the clouds as they are.
"""
struct NoScaling <: AbstractPointScaling end

fit_scaling( scaling::NoScaling, observations ) = scaling
apply_scaling!( ::NoScaling, cloud ) = cloud

"""
    RobustScaling()

Centre every coordinate by its median and divide it by its interquartile range over 1.349, the
interquartile range of a standard normal distribution (so the scale equals the standard deviation
for Gaussian data). The standard deviation is used if the interquartile range is zero, and 1 for a
constant coordinate. The constants are computed once from the observed cloud by `TargetData` and
applied unchanged to every simulated cloud. This is the default `MethodsOptions.scaling`.
"""
Base.@kwdef struct RobustScaling <: AbstractPointScaling
    center::Vector{Float64} = Float64[]
    scale::Vector{Float64} = Float64[]
end

function fit_scaling( ::RobustScaling, observations::AbstractMatrix )
    n_dims = size( observations, 1 )
    center = zeros( n_dims )
    scale = zeros( n_dims )

    for dim in 1:n_dims
        coordinate = observations[ dim, : ]
        center[ dim ] = median( coordinate )

        q_low, q_high = quantile( coordinate, (0.25, 0.75) )
        robust_sd = ( q_high - q_low ) / 1.349
        if robust_sd == 0.0
            robust_sd = std( coordinate )
        end
        if robust_sd == 0.0 || !isfinite( robust_sd )
            robust_sd = 1.0
        end
        scale[ dim ] = robust_sd
    end

    fitted = RobustScaling( center, scale )
    return fitted
end

function apply_scaling!( scaling::RobustScaling, cloud::AbstractMatrix )
    if isempty( scaling.center )
        throw( ArgumentError( "RobustScaling is not fitted; TargetData fits it from the observed data." ) )
    end

    for col in axes( cloud, 2 ), row in axes( cloud, 1 )
        cloud[ row, col ] = ( cloud[ row, col ] - scaling.center[ row ] ) / scaling.scale[ row ]
    end

    return cloud
end

# Stable text: MethodsOptions fields go into the .nc attributes of the drivers
Base.show( io::IO, ::RobustScaling ) = print( io, "RobustScaling()" )
Base.show( io::IO, ::NoScaling ) = print( io, "NoScaling()" )
