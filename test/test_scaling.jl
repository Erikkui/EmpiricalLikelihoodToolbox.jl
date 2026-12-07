# src/utils/scaling.jl and its use in TargetData / create_simulated_data

@testset "point scaling" begin

    @testset "RobustScaling: median and IQR/1.349 per coordinate" begin
        cloud = [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0;
                 10.0 10.0 20.0 30.0 30.0 40.0 50.0 90.0]
        fitted = fit_scaling(RobustScaling(), cloud)

        for dim in 1:2
            coordinate = cloud[dim, :]
            q_low, q_high = quantile(coordinate, (0.25, 0.75))
            @test fitted.center[dim] == median(coordinate)
            @test fitted.scale[dim] ≈ (q_high - q_low) / 1.349
        end

        scaled = apply_scaling!(fitted, copy(cloud))
        @test scaled ≈ (cloud .- fitted.center) ./ fitted.scale
        @test median(scaled[1, :]) ≈ 0.0 atol = 1e-12
    end

    @testset "fallbacks: sd when the IQR is zero, 1 for a constant coordinate" begin
        cloud = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 10.0;
                 5.0 5.0 5.0 5.0 5.0 5.0 5.0 5.0]
        fitted = fit_scaling(RobustScaling(), cloud)
        @test fitted.scale[1] ≈ std(cloud[1, :])
        @test fitted.scale[2] == 1.0
        @test all(isfinite, apply_scaling!(fitted, copy(cloud)))
    end

    @testset "unfitted RobustScaling throws; NoScaling is the identity" begin
        @test_throws ArgumentError apply_scaling!(RobustScaling(), ones(2, 3))
        cloud = randn(StableRNG(3), 2, 5)
        @test apply_scaling!(NoScaling(), copy(cloud)) == cloud
        @test fit_scaling(NoScaling(), cloud) === NoScaling()
        @test string(RobustScaling()) == "RobustScaling()"
        @test string(NoScaling()) == "NoScaling()"
    end

    @testset "TargetData scales a copy; simulations get the observed constants" begin
        data = wiggly(60)
        original = copy(data)
        target, _ = make_target(data, StandardECDF(5); training_resamplings = 20, n_loss_evals = 2)

        @test data == original                                    # user data not mutated
        fitted = target.options.scaling
        @test fitted.center == [median(data)]
        @test target.data.observations ≈ apply_scaling!(fitted, copy(data))

        model = NormalModel()
        sim_containers = create_simulated_data(model, target, target.buffers, target.options, Xoshiro(5))
        raw_simulation = solve_model(model, target.options.N_obs * model.dt_obs; rng = Xoshiro(5))
        @test sim_containers[1].observations ≈ (raw_simulation .- fitted.center) ./ fitted.scale
    end

    @testset "NoScaling keeps the observed data unchanged" begin
        data = wiggly(60)
        target, _ = make_target(data, StandardECDF(5); training_resamplings = 20, scaling = NoScaling())
        @test target.data.observations == data
    end

    @testset "axis_uniform = :log needs NoScaling" begin
        positive = row(1.0:60.0)
        @test_throws ArgumentError make_target(positive, StandardECDF(5); axis_uniform = :log,
                                               training_resamplings = 20)
        target, _ = make_target(positive, StandardECDF(5); axis_uniform = :log, scaling = NoScaling(),
                                training_resamplings = 20)
        @test target.options.scaling isa NoScaling
    end
end
