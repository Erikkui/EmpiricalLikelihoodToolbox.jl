# src/inference/sandwich.jl: the open-faced sandwich adjustment of GSL chains

const SW = EmpiricalLikelihoodToolbox

@testset "sandwich adjustment" begin

    @testset "_sandwich_rescale" begin
        rng = StableRNG(11)
        samples = 2.0 .* randn(rng, 2, 4000)
        center = vec(mean(samples, dims = 2))
        posterior_sd = vec(std(samples, dims = 2))
        no_bounds = fill(-Inf, 2), fill(Inf, 2)

        @testset "H = J = I gives sd 1 and keeps the mean" begin
            identity_matrix = Matrix{Float64}(I, 2, 2)
            rescaled = SW._sandwich_rescale(samples, center, posterior_sd, identity_matrix, identity_matrix,
                                            no_bounds..., 0.05)
            @test vec(std(rescaled.samples, dims = 2)) ≈ [1.0, 1.0] rtol = 1e-6
            @test vec(mean(rescaled.samples, dims = 2)) ≈ center
            @test all(rescaled.identified)
            @test rescaled.n_reflected == 0
        end

        @testset "never widens" begin
            identity_matrix = Matrix{Float64}(I, 2, 2)
            large_gradient_cov = 100.0 .* identity_matrix
            rescaled = SW._sandwich_rescale(samples, center, posterior_sd, identity_matrix, large_gradient_cov,
                                            no_bounds..., 0.05)
            @test rescaled.samples ≈ samples
            @test rescaled.scale_factors == [1.0, 1.0]
        end

        @testset "a non-identified direction is unchanged" begin
            hessian = [1.0 0.0; 0.0 1e-4]
            gradient_cov = [1.0 0.0; 0.0 1e-8]
            rescaled = SW._sandwich_rescale(samples, center, posterior_sd, hessian, gradient_cov,
                                            no_bounds..., 0.05)
            @test count(rescaled.identified) == 1
            @test rescaled.samples[2, :] ≈ samples[2, :]
            @test std(rescaled.samples[1, :]) ≈ 1.0 rtol = 1e-6
        end

        @testset "reflection at a prior bound" begin
            shifted = [0.5 1.5 -0.2; 0.0 0.0 0.0]
            n_reflected = SW._reflect_at_bounds!(shifted, [0.0, -1.0], [1.0, 1.0])
            @test shifted[1, :] ≈ [0.5, 0.5, 0.2]
            @test n_reflected == 2
        end
    end

    @testset "curvature fit recovers an exact quadratic" begin
        offsets = [-0.2, -0.1, 0.1, 0.2]
        differences = 0.3 .* offsets .+ 0.5 * 2.5 .* offsets .^ 2
        @test SW._curvature_fit(offsets, differences, [1.0, 2.0, 2.0, 1.0]) ≈ 2.5
        @test SW._curvature_fit(offsets, differences, zeros(4)) ≈ 2.5
    end

    @testset "Richardson step removes the Monte Carlo part of J" begin
        rng = StableRNG(5)
        n_replicates, n_seeds = 4000, 4
        true_gradients = randn(rng, n_replicates)
        gradients = zeros(n_replicates, 1, n_seeds)
        for seed in 1:n_seeds
            gradients[:, 1, seed] .= true_gradients .+ 3.0 .* randn(rng, n_replicates)
        end
        gradient_cov, mc_fraction = SW._richardson_gradient_cov(gradients)
        @test gradient_cov[1, 1] ≈ var(true_gradients) atol = 0.2
        @test 0.5 < mc_fraction < 0.9                      # 9/4 of 1 + 9/4 is noise
    end

    data = wiggly(120)
    model = NormalModel(mu = 0.0, sigma = 1.0)
    priors = (mu = Uniform(-5, 5), sigma = Uniform(0.1, 10))
    small = (n_hessian_draws = 12, n_cross_draws = 6, n_replicates = 12, n_gradient_seeds = 4)

    function short_chain(target; kwargs...)
        mcmc_options = MCMCOptions(mcmc_algorithm = AM(), nsteps = 300, initial_params = [0.0, 1.0]; kwargs...)
        results, _ = redirect_stdout(devnull) do
            mcmcrun(target, mcmc_options)
        end
        return results
    end

    @testset "raw loss equals the GSL log-likelihood term" begin
        temperature = 0.5
        target, _ = make_target(data, StandardECDF(6); priors = priors, n_loss_evals = 2, apply_debias = true,
                                resampling_type = MovingBlockBootstrap(5),
                                inference_method = GSL(loss = LogLikelihood(temperature)))
        evaluator = SW._SandwichEvaluator(target)
        params = [0.1, 1.2]
        seed = UInt64(9)
        loss = SW._loss_at(evaluator, params, seed, SW._mcmc_draw(target))

        mcmc_options = MCMCOptions(mcmc_algorithm = AM(), nsteps = 10)
        log_target = evaluate_log_target(params, target, model, mcmc_options; rng_seed = seed)
        log_prior = evaluate_log_prior(params, priors, target.active_names)
        @test -(log_target - log_prior) * temperature ≈ loss
    end

    @testset "integration: StandardECDF + MBB, with and without apply_debias" begin
        for debias in (false, true)
            Random.seed!(3)
            target, _ = make_target(data, StandardECDF(6); priors = priors, n_loss_evals = 2,
                                    apply_debias = debias, resampling_type = MovingBlockBootstrap(5),
                                    inference_method = GSL(loss = LogLikelihood(0.1)))
            results = short_chain(target)
            sandwich = sandwich_adjust(results, target; burnin = 100, small...)

            @test size(sandwich.samples) == (2, 200)
            @test sandwich.raw_samples == results.chain[:, 101:end]
            @test issymmetric(sandwich.hessian)
            @test isposdef(Symmetric(sandwich.hessian))
            @test isfinite(sandwich.T_cal) && sandwich.T_cal > 0
            @test all(vec(std(sandwich.samples, dims = 2)) .<= sandwich.posterior_sd .* (1 + 1e-8))
            @test vec(mean(sandwich.samples, dims = 2)) ≈ sandwich.center
            @test all(0 .< sandwich.scale_factors .<= 1)
        end
    end

    @testset "two-cloud and mixed summaries run" begin
        Random.seed!(4)
        for stats in ((CIL(5),), (StandardECDF(5), CIL(5)))
            target, _ = make_target(data, stats...; priors = priors, n_loss_evals = 2,
                                    resampling_type = MovingBlockBootstrap(5),
                                    inference_method = GSL(loss = LogLikelihood(0.1)))
            results = short_chain(target)
            sandwich = sandwich_adjust(results, target; burnin = 100, small...)
            @test all(isfinite, sandwich.hessian)
            @test all(isfinite, sandwich.samples)
        end

        target, _ = make_target(data, StandardECDF(5), CIL(5); priors = priors, n_loss_evals = 2,
                                resampling_type = RademacherSplit(),
                                inference_method = GSL(loss = LogLikelihood(0.1)))
        results = short_chain(target)
        sandwich = sandwich_adjust(results, target; burnin = 100, small...)
        @test all(isfinite, sandwich.samples)
    end

    @testset "unsupported targets throw" begin
        gsl_target, _ = make_target(data, StandardECDF(5); priors = priors)
        results = short_chain(gsl_target)
        @test_throws ArgumentError sandwich_adjust(results, gsl_target; burnin = 299)

        chamfer_ecdf_target, _ = make_target(data, ChamferECDF(5, 1); priors = priors)
        @test_throws ArgumentError sandwich_adjust(results, chamfer_ecdf_target; burnin = 0)

        bsl_target, _ = make_target(data, StandardECDF(5); priors = priors, inference_method = BSL(5))
        @test_throws ArgumentError sandwich_adjust(results, bsl_target; burnin = 0)

        two_summaries_target, _ = make_target(data, StandardECDF(5); priors = priors, n_summaries = 2)
        @test_throws ArgumentError sandwich_adjust(results, two_summaries_target; burnin = 0)

        # The flag fails before sampling
        bad_flag = MCMCOptions(mcmc_algorithm = AM(), nsteps = 50, sandwich_adjust = true, sandwich_burnin = 49)
        @test_throws ArgumentError mcmcrun(gsl_target, bad_flag)
    end

    @testset "MCMCOptions flag fills results.sandwich" begin
        Random.seed!(6)
        target, _ = make_target(data, StandardECDF(5); priors = priors,
                                resampling_type = MovingBlockBootstrap(5),
                                inference_method = GSL(loss = LogLikelihood(0.1)))
        @test isnothing(short_chain(target).sandwich)

        # Defaults of sandwich_adjust are large; the flag path is checked with the defaults on a cheap model
        results = short_chain(target; sandwich_adjust = true, sandwich_burnin = 100)
        @test !isnothing(results.sandwich)
        @test size(results.sandwich.samples) == (2, 200)
    end
end
