# src/mcmc/loss_functions.jl and the dispatch in src/mcmc/loss.jl

@testset "loss functions" begin

    data = wiggly(40)

    @testset "LogLikelihood" begin
        @testset "scaling" begin
            @test LogLikelihood().scaling_parameter == 1.0
            @test LogLikelihood().inverse_scaling == 1.0
            @test LogLikelihood(2.0).inverse_scaling == 0.5
            @test LogLikelihood(4.0).inverse_scaling == 0.25
        end

        @testset "three-argument form is the loss ℓ = half the Mahalanobis distance" begin
            C = regularized_cholesky(cov(randn(StableRNG(51), 4, 30)'))
            x = [1.0, 2.0, 3.0, 4.0]
            xs = [0.5, 2.5, 2.0, 5.0]
            d = x - xs

            @test LogLikelihood()(x, xs, C) ≈ 0.5 * dot(d, C \ d)
            @test LogLikelihood()(x, x, C) == 0.0                 # zero at the target
            @test LogLikelihood()(x, xs, C) ≈ LogLikelihood()(xs, x, C)   # symmetric
            @test LogLikelihood()(x, xs, C) > 0.0                 # a loss: positive away from the target
        end

        @testset "the callable returns the raw, unscaled value" begin
            C = regularized_cholesky(cov(randn(StableRNG(53), 4, 30)'))
            x = [1.0, 2.0, 3.0, 4.0]
            xs = [0.5, 2.5, 2.0, 5.0]
            @test LogLikelihood(2.0)(x, xs, C) == LogLikelihood()(x, xs, C)
        end

        @testset "scale_loss applies inverse_scaling" begin
            target, _ = make_target(data, StandardECDF(5); training_resamplings = 100)
            sim = target.obs_mean .+ 0.01
            raw = LogLikelihood()(sim, target.obs_mean, target.cov_factorization)

            @test scale_loss(LogLikelihood(), raw, target) ≈ raw
            @test scale_loss(LogLikelihood(2.0), raw, target) ≈ raw / 2
        end

        @testset "scale_loss standardizes before scaling when requested" begin
            target, _ = make_target(data, StandardECDF(5); standardize = true, training_resamplings = 100)
            sim = target.obs_mean .+ 0.01
            raw = LogLikelihood()(sim, target.obs_mean, target.cov_factorization)
            standardized = (raw - target.standardization_mean) / target.standardization_sd

            @test scale_loss(LogLikelihood(), raw, target) ≈ standardized
            @test scale_loss(LogLikelihood(2.0), raw, target) ≈ standardized / 2
        end
    end

    @testset "RobustChamfer" begin
        @test RobustChamfer(2.0).inverse_scaling == 0.5

        target, _ = make_target(data, ChamferDistance(1); training_resamplings = 50)
        sim = [0.5]
        raw = RobustChamfer()(sim, target.obs_mean, target.cov_factorization)
        @test raw ≈ 0.5
        @test scale_loss(RobustChamfer(2.0), raw, target) ≈ 0.25

        @testset "three-argument form just sums the chamfer distances in x" begin
            # The robust chamfer distance has no covariance term (unlike LogLikelihood's Mahalanobis
            # form); x_star/cov_factorization are accepted only for signature symmetry and ignored.
            C = regularized_cholesky(cov(randn(StableRNG(52), 3, 20)'))
            x = [1.0, 2.0, 3.0]
            @test RobustChamfer()(x, zeros(3), C) ≈ sum(x)
            @test RobustChamfer()(x, zeros(3), C) == RobustChamfer()(x, ones(3), C)
        end
    end

    @testset "evaluate_log_target" begin
        model = NormalModel(mu = 0.0, sigma = 1.0)
        opts = MCMCOptions(mcmc_algorithm = AM(), nsteps = 10, loss_function = LogLikelihood(),
                           likelihood_noise_scale = 0.0)

        @testset "returns a finite log-density for a sane proposal" begin
            target, _ = make_target(data, StandardECDF(5); training_resamplings = 100)
            loss = evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = UInt64(7))
            @test isfinite(loss)
        end

        @testset "likelihood_noise_scale defaults to 0.0" begin
            # MCMCOptions no longer defaults it to a NaN sentinel that only mcmcrun rewrote to
            # 0.0, so calling evaluate_log_target directly (bypassing mcmcrun) no longer poisons the loss.
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(), training_resamplings = 20)
            defaults = MCMCOptions(mcmc_algorithm = AM(), nsteps = 10)
            @test defaults.likelihood_noise_scale == 0.0
            @test isfinite(evaluate_log_target([0.0, 1.0], target, model, defaults))
        end

        @testset "an out-of-support proposal short-circuits to -Inf without simulating" begin
            # The prior is evaluated before the model is ever touched, so passing a model that
            # cannot possibly simulate still returns cleanly. That is the proof no simulation ran.
            target, _ = make_target(data, StandardECDF(5);
                                    priors = (mu = Uniform(0.0, 1.0), sigma = Uniform(0.0, 2.0)),
                                    training_resamplings = 50)
            @test evaluate_log_target([5.0, 1.0], target, NeverSimulatedModel((:mu, :sigma)), opts) == -Inf
        end

        @testset "the log-prior is added exactly once" begin
            priors = (mu = Normal(0.0, 1.0), sigma = Normal(1.0, 1.0))
            params = [0.2, 1.1]

            # NoResampling makes the likelihood fully determined by rng_seed: with a
            # length-changing resampler the per-step resampling draws from the global RNG and the
            # two evaluations would not share a likelihood term.
            flat, _ = make_target(data, StandardECDF(5);
                                  resampling_type = NoResampling(), training_resamplings = 20)
            informative = with_priors(flat, priors)
            # Same target, same seed, so the likelihood term is bit-identical and the difference
            # must be exactly the log-prior -- not twice it, which was the review's critical
            # "initial state counts the prior twice" bug.
            seed = UInt64(123)
            diff = evaluate_log_target(params, informative, model, opts; rng_seed = seed) -
                   evaluate_log_target(params, flat, model, opts; rng_seed = seed)
            @test diff ≈ evaluate_log_prior(params, priors, model.active_parameters)
        end

        @testset "GSL with NoResampling is deterministic given a seed" begin
            # n_summaries == 1 with a LengthPreservingSampler takes the fast path, which skips
            # resampling entirely -- so the only randomness left is the seeded simulation.
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(), training_resamplings = 20)
            seed = UInt64(99)
            a = evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = seed)
            b = evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = seed)
            @test a == b
            @test a != evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = UInt64(100))
        end

        @testset "the log-target is -ℓ/T plus the log-prior" begin
            # π_T(θ | x) ∝ exp(-ℓ/T) π(θ). Flat priors, NoResampling and a fixed seed make the
            # simulated summary deterministic, so the log-target can be rebuilt from the loss.
            seed = UInt64(99)
            params = [0.0, 1.0]
            for temperature in (1.0, 2.0)
                target, _ = make_target(data, StandardECDF(5);
                                        resampling_type = NoResampling(), training_resamplings = 20,
                                        inference_method = GSL(loss = LogLikelihood(temperature)))
                log_target = evaluate_log_target(params, target, model, opts; rng_seed = seed)

                simulated_model = update_model_parameters(model, params)
                # One container per loss evaluation; n_loss_evals = 1 here
                sim_containers = EmpiricalLikelihoodToolbox.create_simulated_data(
                    simulated_model, target, target.buffers, target.options, Xoshiro(seed))
                @test length(sim_containers) == 1
                sim_container = sim_containers[1]
                sim_statistic = EmpiricalLikelihoodToolbox.calculate_simulated_statistics(
                    target, sim_container, target.summary_statistics, target.buffers, target.options)
                ell = LogLikelihood()(sim_statistic, target.obs_mean, target.cov_factorization)

                @test ell > 0.0
                @test log_target ≈ -ell / temperature
            end
        end

        @testset "GSL with n_loss_evals > 1 scales the mean loss: -mean(ℓ)/T" begin
            # Each loss evaluation has its own simulation, drawn in sequence from the seeded rng.
            # The standardization and the 1/T factor are affine, so the mean of the scaled losses
            # and the scaled mean loss agree; this pins the value either way.
            seed = UInt64(31)
            params = [0.0, 1.0]
            n_evals = 3
            temperature = 2.0
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(), training_resamplings = 20,
                                    n_loss_evals = n_evals,
                                    inference_method = GSL(loss = LogLikelihood(temperature)))
            log_target = evaluate_log_target(params, target, model, opts; rng_seed = seed)

            simulated_model = update_model_parameters(model, params)
            sim_containers = create_simulated_data(
                simulated_model, target, target.buffers, target.options, Xoshiro(seed))
            losses = zeros(n_evals)
            for (ii, sim_container) in enumerate(sim_containers)
                sim_statistic = calculate_simulated_statistics(
                    target, sim_container, target.summary_statistics, target.buffers, target.options)
                losses[ii] = LogLikelihood()(sim_statistic, target.obs_mean, target.cov_factorization)
            end

            @test length(unique(losses)) == n_evals           # three different simulations
            @test log_target ≈ -mean(losses) / temperature
        end

        @testset "GSL with apply_debias subtracts half the mean pair loss" begin
            # ℓ = (1/R) Σ_r loss(S_r, m) − ½ (2/R) Σ_i loss(S_{2i-1}, S_{2i}), recomputed by hand from
            # the same simulations. Each statistic is copied: the returned vector is a shared buffer.
            seed = UInt64(41)
            params = [0.0, 1.0]
            n_evals = 4
            temperature = 2.0
            loss_function = LogLikelihood()

            log_targets = map((false, true)) do debias
                target, _ = make_target(data, StandardECDF(5);
                                        resampling_type = NoResampling(), training_resamplings = 20,
                                        n_loss_evals = n_evals, apply_debias = debias,
                                        inference_method = GSL(loss = LogLikelihood(temperature)))
                log_target = evaluate_log_target(params, target, model, opts; rng_seed = seed)
                (target, log_target)
            end
            target = log_targets[2][1]

            simulated_model = update_model_parameters(model, params)
            sim_containers = create_simulated_data(
                simulated_model, target, target.buffers, target.options, Xoshiro(seed))
            statistics = map(sim_containers) do sim_container
                sim_statistic = calculate_simulated_statistics(
                    target, sim_container, target.summary_statistics, target.buffers, target.options)
                copy(sim_statistic)
            end

            cross_losses = [loss_function(statistic, target.obs_mean, target.cov_factorization)
                            for statistic in statistics]
            pair_losses = [loss_function(statistics[2 * pair - 1], statistics[2 * pair], target.cov_factorization)
                           for pair in 1:(n_evals ÷ 2)]
            @test all(>(0.0), pair_losses)                   # two different simulations
            @test log_targets[1][2] ≈ -mean(cross_losses) / temperature
            @test log_targets[2][2] ≈ -(mean(cross_losses) - 0.5 * mean(pair_losses)) / temperature
        end

        @testset "the same seed gives the same index sets (common random numbers)" begin
            # The resampler draws come from a stream derived from the step seed, so two evaluations
            # with one seed agree also with a length-changing resampler, whatever happened in between.
            params = [0.0, 1.0]
            cases = (
                (StandardECDF(5), GSL(loss = LogLikelihood()), false),
                (CIL(5), GSL(loss = LogLikelihood()), false),
                (ChamferDistance(1), GSL(loss = RobustChamfer()), true),
                (StandardECDF(5), BSL(4), false),
            )
            for (stat, method, debias) in cases
                target, _ = make_target(data, stat; resampling_type = RademacherSplit(), training_resamplings = 20,
                                        n_loss_evals = method isa BSL ? 1 : 2, apply_debias = debias,
                                        inference_method = method)
                first_value = evaluate_log_target(params, target, model, opts; rng_seed = UInt64(5))
                other_value = evaluate_log_target(params, target, model, opts; rng_seed = UInt64(6))
                second_value = evaluate_log_target(params, target, model, opts; rng_seed = UInt64(5))
                @test first_value == second_value
                @test first_value != other_value
            end
        end

        @testset "RobustChamfer with apply_debias: pair term between two simulations" begin
            # ℓ = (1/R) Σ_r Σ_k ρ_k(x, y_r) − ½ (2/R) Σ_i Σ_k ρ_k(y_{2i-1}, y_{2i}), by hand with chamfer_distance
            seed = UInt64(47)
            params = [0.0, 1.0]
            n_evals = 4
            temperature = 2.0
            neighbors = [1, 2]

            target, _ = make_target(data, ChamferDistance(neighbors);
                                    resampling_type = NoResampling(), training_resamplings = 20,
                                    n_loss_evals = n_evals, apply_debias = true,
                                    inference_method = GSL(loss = RobustChamfer(temperature)))
            log_target = evaluate_log_target(params, target, model, opts; rng_seed = seed)

            simulated_model = update_model_parameters(model, params)
            sim_containers = create_simulated_data(
                simulated_model, target, target.buffers, target.options, Xoshiro(seed))
            cache = target.buffers.index_cache
            observed = target.data.observations[:, cache]
            simulations = [container.observations[:, cache] for container in sim_containers]

            cross_losses = [sum(chamfer_distance(observed, simulation, neighbors)) for simulation in simulations]
            pair_losses = [sum(chamfer_distance(simulations[2 * pair - 1], simulations[2 * pair], neighbors))
                           for pair in 1:(n_evals ÷ 2)]
            @test all(>(0.0), pair_losses)
            @test log_target ≈ -(mean(cross_losses) - 0.5 * mean(pair_losses)) / temperature
        end

        @testset "GSL with apply_debias and standardize: (ℓ − μ/2)/s" begin
            seed = UInt64(43)
            params = [0.0, 1.0]
            n_evals = 2
            loss_function = LogLikelihood()

            target, training_summaries = make_target(data, StandardECDF(5);
                                                     resampling_type = MovingBlockBootstrap(5),
                                                     training_resamplings = 50, standardize = true,
                                                     n_loss_evals = n_evals, apply_debias = true)
            training_losses = [loss_function(column, target.obs_mean, target.cov_factorization)
                               for column in eachcol(training_summaries)]
            @test target.standardization_mean ≈ mean(training_losses) / 2
            @test target.standardization_sd ≈ std(training_losses)

            log_target = evaluate_log_target(params, target, model, opts; rng_seed = seed)

            simulated_model = update_model_parameters(model, params)
            sim_containers = create_simulated_data(
                simulated_model, target, target.buffers, target.options, Xoshiro(seed))
            statistics = map(sim_containers) do sim_container
                sim_statistic = calculate_simulated_statistics(
                    target, sim_container, target.summary_statistics, target.buffers, target.options)
                copy(sim_statistic)
            end
            cross_mean = mean(loss_function(statistic, target.obs_mean, target.cov_factorization)
                              for statistic in statistics)
            pair_loss = loss_function(statistics[1], statistics[2], target.cov_factorization)
            raw_loss = cross_mean - 0.5 * pair_loss

            expected = -(raw_loss - target.standardization_mean) / target.standardization_sd
            @test log_target ≈ expected
        end

        @testset "a failed simulation gives -Inf" begin
            # A NaN parameter makes every simulated value NaN: create_simulated_data marks the
            # buffer with -Inf and GSL rejects the proposal.
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(), training_resamplings = 20,
                                    n_loss_evals = 2)
            nan_params = [NaN, 1.0]
            @test evaluate_log_target(nan_params, target, model, opts; rng_seed = UInt64(3)) == -Inf

            nan_model = update_model_parameters(model, nan_params)
            sim_containers = create_simulated_data(
                nan_model, target, target.buffers, target.options, Xoshiro(3))
            @test all(c -> all(==(-Inf), c.observations), sim_containers)
        end

        @testset "create_simulated_data" begin
            n_evals = 3

            @testset "each evaluation is solve_model followed by the embedding ($etype, $edim)" for
                    (etype, edim, nrows) in ((:delay, 0, 1), (:delay, 2, 2), (:delay, [1, 2], 3), (:diff, 1, 2))
                # Guards against a buffer that is never written (zeros) or carries a stale
                # simulation: the containers must hold exactly what the allocating path computes,
                # with the simulations drawn in sequence from one rng.
                target, _ = make_target(data, StandardECDF(5, nrows);
                                        n_loss_evals = n_evals, training_resamplings = 20,
                                        embedding_dim = edim, embedding_type = etype)
                n_obs = target.options.N_obs
                sim_containers = create_simulated_data(
                    model, target, target.buffers, target.options, Xoshiro(12))

                reference_rng = Xoshiro(12)
                for sim_container in sim_containers
                    raw_simulation = solve_model(model, n_obs * model.dt_obs; rng = reference_rng)
                    # the scaling constants are those fitted on the observed cloud
                    embedded = embedding(raw_simulation, edim, etype)
                    expected = apply_scaling!(target.options.scaling, embedded)
                    @test sim_container.observations == expected
                end
                @test sim_containers[1].observations != sim_containers[2].observations
            end

            @testset "each evaluation gets the differences of its own simulation" begin
                target, _ = make_target(data, StandardECDFDiff(5, 1);
                                        n_loss_evals = n_evals, training_resamplings = 20)
                sim_containers = create_simulated_data(
                    model, target, target.buffers, target.options, Xoshiro(13))

                for sim_container in sim_containers
                    expected = calculate_diffs(sim_container.observations, (1,), model.dt_obs)
                    @test sim_container.differences[1] ≈ expected[1]
                end
                @test sim_containers[1].differences[1] != sim_containers[2].differences[1]
            end
        end

        @testset "a length-changing resampler is controlled by rng_seed" begin
            # RademacherSplit draws from a stream derived from rng_seed, not from the global RNG.
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = RademacherSplit(), training_resamplings = 50)
            seed = UInt64(99)
            vals = [evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = seed) for _ in 1:5]
            @test length(unique(vals)) == 1
        end

        @testset "BSL estimates its covariance from the simulation spread" begin
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(),
                                    inference_method = BSL(20), training_resamplings = 20)
            loss = evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = UInt64(5))
            @test isfinite(loss)
            # The per-step covariance is written into the buffer, leaving the target's own
            # placeholder factorization untouched.
            @test Matrix(target.cov_factorization) ≈ Matrix(I, target.summary_length, target.summary_length)
            @test size(target.buffers.method_buffer) == (target.summary_length, 20)
        end

        @testset "BSL scales the whole value, including the log-determinant" begin
            # With inverse_scaling = 1/2 the loss is exactly half, as the likelihood term and the
            # log-determinant term are scaled together. The same seed gives the same simulations.
            seed = UInt64(5)
            values = map((1.0, 2.0)) do scaling
                target, _ = make_target(data, StandardECDF(5);
                                        resampling_type = NoResampling(), training_resamplings = 20,
                                        inference_method = BSL(20, LogLikelihood(scaling)))
                evaluate_log_target([0.0, 1.0], target, model, opts; rng_seed = seed)
            end
            @test values[2] ≈ values[1] / 2
        end

        @testset "likelihood noise widens the loss" begin
            target, _ = make_target(data, StandardECDF(5);
                                    resampling_type = NoResampling(), training_resamplings = 20)
            noisy = MCMCOptions(mcmc_algorithm = AM(), nsteps = 10,
                                loss_function = LogLikelihood(), likelihood_noise_scale = 1.0)
            seed = UInt64(11)
            vals = [evaluate_log_target([0.0, 1.0], target, model, noisy; rng_seed = seed) for _ in 1:5]
            @test length(unique(vals)) > 1        # noise uses the global RNG, not rng_seed
        end
    end
end
