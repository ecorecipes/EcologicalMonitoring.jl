@testset "Occupancy models" begin
    @testset "Blue Ridge two-lined salamander (MacKenzie et al. 2002/2006)" begin
        # Exact published sufficient statistics: S = 39 transects, K = 5 visits,
        # 18 sites with >= 1 detection (naive = 18/39 = 0.461538...), 30 total detections.
        Y = zeros(Int, 39, 5)
        # 18 detected sites with total 30 detections (12 with 1 det, 3 with 2, 2 with 3, 1 with 4 => 12+6+6+4 = 28? Make exact 30: 10 with 1, 5 with 2, 2 with 3, 1 with 4 => 10+10+6+4 = 30!)
        for i in 1:10
            Y[i, 1] = 1
        end
        for i in 11:15
            Y[i, 1] = 1
            Y[i, 2] = 1
        end
        for i in 16:17
            Y[i, 1:3] .= 1
        end
        Y[18, 1:4] .= 1
        @test sum(Y) == 30
        @test count(i -> any(==(1), view(Y, i, :)), 1:39) == 18

        fit = fit_occupancy(Y)
        @test fit.converged
        @test isapprox(fit.naive_occupancy, 18 / 39; atol = 1.0e-12)
        @test isapprox(fit.mean_psi, 0.5947; atol = 5.0e-4)
        @test isapprox(fit.mean_p, 0.2587; atol = 5.0e-4)
        # Exact analytical asymptotic SE from MacKenzie & Royle (2005) Eq. 1: 0.1226
        @test isapprox(fit.mean_psi_se, 0.1226; atol = 2.0e-3)
        @test isapprox(fit.mean_p_se, 0.0569; atol = 5.0e-3)
        # Score equations hold at MLE: S * psi * (1 - (1 - p)^K) == 18, S * psi * K * p == 30
        @test isapprox(39 * fit.mean_psi * (1 - (1 - fit.mean_p)^5), 18.0; atol = 1.0e-5)
        @test isapprox(39 * fit.mean_psi * 5 * fit.mean_p, 30.0; atol = 1.0e-5)

        cond = conditional_occupancy(fit)
        @test all(cond[1:18] .== 1.0)
        @test all(0.0 .< cond[19:39] .< fit.mean_psi)

        # StatsAPI, Tables, EcologicalInterfaces, show
        @test loglikelihood(fit) == fit.loglik
        @test dof(fit) == 2
        @test nobs(fit) == 39
        @test isapprox(aic(fit), -2 * fit.loglik + 4; atol = 1.0e-10)
        @test aicc(fit) > aic(fit)
        @test bic(fit) > aic(fit)
        @test size(confint(fit)) == (2, 2)
        @test Tables.istable(typeof(fit))
        @test length(Tables.rows(fit)) == 2
        draws = parameter_draws(fit; n_draws = 500, seed = 42)
        @test length(draws.psi) == 500
        @test isapprox(mean(draws.psi), fit.mean_psi; atol = 0.05)
        @test length(draw_weights(fit; n_draws = 500)) == 500
        @test occursin("OccupancyModel", sprint(show, MIME"text/plain"(), fit))
    end

    @testset "Single-season occupancy with covariates and missing visits" begin
        rng = Xoshiro(101)
        S, K = 160, 4
        x_site = randn(rng, S)
        x_obs = randn(rng, S, K)
        ψ_true = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.2 .* x_site)))
        p_true = 1.0 ./ (1.0 .+ exp.(-(-0.1 .+ 0.8 .* x_obs)))
        sim = simulate_occupancy(rng, S, K, ψ_true, p_true; missing_prob = 0.1)
        data = OccupancyData(
            sim.detections; site_covariates = x_site, obs_covariates = x_obs,
            site_cov_names = [:habitat], obs_cov_names = [:effort]
        )
        fit = fit_occupancy(data)
        @test fit.converged
        @test fit.n_params == 4
        @test abs(fit.coef[2] - 1.2) < 0.6
        @test abs(fit.coef[4] - 0.8) < 0.4
        # Compare against null model via compare_models
        fit_null = fit_occupancy(sim.detections)
        cmp = compare_models((; cov = fit, null = fit_null))
        @test cmp.names[1] == :cov
        @test cmp.weight[1] > 0.95
        @test Tables.istable(typeof(cmp))
        @test occursin("ModelComparisonTable", sprint(show, MIME"text/plain"(), cmp))
    end

    @testset "False-positive occupancy (Royle & Link 2006; Miller et al. 2011)" begin
        sim_rl = simulate_false_positive_occupancy(Xoshiro(202), 250, 5, 0.45, 0.7, 0.08)
        fit_rl = fit_false_positive_occupancy(sim_rl.data)
        @test fit_rl.converged
        @test abs(fit_rl.psi - 0.45) < 0.08
        @test abs(fit_rl.p11 - 0.7) < 0.08
        @test abs(fit_rl.p10 - 0.08) < 0.04
        @test fit_rl.p10 < fit_rl.p11
        @test fit_rl.b === nothing

        # Standard occupancy ignoring false positives is biased high!
        fit_naive_occ = fit_occupancy(sim_rl.detections)
        @test fit_naive_occ.mean_psi > fit_rl.psi + 0.08

        # Miller et al. (2011) with confirmed detections
        sim_m = simulate_false_positive_occupancy(
            Xoshiro(203), 200, 5, 0.5, 0.65, 0.06;
            b = 0.45
        )
        fit_m = fit_false_positive_occupancy(sim_m.data)
        @test fit_m.converged
        @test fit_m.b !== nothing
        @test abs(fit_m.psi - 0.5) < 0.08
        @test abs(fit_m.b - 0.45) < 0.08
        draws_m = parameter_draws(fit_m; n_draws = 200, seed = 7)
        @test haskey(draws_m, :b)
    end

    @testset "Dynamic multi-season occupancy (MacKenzie et al. 2003)" begin
        sim = simulate_dynamic_occupancy(Xoshiro(303), 180, 5, 3, 0.6, 0.25, 0.2, 0.65)
        fit = fit_dynamic_occupancy(sim.data)
        @test fit.converged
        @test abs(fit.psi1 - 0.6) < 0.1
        @test abs(fit.gamma[1] - 0.25) < 0.08
        @test abs(fit.epsilon[1] - 0.2) < 0.08
        @test abs(fit.p[1] - 0.65) < 0.07
        @test isapprox(
            fit.psi_eq, fit.gamma[1] / (fit.gamma[1] + fit.epsilon[1]);
            atol = 1.0e-12
        )
        @test length(fit.psi_t) == 5

        # Vector-of-matrices constructor & time-varying detection
        mats = [sim.detections[:, t, :] for t in 1:5]
        fit_tv = fit_dynamic_occupancy(DynamicOccupancyData(mats); time_varying_p = true)
        @test fit_tv.converged
        @test fit_tv.n_params == 8
        @test haskey(parameter_draws(fit; n_draws = 100, seed = 3), :gamma)
    end

    @testset "Multiscale 3-level eDNA occupancy (Nichols et al. 2008; Dorazio & Erickson 2018)" begin
        sim = simulate_multiscale_occupancy(Xoshiro(404), 180, 4, 3, 0.55, 0.65, 0.75)
        fit = fit_multiscale_occupancy(sim.data)
        @test fit.converged
        @test abs(fit.psi - 0.55) < 0.09
        @test abs(fit.theta - 0.65) < 0.09
        @test abs(fit.p - 0.75) < 0.08
        @test fit.q === nothing
        @test 0 < fit.p_sample < fit.p_site < 1

        # With PCR false-positive rate q
        sim_fp = simulate_multiscale_occupancy(
            Xoshiro(405), 250, 4, 3, 0.5, 0.7, 0.8;
            q = 0.04
        )
        fit_fp = fit_multiscale_occupancy(sim_fp.data; false_positive = true)
        @test fit_fp.converged
        @test fit_fp.q !== nothing
        @test abs(fit_fp.psi - 0.5) < 0.09
        @test abs(fit_fp.q - 0.04) < 0.03
        @test haskey(parameter_draws(fit_fp; n_draws = 100, seed = 5), :q)
    end
end
