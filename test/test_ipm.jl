@testset "Integrated Population Models (IPM)" begin
    @testset "Three-stream joint MLE and variance reduction (Poisson counts)" begin
        sim = simulate_ipm(
            Xoshiro(901), 10; N0 = 150.0, phi_j = 0.36, phi_a = 0.68, f = 2.1,
            p_cmr = 0.65, fecundity_scale = 0.5, count_model = :poisson,
            n_adults_marked = 35, n_juveniles_marked = 35, n_broods = 25
        )
        ipm = fit_ipm(sim.data)
        @test ipm.converged
        @test abs(ipm.phi_j - 0.36) < 2.5 * ipm.phi_j_se
        @test abs(ipm.phi_a - 0.68) < 2.5 * ipm.phi_a_se
        @test abs(ipm.f - 2.1) < 2.5 * ipm.f_se
        @test abs(ipm.p_cmr - 0.65) < 2.5 * ipm.p_cmr_se
        @test abs(ipm.lambda - sim.lambda) < 0.03
        @test isapprox(
            ipm.loglik,
            ipm.loglik_counts + ipm.loglik_cmr + ipm.loglik_productivity;
            atol = 1.0e-10
        )
        @test occursin("IntegratedPopulationModel", sprint(show, MIME"text/plain"(), ipm))

        # Joint IPM strictly reduces variance of lambda compared to separate analyses!
        cmp = compare_ipm_separate(ipm)
        row_lam = only(filter(r -> r.parameter == :lambda, cmp))
        @test row_lam.ipm_se < row_lam.separate_se
        @test row_lam.variance_reduction_pct > 20.0
    end

    @testset "Hidden juvenile survival estimated by data fusion (no juvenile CMR)" begin
        sim = simulate_ipm(
            Xoshiro(902), 10; N0 = 200.0, phi_j = 0.35, phi_a = 0.7, f = 2.0,
            p_cmr = 0.7, count_model = :poisson, n_adults_marked = 40,
            n_juveniles_marked = 0, n_broods = 30
        )
        @test sim.data.juvenile_cmr === nothing
        ipm = fit_ipm(sim.data)
        @test ipm.converged
        @test abs(ipm.phi_j - 0.35) < 0.08
        @test abs(ipm.phi_a - 0.7) < 0.06
        @test abs(ipm.lambda - sim.lambda) < 0.04
        cmp = compare_ipm_separate(ipm)
        row_phij = only(filter(r -> r.parameter == :phi_j, cmp))
        @test isnan(row_phij.separate_est) && isfinite(row_phij.ipm_est)
    end

    @testset "Normal & lognormal count models and delayed maturity (:adults)" begin
        sim_n = simulate_ipm(
            Xoshiro(903), 10; N0 = 180.0, phi_j = 0.4, phi_a = 0.72, f = 1.8,
            p_cmr = 0.6, count_model = :normal, sigma_obs = 6.0
        )
        ipm_n = fit_ipm(sim_n.data)
        @test ipm_n.converged
        @test ipm_n.sigma_obs !== nothing && ipm_n.sigma_obs > 0
        @test abs(ipm_n.lambda - sim_n.lambda) < 0.05

        sim_ln = simulate_ipm(
            Xoshiro(904), 10; N0 = 180.0, phi_j = 0.45, phi_a = 0.75, f = 2.0,
            p_cmr = 0.65, count_model = :lognormal, sigma_obs = 0.08,
            breeding_stages = :adults
        )
        ipm_ln = fit_ipm(sim_ln.data)
        @test ipm_ln.converged
        @test abs(ipm_ln.lambda - sim_ln.lambda) < 0.05
    end

    @testset "EcologicalInterfaces adapter verbs and MonitoringDesignProblem" begin
        sim = simulate_ipm(
            Xoshiro(905), 8; N0 = 100.0, phi_j = 0.35, phi_a = 0.68, f = 2.1,
            p_cmr = 0.65
        )
        ipm = fit_ipm(sim.data)
        draws = parameter_draws(ipm; n_draws = 300, seed = 77)
        @test all(k -> haskey(draws, k), (:phi_j, :phi_a, :f, :lambda, :N_init))
        @test isapprox(mean(draws.lambda), ipm.lambda; atol = 0.03)
        @test sum(draw_weights(ipm; n_draws = 300)) ≈ 1.0

        effect(θ, a) = a === :supplement ? merge(θ, (; phi_j = min(0.95, θ.phi_j + 0.1))) : θ
        prob = MonitoringDesignProblem(
            (;
                phi_j = ipm.phi_j, phi_a = ipm.phi_a, f = ipm.f,
                N_init = ipm.N_init,
            ), 5; action_effect = effect
        )
        p1 = with_parameters(prob, (; phi_j = 0.4))
        @test p1.parameters.phi_j == 0.4
        @test prob.parameters.phi_j == ipm.phi_j # immutable
        p_base = apply_action(p1, no_intervention)
        p_act = apply_action(p1, :supplement)
        o_base = outcome(p_base, simulate(p_base; rng = Xoshiro(12)))
        o_act = outcome(p_act, simulate(p_act; rng = Xoshiro(12)))
        @test o_act.final_abundance >= o_base.final_abundance
        @test haskey(o_act, :persisted)
    end
end
