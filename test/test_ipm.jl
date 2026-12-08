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

        # Exact 2-stage Galton-Watson branching evaluation vs large-MC simulate (< 4 SE)
        for stages in (:all, :adults)
            # Small N_init = 8 so extinction probability is non-trivial (~0.1-0.6) and testable!
            θ_small = (; phi_j = 0.3, phi_a = 0.62, f = 1.6, N_init = 8.0)
            prob_mc = MonitoringDesignProblem(
                θ_small, 6;
                action_effect = effect, breeding_stages = stages, exact = false
            )
            prob_ex = MonitoringDesignProblem(
                θ_small, 6;
                action_effect = effect, breeding_stages = stages, exact = true
            )
            for act in (no_intervention, :supplement)
                pa_mc = act === no_intervention ? prob_mc : apply_action(prob_mc, act)
                pa_ex = act === no_intervention ? prob_ex : apply_action(prob_ex, act)

                ex = expected_outcome(pa_mc)
                ex3 = expected_outcome(prob_mc, θ_small, act)
                @test isapprox(ex.final_abundance, ex3.final_abundance; atol = 1.0e-14)
                @test isapprox(ex.final_abundance_var, ex3.final_abundance_var; atol = 1.0e-14)
                @test isapprox(ex.persisted, ex3.persisted; atol = 1.0e-14)
                @test isapprox(ex.persisted + ex.extinction_probability, 1.0; atol = 1.0e-14)

                # Opt-in exact mode on MonitoringDesignProblem matches expected_outcome identically
                out_ex = outcome(pa_ex, simulate(pa_ex; rng = Xoshiro(999)))
                @test isapprox(out_ex.final_abundance, ex.final_abundance; atol = 1.0e-14)
                @test isapprox(out_ex.mean_abundance, ex.mean_abundance; atol = 1.0e-14)
                @test isapprox(out_ex.persisted, ex.persisted; atol = 1.0e-14)

                # Compare against 25_000 independent MC trajectories (< 4 SE for every statistic!)
                n_mc = 25_000
                rng_mc = Xoshiro(stages === :all ? 710 : 720)
                finals = Vector{Float64}(undef, n_mc)
                means_mc = Vector{Float64}(undef, n_mc)
                pers_mc = Vector{Float64}(undef, n_mc)
                for r_i in 1:n_mc
                    o = outcome(pa_mc, simulate(pa_mc; rng = rng_mc))
                    finals[r_i] = o.final_abundance
                    means_mc[r_i] = o.mean_abundance
                    pers_mc[r_i] = o.persisted
                end
                se_final = sqrt(ex.final_abundance_var / n_mc)
                se_mean = sqrt(ex.mean_abundance_var / n_mc)
                se_pers = sqrt(max(ex.persisted_var, 1.0e-12) / n_mc)
                @test abs(mean(finals) - ex.final_abundance) < 4.0 * se_final
                @test abs(mean(means_mc) - ex.mean_abundance) < 4.0 * se_mean
                @test abs(mean(pers_mc) - ex.persisted) < 4.0 * se_pers
                # Sample variances match exact analytical variances closely
                emp_var_f = sum(abs2, finals .- mean(finals)) / (n_mc - 1)
                emp_var_m = sum(abs2, means_mc .- mean(means_mc)) / (n_mc - 1)
                @test isapprox(emp_var_f, ex.final_abundance_var; rtol = 0.06)
                @test isapprox(emp_var_m, ex.mean_abundance_var; rtol = 0.06)
            end
        end

        # Closed-form Binomial pure-survival edge case (f = 0) and zero-population edge case (N0 = 0)
        p_bin = MonitoringDesignProblem((; phi_j = 0.4, phi_a = 0.7, f = 0.0, N_init = 12.0), 5)
        ex_bin = expected_outcome(p_bin)
        q_surv = 0.7^5
        @test isapprox(ex_bin.final_abundance, 12.0 * q_surv; atol = 1.0e-12)
        @test isapprox(ex_bin.final_abundance_var, 12.0 * q_surv * (1.0 - q_surv); atol = 1.0e-12)
        @test isapprox(ex_bin.extinction_probability, (1.0 - q_surv)^12; atol = 1.0e-12)
        @test isapprox(ex_bin.persisted, 1.0 - (1.0 - q_surv)^12; atol = 1.0e-12)

        p_zero = MonitoringDesignProblem((; phi_j = 0.4, phi_a = 0.7, f = 2.0, N_init = 0.0), 4)
        ex_zero = expected_outcome(p_zero)
        @test ex_zero.final_abundance == 0.0
        @test ex_zero.final_abundance_var == 0.0
        @test ex_zero.persisted == 0.0
        @test ex_zero.extinction_probability == 1.0
    end
end
