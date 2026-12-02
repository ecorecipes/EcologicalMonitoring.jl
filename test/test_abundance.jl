@testset "Abundance estimation models" begin
    @testset "N-mixture models (Royle 2004: Poisson, NegBin, ZIP)" begin
        sim_p = simulate_nmixture(Xoshiro(501), 120, 4, 6.0, 0.55; mixture = :poisson)
        fit_p = fit_nmixture(sim_p.data; mixture = :poisson, K = 60)
        @test fit_p.converged
        @test abs(fit_p.mean_lambda - 6.0) < 1.2
        @test abs(fit_p.mean_p - 0.55) < 0.1
        @test fit_p.tail_mass < 1.0e-10
        @test length(fit_p.eb_abundance) == 120
        @test all(
            fit_p.eb_abundance .>=
                [maximum(skipmissing(view(sim_p.counts, i, :))) for i in 1:120]
        )
        @test abs(fit_p.total_abundance - sum(sim_p.N)) / sum(sim_p.N) < 0.15
        @test occursin("NMixtureModel", sprint(show, MIME"text/plain"(), fit_p))

        # Tight K triggers explicit positive tail_mass diagnostic
        max_c = maximum(skipmissing(sim_p.counts))
        fit_tight = @test_logs (:warn, r"truncation tail mass") fit_nmixture(
            sim_p.data;
            mixture = :poisson,
            K = max_c
        )
        @test fit_tight.tail_mass > 1.0e-3

        # Negative binomial overdispersion
        sim_nb = simulate_nmixture(
            Xoshiro(502), 140, 4, 5.0, 0.5; mixture = :negbin,
            dispersion = 2.0
        )
        fit_nb = fit_nmixture(sim_nb.data; mixture = :negbin, K = 80)
        @test fit_nb.converged
        @test fit_nb.dispersion !== nothing
        @test abs(fit_nb.mean_lambda - 5.0) < 1.5
        @test abs(fit_nb.mean_p - 0.5) < 0.12
        @test haskey(parameter_draws(fit_nb; n_draws = 100, seed = 9), :dispersion)

        # Zero-inflated Poisson
        sim_zip = simulate_nmixture(
            Xoshiro(503), 150, 4, 5.5, 0.55; mixture = :zip,
            zero_inflation = 0.35
        )
        fit_zip = fit_nmixture(sim_zip.data; mixture = :zip, K = 60)
        @test fit_zip.converged
        @test fit_zip.zero_inflation !== nothing
        @test abs(fit_zip.zero_inflation - 0.35) < 0.12
        @test abs(fit_zip.mean_p - 0.55) < 0.1
        @test haskey(parameter_draws(fit_zip; n_draws = 100, seed = 10), :zero_inflation)

        # Covariates on abundance
        rng = Xoshiro(504)
        x = randn(rng, 100)
        λ_cov = exp.(1.2 .+ 0.6 .* x)
        sim_c = simulate_nmixture(rng, 100, 4, λ_cov, 0.6)
        fit_c = fit_nmixture(
            NMixtureData(
                sim_c.counts; lambda_covariates = x,
                lambda_cov_names = [:elevation]
            ); K = 80
        )
        @test fit_c.converged
        @test abs(fit_c.coef[2] - 0.6) < 0.25
    end

    @testset "Distance sampling (Buckland et al. 2001)" begin
        # Continuous line transect (half-normal, multiple transects)
        eff = fill(100.0, 20) # 20 transects of length 100 m
        sim_ln = simulate_distance(
            Xoshiro(601), 0.008, eff, 20.0; survey_type = :line,
            key = :half_normal, sigma = 8.5, area = 10_000.0
        )
        fit_hn = fit_distance(sim_ln.data; key = :half_normal)
        fit_hr = fit_distance(sim_ln.data; key = :hazard_rate)
        fit_uc = fit_distance(sim_ln.data; key = :uniform_cosine)
        @test fit_hn.converged && fit_hr.converged && fit_uc.converged
        @test abs(fit_hn.density - 0.008) / 0.008 < 0.18
        @test fit_hn.density_ci[1] <= 0.008 <= fit_hn.density_ci[2]
        @test abs(fit_hn.key_params.sigma - 8.5) < 1.2
        @test fit_hn.esw !== nothing && fit_hn.edr === nothing
        @test isapprox(detection_probability(fit_hn, 0.0), 1.0; atol = 1.0e-12)
        @test 0 < detection_probability(fit_hn, 10.0) < 1.0
        @test occursin("DistanceModel", sprint(show, MIME"text/plain"(), fit_hn))
        # Half-normal should be competitive / lowest AICc on half-normal data
        cmp = compare_models(
            (;
                half_normal = fit_hn, hazard_rate = fit_hr,
                uniform_cosine = fit_uc,
            )
        )
        @test cmp.names[1] in (:half_normal, :uniform_cosine)

        # Point transect (half-normal)
        sim_pt = simulate_distance(
            Xoshiro(602), 0.005, fill(1.0, 40), 25.0;
            survey_type = :point, key = :half_normal, sigma = 11.0,
            area = 10_000.0
        )
        fit_pt = fit_distance(sim_pt.data; key = :half_normal)
        @test fit_pt.converged
        @test fit_pt.edr !== nothing && fit_pt.esw === nothing
        @test abs(fit_pt.density - 0.005) / 0.005 < 0.25
        @test haskey(parameter_draws(fit_pt; n_draws = 200, seed = 6), :edr)

        # Anderson & Pospahala (1970) / Buckland et al. (2001) binned duck nests (534 nests, 0-8 ft)
        cuts = collect(0.0:1.0:8.0)
        counts = [74, 73, 79, 66, 78, 58, 52, 54]
        duck = DistanceData(
            cuts, counts; survey_type = :line, effort = 128.75 * 5280.0,
            area = 5280.0^2
        )
        fit_duck_hn = fit_distance(duck; key = :half_normal)
        fit_duck_hr = fit_distance(duck; key = :hazard_rate)
        fit_duck_uc = fit_distance(duck; key = :uniform_cosine)
        @test fit_duck_hn.converged && fit_duck_hr.converged && fit_duck_uc.converged
        # Published Anderson & Pospahala / Buckland: P_a ≈ 0.85-0.90, f(0) ≈ 0.14-0.15 ft^-1
        @test 0.8 <= fit_duck_hn.p_a <= 0.92
        @test 0.135 <= fit_duck_hn.f0 <= 0.16
    end

    @testset "Removal / depletion sampling (Zippin 1956)" begin
        sim = simulate_removal(Xoshiro(701), 200, 0.4, 4)
        fit = fit_removal(sim.counts)
        @test fit.converged
        @test abs(fit.N - 200.0) < 35.0
        @test abs(fit.p - 0.4) < 0.1
        @test fit.N >= fit.total_removed
        @test haskey(parameter_draws(fit; n_draws = 200, seed = 11), :N)
    end
end
