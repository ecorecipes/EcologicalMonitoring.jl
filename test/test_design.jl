@testset "Survey design, power analysis, and SPRT" begin
    @testset "MacKenzie & Royle (2005) optimal occupancy design" begin
        # Lower detection probability requires more repeat visits per site.
        d_low_p = optimal_occupancy_design(
            0.5, 0.25; budget = 200.0, site_cost = 0.0,
            visit_cost = 1.0
        )
        d_high_p = optimal_occupancy_design(
            0.5, 0.7; budget = 200.0, site_cost = 0.0,
            visit_cost = 1.0
        )
        @test d_low_p.K > d_high_p.K
        @test d_high_p.K in (2, 3)
        @test d_low_p.S * d_low_p.K <= 200.0
        @test d_low_p.expected_se == minimum(r.expected_se for r in d_low_p.profile)

        # Positive site setup/travel cost pushes optimal K higher
        d_travel = optimal_occupancy_design(
            0.5, 0.5; budget = 500.0, site_cost = 4.0,
            visit_cost = 1.0
        )
        d_notravel = optimal_occupancy_design(
            0.5, 0.5; budget = 500.0, site_cost = 0.0,
            visit_cost = 1.0
        )
        @test d_travel.K >= d_notravel.K

        # Target SE mode achieves expected_se <= target_se
        d_se = optimal_occupancy_design(
            0.5, 0.4; target_se = 0.05, site_cost = 1.0,
            visit_cost = 1.0
        )
        @test d_se.expected_se <= 0.05 + 1.0e-12
    end

    @testset "3-level eDNA Fisher-information optimal allocation" begin
        ed = optimal_edna_design(
            0.5, 0.6, 0.75; budget = 1000.0, site_cost = 10.0,
            sample_cost = 3.0, pcr_cost = 1.0, max_samples = 6, max_pcrs = 6
        )
        @test ed isa OptimalEDNADesign
        @test ed.S >= 1 && ed.J >= 2 && ed.K >= 2
        @test ed.total_cost <= 1000.0
        @test isfinite(ed.expected_se) && ed.expected_se > 0
        @test isapprox(ed.expected_se, sqrt(ed.asymptotic_var); atol = 1.0e-12)
        @test 0.0 < ed.p_sample < 1.0 && 0.0 < ed.p_site < 1.0
        @test ed.expected_se == minimum(c.expected_se for c in ed.candidates)
        @test occursin("OptimalEDNADesign", sprint(show, ed))
        @test occursin("candidates", sprint(show, MIME("text/plain"), ed))
    end

    @testset "BACI and trend power analysis (analytical vs Monte Carlo)" begin
        b_ana = baci_power(;
            effect_size = 1.5, sigma_obs = 1.2, sigma_site = 2.0, n_control = 10,
            n_impact = 10, n_before = 4, n_after = 4, paired = true
        )
        b_mc = baci_power(;
            effect_size = 1.5, sigma_obs = 1.2, sigma_site = 2.0, n_control = 10,
            n_impact = 10, n_before = 4, n_after = 4, paired = true, n_sim = 4000,
            seed = 42
        )
        @test 0.05 < b_ana.power < 1.0
        @test abs(b_ana.power - b_mc.power) < 0.03
        # Unpaired design with large site random effect has strictly lower power than paired!
        b_unp = baci_power(;
            effect_size = 1.5, sigma_obs = 1.2, sigma_site = 2.0, n_control = 10,
            n_impact = 10, n_before = 4, n_after = 4, paired = false
        )
        @test b_unp.power < b_ana.power
        # Poisson Monte Carlo BACI
        b_pois = baci_power(;
            effect_size = -4.0, baseline_mean = 15.0, sigma_obs = 1.0,
            n_control = 8, n_impact = 8, n_before = 3, n_after = 3,
            model = :poisson, n_sim = 500, seed = 43
        )
        @test 0.5 < b_pois.power <= 1.0

        # Trend power: analytical vs Monte Carlo agreement
        t_ana = trend_power(; annual_change = -0.06, n_years = 10, n_sites = 5, sigma_obs = 0.25)
        t_mc = trend_power(;
            annual_change = -0.06, n_years = 10, n_sites = 5, sigma_obs = 0.25,
            n_sim = 4000, seed = 44
        )
        @test abs(t_ana.power - t_mc.power) < 0.03
        # More years or more sites increases power
        t_more = trend_power(; annual_change = -0.06, n_years = 15, n_sites = 5, sigma_obs = 0.25)
        @test t_more.power > t_ana.power
    end

    @testset "Wald Sequential Probability Ratio Test (SPRT)" begin
        thr = sprt_thresholds(; alpha = 0.05, beta = 0.1)
        @test thr.lower < 0 < thr.upper
        @test isapprox(thr.lower, log(0.1 / 0.95); atol = 1.0e-12)
        @test isapprox(thr.upper, log(0.9 / 0.05); atol = 1.0e-12)

        # Bernoulli: stream of detections rejects low-prevalence H0
        rng = Xoshiro(99)
        y_hi = [rand(rng) < 0.5 ? 1 : 0 for _ in 1:60]
        r_hi = sprt_test(y_hi; h0 = 0.05, h1 = 0.35, distribution = :bernoulli)
        @test r_hi.decision === :reject_h0
        @test r_hi.stopping_n !== nothing && r_hi.stopping_n < 60
        @test r_hi.asn_h0 > 0 && r_hi.asn_h1 > 0

        # Bernoulli: stream of zeros accepts eradication/low-prevalence H0
        r_lo = sprt_test(zeros(Int, 40); h0 = 0.05, h1 = 0.35, distribution = :bernoulli)
        @test r_lo.decision === :accept_h0

        # Poisson and Normal SPRT
        r_pois = sprt_test(fill(6, 20); h0 = 2.0, h1 = 5.0, distribution = :poisson)
        @test r_pois.decision === :reject_h0
        r_norm = sprt_test(fill(-0.2, 30); h0 = 0.0, h1 = 1.0, distribution = :normal, sigma = 1.0)
        @test r_norm.decision === :accept_h0
    end
end
