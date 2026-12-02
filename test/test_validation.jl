@testset "Cross-language validation (R & Python reference fixtures)" begin
    fix_dir = joinpath(@__DIR__, "fixtures", "validation")
    inp = JSON.parsefile(joinpath(fix_dir, "shared_inputs.json"))
    rref = JSON.parsefile(joinpath(fix_dir, "r_monitoring_reference.json"))
    pref = JSON.parsefile(joinpath(fix_dir, "py_monitoring_reference.json"))

    function _jmat_int(rows)
        nr, nc = length(rows), length(rows[1])
        M = Matrix{Union{Missing, Int}}(undef, nr, nc)
        for i in 1:nr, j in 1:nc
            M[i, j] = rows[i][j] === nothing ? missing : Int(rows[i][j])
        end
        return M
    end

    function _jmat_float(rows)
        nr, nc = length(rows), length(rows[1])
        M = Matrix{Float64}(undef, nr, nc)
        for i in 1:nr, j in 1:nc
            M[i, j] = Float64(rows[i][j])
        end
        return M
    end

    function _jarr3_int(slices)
        d1, d2, d3 = length(slices), length(slices[1]), length(slices[1][1])
        A = Array{Union{Missing, Int}, 3}(undef, d1, d2, d3)
        for i in 1:d1, j in 1:d2, k in 1:d3
            A[i, j, k] = slices[i][j][k] === nothing ? missing : Int(slices[i][j][k])
        end
        return A
    end

    @testset "Fixture provenance" begin
        @test rref["provenance"]["unmarked"] == "1.5.2"
        @test rref["provenance"]["Distance"] == "2.0.1"
        @test rref["provenance"]["marked"] == "1.2.8"
        @test rref["provenance"]["secr"] == "5.6.1"
        @test pref["provenance"]["numpy"] == "2.0.2"
        @test pref["provenance"]["scipy"] == "1.13.1"
    end

    @testset "R unmarked::occu (salamander & covariates)" begin
        f_sal = fit_occupancy(_jmat_int(inp["salamander"]["detections"]))
        rs = rref["occu_salamander"]
        @test isapprox(f_sal.mean_psi, rs["psi"]; atol = 1.0e-6)
        @test isapprox(f_sal.mean_psi_se, rs["psi_se"]; atol = 1.0e-6)
        @test isapprox(f_sal.mean_p, rs["p"]; atol = 1.0e-6)
        @test isapprox(f_sal.mean_p_se, rs["p_se"]; atol = 1.0e-6)
        @test isapprox(f_sal.coef, Float64.(rs["coef"]); atol = 1.0e-5)
        @test isapprox(f_sal.se, Float64.(rs["se"]); atol = 1.0e-5)
        @test isapprox(f_sal.loglik, rs["loglik"]; atol = 1.0e-9)
        @test isapprox(f_sal.aic, rs["aic"]; atol = 1.0e-9)

        y_cov = _jmat_int(inp["occupancy_cov"]["detections"])
        hab = Float64.(inp["occupancy_cov"]["habitat"])
        eff = _jmat_float(inp["occupancy_cov"]["effort"])
        f_cov = fit_occupancy(OccupancyData(y_cov; site_covariates = hab, obs_covariates = eff))
        rc = rref["occu_covariates"]
        @test isapprox(f_cov.coef, Float64.(rc["coef"]); atol = 1.0e-5)
        @test isapprox(f_cov.se, Float64.(rc["se"]); atol = 1.0e-6)
        @test isapprox(f_cov.loglik, rc["loglik"]; atol = 1.0e-8)
        @test isapprox(f_cov.aic, rc["aic"]; atol = 1.0e-8)
    end

    @testset "R unmarked::occuFP (Royle-Link false positives)" begin
        f_fp = fit_false_positive_occupancy(_jmat_int(inp["false_positive"]["detections"]))
        rfp = rref["occu_fp"]
        @test isapprox(f_fp.psi, rfp["psi"]; atol = 1.0e-6)
        @test isapprox(f_fp.psi_se, rfp["psi_se"]; atol = 1.0e-6)
        @test isapprox(f_fp.p11, rfp["p11"]; atol = 1.0e-6)
        @test isapprox(f_fp.p11_se, rfp["p11_se"]; atol = 1.0e-6)
        @test isapprox(f_fp.p10, rfp["p10"]; atol = 1.0e-6)
        @test isapprox(f_fp.p10_se, rfp["p10_se"]; atol = 1.0e-6)
        @test isapprox(f_fp.loglik, rfp["loglik"]; atol = 1.0e-9)
        @test isapprox(f_fp.aic, rfp["aic"]; atol = 1.0e-9)
    end

    @testset "R unmarked::colext (dynamic multi-season occupancy)" begin
        arr_dyn = _jarr3_int(inp["dynamic_occupancy"]["detections"])
        f_dyn = fit_dynamic_occupancy(DynamicOccupancyData(arr_dyn))
        rd = rref["colext_dynamic"]
        @test isapprox(f_dyn.psi1, rd["psi1"]; atol = 1.0e-4)
        @test isapprox(f_dyn.psi1_se, rd["psi1_se"]; atol = 1.0e-5)
        @test isapprox(f_dyn.gamma[1], rd["gamma"]; atol = 1.0e-4)
        @test isapprox(f_dyn.gamma_se[1], rd["gamma_se"]; atol = 1.0e-5)
        @test isapprox(f_dyn.epsilon[1], rd["epsilon"]; atol = 1.0e-4)
        @test isapprox(f_dyn.epsilon_se[1], rd["epsilon_se"]; atol = 1.0e-5)
        @test isapprox(f_dyn.p[1], rd["p"]; atol = 1.0e-4)
        @test isapprox(f_dyn.p_se[1], rd["p_se"]; atol = 1.0e-5)
        @test isapprox(f_dyn.loglik, rd["loglik"]; atol = 1.0e-5)
        @test isapprox(f_dyn.aic, rd["aic"]; atol = 1.0e-5)
    end

    @testset "R unmarked::pcount (Poisson & NegBin N-mixture + ranef/bup)" begin
        f_nmp = fit_nmixture(
            _jmat_int(inp["nmixture_poisson"]["counts"]);
            mixture = :poisson, K = Int(inp["nmixture_poisson"]["K"])
        )
        rnp = rref["pcount_poisson"]
        @test isapprox(f_nmp.mean_lambda, rnp["lambda"]; atol = 1.0e-4)
        @test isapprox(f_nmp.mean_lambda_se, rnp["lambda_se"]; atol = 1.0e-4)
        @test isapprox(f_nmp.mean_p, rnp["p"]; atol = 1.0e-4)
        @test isapprox(f_nmp.mean_p_se, rnp["p_se"]; atol = 1.0e-4)
        @test isapprox(f_nmp.loglik, rnp["loglik"]; atol = 1.0e-6)
        @test isapprox(f_nmp.aic, rnp["aic"]; atol = 1.0e-6)
        @test maximum(abs.(f_nmp.eb_abundance .- Float64.(rnp["eb_abundance"]))) < 5.0e-4
        @test isapprox(f_nmp.total_abundance, rnp["total_abundance"]; atol = 1.0e-2)

        f_nmb = fit_nmixture(
            _jmat_int(inp["nmixture_negbin"]["counts"]);
            mixture = :negbin, K = Int(inp["nmixture_negbin"]["K"])
        )
        rnb = rref["pcount_negbin"]
        @test isapprox(f_nmb.mean_lambda, rnb["lambda"]; atol = 1.0e-5)
        @test isapprox(f_nmb.mean_lambda_se, rnb["lambda_se"]; atol = 1.0e-5)
        @test isapprox(f_nmb.mean_p, rnb["p"]; atol = 1.0e-5)
        @test isapprox(f_nmb.mean_p_se, rnb["p_se"]; atol = 1.0e-5)
        @test isapprox(f_nmb.dispersion, rnb["dispersion"]; atol = 5.0e-5)
        @test isapprox(f_nmb.loglik, rnb["loglik"]; atol = 1.0e-8)
        @test isapprox(f_nmb.aic, rnb["aic"]; atol = 1.0e-8)
        @test maximum(abs.(f_nmb.eb_abundance .- Float64.(rnb["eb_abundance"]))) < 5.0e-5
        @test isapprox(f_nmb.total_abundance, rnb["total_abundance"]; atol = 1.0e-3)
    end

    @testset "R Distance::ds (half-normal & hazard-rate line transect)" begin
        ds_in = inp["distance_line"]
        ddata = DistanceData(
            Float64.(ds_in["distances"]);
            survey_type = :line,
            truncation = Float64(ds_in["truncation"]),
            effort = Float64.(ds_in["effort"]),
            transect_ids = Int.(ds_in["transect_ids"]),
            area = Float64(ds_in["area"])
        )

        f_hn = fit_distance(ddata; key = :half_normal)
        rhn = rref["distance_half_normal"]
        @test isapprox(f_hn.key_params.sigma, rhn["sigma"]; atol = 1.0e-5)
        @test isapprox(f_hn.p_a, rhn["p_a"]; atol = 1.0e-6)
        @test isapprox(f_hn.esw, rhn["esw"]; atol = 1.0e-5)
        @test isapprox(f_hn.density, rhn["density"]; atol = 1.0e-6)
        @test isapprox(f_hn.abundance, rhn["abundance"]; atol = 1.0e-4)
        @test isapprox(f_hn.loglik, rhn["loglik"]; atol = 1.0e-8)
        @test isapprox(f_hn.aic, rhn["aic"]; atol = 1.0e-8)
        # Distance/mrds uses BHHH outer-product-of-scores information, whereas we use
        # exact observed Fisher information (within ~2% on this sample).
        @test isapprox(f_hn.p_a_se, rhn["p_a_se"]; rtol = 0.025)
        @test isapprox(f_hn.density_se, rhn["density_se"]; rtol = 0.015)

        f_hr = fit_distance(ddata; key = :hazard_rate)
        rhr = rref["distance_hazard_rate"]
        @test isapprox(f_hr.key_params.sigma, rhr["sigma"]; atol = 1.0e-2)
        @test isapprox(f_hr.key_params.shape, rhr["shape"]; atol = 2.0e-3)
        @test isapprox(f_hr.p_a, rhr["p_a"]; atol = 5.0e-4)
        @test isapprox(f_hr.esw, rhr["esw"]; atol = 1.0e-2)
        @test isapprox(f_hr.density, rhr["density"]; atol = 1.0e-5)
        @test isapprox(f_hr.abundance, rhr["abundance"]; atol = 0.1)
        @test isapprox(f_hr.loglik, rhr["loglik"]; atol = 2.0e-4)
        @test f_hr.loglik >= rhr["loglik"]
    end

    @testset "R marked::crm (Lebreton 1992 Dipper CJS)" begin
        dip = CaptureHistoryData(
            Int.(inp["dipper_cjs"]["released"]),
            Int.(_jmat_int(inp["dipper_cjs"]["recaptures"]))
        )
        f_dc = fit_cjs(dip; phi = :constant, p = :constant)
        rdc = rref["cjs_dipper_const"]
        @test isapprox(f_dc.phi[1], rdc["phi"]; atol = 1.0e-4)
        @test isapprox(f_dc.phi_se[1], rdc["phi_se"]; atol = 1.0e-5)
        @test isapprox(f_dc.p[1], rdc["p"]; atol = 1.0e-4)
        @test isapprox(f_dc.p_se[1], rdc["p_se"]; atol = 1.0e-5)

        f_df = fit_cjs(dip; phi = Float64.(inp["dipper_cjs"]["flood"]), p = :constant)
        rdf = rref["cjs_dipper_flood"]
        @test isapprox(f_df.phi[1], rdf["phi_normal"]; atol = 1.0e-5)
        @test isapprox(f_df.phi_se[1], rdf["phi_normal_se"]; atol = 1.0e-6)
        @test isapprox(f_df.phi[2], rdf["phi_flood"]; atol = 1.0e-5)
        @test isapprox(f_df.phi_se[2], rdf["phi_flood_se"]; atol = 1.0e-6)
        @test isapprox(f_df.p[1], rdf["p"]; atol = 1.0e-5)
        @test isapprox(f_df.p_se[1], rdf["p_se"]; atol = 1.0e-6)
        # Likelihood-ratio statistic (combinatorial m-array constant cancels identically)
        @test isapprox(
            2.0 * (f_df.loglik - f_dc.loglik),
            rdc["neg2lnl"] - rdf["neg2lnl"]; atol = 1.0e-5
        )
    end

    @testset "R secr::secr.fit (2D SCR, detectfn = 'HHN')" begin
        sc_in = inp["scr_grid"]
        sdata = SCRData(
            Int.(_jarr3_int(sc_in["captures"])),
            _jmat_float(sc_in["traps"]),
            _jmat_float(sc_in["mask"]),
            Float64(sc_in["pixel_area"])
        )
        f_scr = fit_scr(sdata)
        rsc = rref["scr_hhn"]
        @test isapprox(f_scr.density, rsc["density_per_unit_sq"]; atol = 1.0e-5)
        @test isapprox(f_scr.g0, rsc["lambda0"]; atol = 1.0e-6)
        @test isapprox(f_scr.sigma, rsc["sigma"]; atol = 1.0e-6)
        @test isapprox(f_scr.loglik, rsc["loglik"]; atol = 1.0e-8)
        @test isapprox(f_scr.aic, rsc["aic"]; atol = 1.0e-3)
        # Delta-method SE agrees within 0.5%, and exact log-normal SE matches secr::predict
        @test isapprox(f_scr.density_se, rsc["density_se_per_unit_sq"]; rtol = 5.0e-3)
        @test isapprox(f_scr.g0_se, rsc["lambda0_se"]; rtol = 5.0e-3)
        @test isapprox(f_scr.sigma_se, rsc["sigma_se"]; rtol = 2.0e-3)
        @test isapprox(
            f_scr.density * sqrt(expm1(f_scr.se[1]^2)),
            rsc["density_se_per_unit_sq"]; atol = 2.0e-4
        )
        @test isapprox(
            f_scr.g0 * sqrt(expm1(f_scr.se[2]^2)),
            rsc["lambda0_se"]; atol = 2.0e-5
        )
        @test isapprox(
            f_scr.sigma * sqrt(expm1(f_scr.se[3]^2)),
            rsc["sigma_se"]; atol = 2.0e-5
        )
    end

    @testset "Python SciPy: multiscale eDNA occupancy" begin
        arr_edna = _jarr3_int(inp["multiscale_edna"]["detections"])
        f_edna = fit_multiscale_occupancy(MultiscaleOccupancyData(arr_edna))
        pe = pref["multiscale_edna"]
        @test isapprox(f_edna.psi, pe["psi"]; atol = 1.0e-6)
        @test isapprox(f_edna.psi_se, pe["psi_se"]; atol = 2.0e-5)
        @test isapprox(f_edna.theta, pe["theta"]; atol = 1.0e-6)
        @test isapprox(f_edna.theta_se, pe["theta_se"]; atol = 1.0e-5)
        @test isapprox(f_edna.p, pe["p"]; atol = 1.0e-6)
        @test isapprox(f_edna.p_se, pe["p_se"]; atol = 1.0e-5)
        @test isapprox(f_edna.loglik, pe["loglik"]; atol = 1.0e-9)
        @test isapprox(f_edna.aic, pe["aic"]; atol = 1.0e-9)
    end

    @testset "Python SciPy: Pradel & POPAN open-population CMR" begin
        H_open = Int.(_jmat_int(inp["open_cmr"]["histories"]))

        f_pr = fit_pradel(H_open)
        ppr = pref["pradel"]
        @test isapprox(f_pr.phi[1], ppr["phi"]; atol = 1.0e-7)
        @test isapprox(f_pr.phi_se[1], ppr["phi_se"]; atol = 5.0e-6)
        @test isapprox(f_pr.f[1], ppr["f"]; atol = 1.0e-7)
        @test isapprox(f_pr.f_se[1], ppr["f_se"]; atol = 5.0e-6)
        @test isapprox(f_pr.p[1], ppr["p"]; atol = 1.0e-7)
        @test isapprox(f_pr.p_se[1], ppr["p_se"]; atol = 5.0e-6)
        @test isapprox(f_pr.lambda[1], ppr["lambda"]; atol = 1.0e-7)
        @test isapprox(f_pr.lambda_se[1], ppr["lambda_se"]; atol = 5.0e-6)
        @test isapprox(f_pr.gamma[1], ppr["gamma"]; atol = 1.0e-7)
        @test isapprox(f_pr.gamma_se[1], ppr["gamma_se"]; atol = 5.0e-6)
        @test isapprox(f_pr.loglik, ppr["loglik"]; atol = 1.0e-9)
        @test isapprox(f_pr.aic, ppr["aic"]; atol = 1.0e-9)

        f_pop = fit_popan(H_open)
        ppop = pref["popan"]
        @test isapprox(f_pop.N, ppop["N"]; atol = 5.0e-5)
        @test isapprox(f_pop.N_se, ppop["N_se"]; atol = 2.0e-3)
        @test isapprox(f_pop.phi[1], ppop["phi"]; atol = 1.0e-7)
        @test isapprox(f_pop.phi_se[1], ppop["phi_se"]; atol = 1.0e-5)
        @test isapprox(f_pop.p[1], ppop["p"]; atol = 1.0e-7)
        @test isapprox(f_pop.p_se[1], ppop["p_se"]; atol = 1.0e-5)
        @test isapprox(f_pop.b, Float64.(ppop["b"]); atol = 1.0e-6)
        @test isapprox(f_pop.loglik, ppop["loglik"]; atol = 1.0e-8)
        @test isapprox(f_pop.aic, ppop["aic"]; atol = 1.0e-8)
    end

    @testset "Python SciPy: Closed CMR (M0, Mb) & Zippin removal" begin
        f_m0 = fit_closed_cmr(Int.(_jmat_int(inp["closed_cmr_m0"]["histories"])); model = :M0)
        pm0 = pref["closed_cmr_m0"]
        @test isapprox(f_m0.N, pm0["N"]; atol = 1.0e-6)
        @test isapprox(f_m0.N_se, pm0["N_se"]; atol = 1.0e-3)
        @test isapprox(f_m0.N_ci[1], pm0["N_ci"][1]; atol = 1.0e-10)
        @test isapprox(f_m0.N_ci[2], pm0["N_ci"][2]; atol = 1.0e-10)
        @test isapprox(f_m0.p[1], pm0["p"]; atol = 1.0e-7)
        @test isapprox(f_m0.p_se[1], pm0["p_se"]; atol = 1.0e-5)
        @test isapprox(f_m0.loglik, pm0["loglik"]; atol = 1.0e-10)

        f_mb = fit_closed_cmr(Int.(_jmat_int(inp["closed_cmr_mb"]["histories"])); model = :Mb)
        pmb = pref["closed_cmr_mb"]
        @test isapprox(f_mb.N, pmb["N"]; atol = 5.0e-5)
        @test isapprox(f_mb.N_se, pmb["N_se"]; rtol = 5.0e-4)
        @test isapprox(f_mb.p[1], pmb["p"]; atol = 1.0e-7)
        @test isapprox(f_mb.p_se[1], pmb["p_se"]; atol = 5.0e-5)
        @test isapprox(f_mb.c, pmb["c"]; atol = 1.0e-7)
        @test isapprox(f_mb.c_se, pmb["c_se"]; atol = 5.0e-6)
        @test isapprox(f_mb.loglik, pmb["loglik"]; atol = 1.0e-10)

        f_rem = fit_removal(Int.(inp["removal"]["counts"]))
        prem = pref["removal"]
        @test isapprox(f_rem.N, prem["N"]; atol = 5.0e-5)
        @test isapprox(f_rem.N_se, prem["N_se"]; atol = 5.0e-3)
        @test isapprox(f_rem.p, prem["p"]; atol = 1.0e-6)
        @test isapprox(f_rem.p_se, prem["p_se"]; atol = 5.0e-5)
        @test isapprox(f_rem.loglik, prem["loglik"]; atol = 1.0e-10)
    end

    @testset "Python SciPy: Integrated Population Model (IPM)" begin
        di = inp["ipm"]
        ipm_d = IntegratedPopulationData(;
            counts = Float64.(di["counts"]),
            adult_cmr = MArray(
                Int.(di["adult_released"]),
                Int.(_jmat_int(di["adult_recaptures"]))
            ),
            juvenile_cmr = MArray(
                Int.(di["juvenile_released"]),
                Int.(_jmat_int(di["juvenile_recaptures"]))
            ),
            broods = Int.(di["broods"]),
            offspring = Int.(di["offspring"]),
            fecundity_scale = Float64(di["fecundity_scale"]),
            count_model = :poisson
        )
        f_ipm = fit_ipm(ipm_d)
        pipm = pref["ipm"]
        @test isapprox(f_ipm.phi_j, pipm["phi_j"]; atol = 1.0e-6)
        @test isapprox(f_ipm.phi_j_se, pipm["phi_j_se"]; atol = 1.0e-5)
        @test isapprox(f_ipm.phi_a, pipm["phi_a"]; atol = 1.0e-6)
        @test isapprox(f_ipm.phi_a_se, pipm["phi_a_se"]; atol = 1.0e-5)
        @test isapprox(f_ipm.f, pipm["f"]; atol = 1.0e-6)
        @test isapprox(f_ipm.f_se, pipm["f_se"]; atol = 1.0e-5)
        @test isapprox(f_ipm.p_cmr, pipm["p_cmr"]; atol = 1.0e-6)
        @test isapprox(f_ipm.p_cmr_se, pipm["p_cmr_se"]; atol = 1.0e-5)
        @test isapprox(f_ipm.N_init, pipm["N_init"]; atol = 1.0e-6)
        @test isapprox(f_ipm.N_init_se, pipm["N_init_se"]; atol = 1.0e-4)
        @test isapprox(f_ipm.lambda, pipm["lambda"]; atol = 1.0e-6)
        @test isapprox(f_ipm.lambda_se, pipm["lambda_se"]; atol = 1.0e-5)
        @test isapprox(f_ipm.loglik_counts, pipm["loglik_counts"]; atol = 5.0e-6)
        @test isapprox(f_ipm.loglik_cmr, pipm["loglik_cmr"]; atol = 5.0e-6)
        @test isapprox(f_ipm.loglik_productivity, pipm["loglik_productivity"]; atol = 5.0e-6)
        @test isapprox(f_ipm.loglik, pipm["loglik"]; atol = 1.0e-9)
    end

    @testset "Python SciPy: BACI power & Wald SPRT" begin
        bs = inp["baci_sprt"]
        bc = bs["baci"]
        pbs = pref["baci_sprt"]

        bp = baci_power(;
            effect_size = bc["effect_size"], sigma_obs = bc["sigma_obs"],
            sigma_site = bc["sigma_site"], n_control = bc["n_control"],
            n_impact = bc["n_impact"], n_before = bc["n_before"],
            n_after = bc["n_after"], alpha = bc["alpha"], paired = true
        )
        bu = baci_power(;
            effect_size = bc["effect_size"], sigma_obs = bc["sigma_obs"],
            sigma_site = bc["sigma_site"], n_control = bc["n_control"],
            n_impact = bc["n_impact"], n_before = bc["n_before"],
            n_after = bc["n_after"], alpha = bc["alpha"], paired = false
        )
        @test isapprox(bp.power, pbs["baci_paired_power"]; atol = 1.0e-11)
        @test isapprox(bp.se_effect, pbs["baci_paired_se"]; atol = 1.0e-12)
        @test isapprox(bu.power, pbs["baci_unpaired_power"]; atol = 1.0e-11)
        @test isapprox(bu.se_effect, pbs["baci_unpaired_se"]; atol = 1.0e-12)

        sb = bs["sprt_bern"]
        rb = sprt_test(
            Int.(sb["observations"]); h0 = sb["h0"], h1 = sb["h1"],
            alpha = sb["alpha"], beta = sb["beta"]
        )
        @test isapprox(rb.lower, pbs["sprt_lower"]; atol = 1.0e-12)
        @test isapprox(rb.upper, pbs["sprt_upper"]; atol = 1.0e-12)
        @test string(rb.decision) == pbs["sprt_bern"]["decision"]
        @test rb.stopping_n == pbs["sprt_bern"]["stopping_n"]
        @test isapprox(rb.llr, Float64.(pbs["sprt_bern"]["llr"]); atol = 1.0e-12)

        sp = bs["sprt_pois"]
        rp = sprt_test(
            Int.(sp["observations"]); distribution = :poisson, h0 = sp["h0"],
            h1 = sp["h1"], alpha = sp["alpha"], beta = sp["beta"]
        )
        @test string(rp.decision) == pbs["sprt_pois"]["decision"]
        @test rp.stopping_n == pbs["sprt_pois"]["stopping_n"]
        @test isapprox(rp.llr, Float64.(pbs["sprt_pois"]["llr"]); atol = 1.0e-12)
    end
end
