# Print exact side-by-side comparison tables of EcologicalMonitoring.jl against
# R (unmarked, Distance, marked, secr) and Python (numpy/scipy) reference fixtures.

using EcologicalMonitoring
using JSON
using Printf

const FIX = joinpath(@__DIR__, "..", "test", "fixtures", "validation")
inp = JSON.parsefile(joinpath(FIX, "shared_inputs.json"))
rref = JSON.parsefile(joinpath(FIX, "r_monitoring_reference.json"))
pref = JSON.parsefile(joinpath(FIX, "py_monitoring_reference.json"))

function json_mat_int(rows)
    nr, nc = length(rows), length(rows[1])
    M = Matrix{Union{Missing,Int}}(undef, nr, nc)
    for i in 1:nr, j in 1:nc
        M[i, j] = rows[i][j] === nothing ? missing : Int(rows[i][j])
    end
    return M
end

function json_mat_float(rows)
    nr, nc = length(rows), length(rows[1])
    M = Matrix{Float64}(undef, nr, nc)
    for i in 1:nr, j in 1:nc
        M[i, j] = Float64(rows[i][j])
    end
    return M
end

function json_arr3_int(slices)
    d1, d2, d3 = length(slices), length(slices[1]), length(slices[1][1])
    A = Array{Union{Missing,Int},3}(undef, d1, d2, d3)
    for i in 1:d1, j in 1:d2, k in 1:d3
        A[i, j, k] = slices[i][j][k] === nothing ? missing : Int(slices[i][j][k])
    end
    return A
end

function row(name, jl, ref)
    diff = abs(jl - ref)
    @printf("  %-36s  JL = %12.6f  REF = %12.6f  |diff| = %.2e\n", name, jl, ref, diff)
end

println("=== R: unmarked::occu (salamander) ===")
f_sal = fit_occupancy(json_mat_int(inp["salamander"]["detections"]))
rs = rref["occu_salamander"]
row("psi", f_sal.mean_psi, rs["psi"])
row("psi_se", f_sal.mean_psi_se, rs["psi_se"])
row("p", f_sal.mean_p, rs["p"])
row("p_se", f_sal.mean_p_se, rs["p_se"])
row("loglik", f_sal.loglik, rs["loglik"])
row("aic", f_sal.aic, rs["aic"])

println("\n=== R: unmarked::occu (covariates + missing) ===")
y_cov = json_mat_int(inp["occupancy_cov"]["detections"])
hab = Float64.(inp["occupancy_cov"]["habitat"])
eff = json_mat_float(inp["occupancy_cov"]["effort"])
f_cov = fit_occupancy(OccupancyData(y_cov; site_covariates=hab, obs_covariates=eff))
rc = rref["occu_covariates"]
for (i, nm) in enumerate(["psi_int", "psi_hab", "p_int", "p_eff"])
    row(nm, f_cov.coef[i], rc["coef"][i])
    row(nm * "_se", f_cov.se[i], rc["se"][i])
end
row("loglik", f_cov.loglik, rc["loglik"])
row("aic", f_cov.aic, rc["aic"])

println("\n=== R: unmarked::occuFP (Royle-Link) ===")
f_fp = fit_false_positive_occupancy(json_mat_int(inp["false_positive"]["detections"]))
rfp = rref["occu_fp"]
row("psi", f_fp.psi, rfp["psi"])
row("psi_se", f_fp.psi_se, rfp["psi_se"])
row("p11", f_fp.p11, rfp["p11"])
row("p11_se", f_fp.p11_se, rfp["p11_se"])
row("p10", f_fp.p10, rfp["p10"])
row("p10_se", f_fp.p10_se, rfp["p10_se"])
row("loglik", f_fp.loglik, rfp["loglik"])

println("\n=== R: unmarked::colext (dynamic occupancy) ===")
f_dyn = fit_dynamic_occupancy(DynamicOccupancyData(json_arr3_int(inp["dynamic_occupancy"]["detections"])))
rd = rref["colext_dynamic"]
row("psi1", f_dyn.psi1, rd["psi1"])
row("psi1_se", f_dyn.psi1_se, rd["psi1_se"])
row("gamma", f_dyn.gamma[1], rd["gamma"])
row("gamma_se", f_dyn.gamma_se[1], rd["gamma_se"])
row("epsilon", f_dyn.epsilon[1], rd["epsilon"])
row("epsilon_se", f_dyn.epsilon_se[1], rd["epsilon_se"])
row("p", f_dyn.p[1], rd["p"])
row("p_se", f_dyn.p_se[1], rd["p_se"])
row("loglik", f_dyn.loglik, rd["loglik"])

println("\n=== R: unmarked::pcount (Poisson, K=60) ===")
f_nmp = fit_nmixture(json_mat_int(inp["nmixture_poisson"]["counts"]); mixture=:poisson,
                     K=inp["nmixture_poisson"]["K"])
rnp = rref["pcount_poisson"]
row("lambda", f_nmp.mean_lambda, rnp["lambda"])
row("lambda_se", f_nmp.mean_lambda_se, rnp["lambda_se"])
row("p", f_nmp.mean_p, rnp["p"])
row("p_se", f_nmp.mean_p_se, rnp["p_se"])
row("loglik", f_nmp.loglik, rnp["loglik"])
row("total_eb_N", f_nmp.total_abundance, rnp["total_abundance"])
row("max |eb_N - bup|", maximum(abs.(f_nmp.eb_abundance .- Float64.(rnp["eb_abundance"]))),
    0.0)

println("\n=== R: unmarked::pcount (NegBin, K=60) ===")
f_nmb = fit_nmixture(json_mat_int(inp["nmixture_negbin"]["counts"]); mixture=:negbin,
                     K=inp["nmixture_negbin"]["K"])
rnb = rref["pcount_negbin"]
row("lambda", f_nmb.mean_lambda, rnb["lambda"])
row("lambda_se", f_nmb.mean_lambda_se, rnb["lambda_se"])
row("p", f_nmb.mean_p, rnb["p"])
row("p_se", f_nmb.mean_p_se, rnb["p_se"])
row("dispersion", f_nmb.dispersion, rnb["dispersion"])
row("loglik", f_nmb.loglik, rnb["loglik"])
row("total_eb_N", f_nmb.total_abundance, rnb["total_abundance"])
row("max |eb_N - bup|", maximum(abs.(f_nmb.eb_abundance .- Float64.(rnb["eb_abundance"]))),
    0.0)

println("\n=== R: Distance::ds (half-normal & hazard-rate) ===")
ds_in = inp["distance_line"]
ddata = DistanceData(Float64.(ds_in["distances"]); survey_type=:line,
                     truncation=Float64(ds_in["truncation"]),
                     effort=Float64.(ds_in["effort"]),
                     transect_ids=Int.(ds_in["transect_ids"]),
                     area=Float64(ds_in["area"]))
f_hn = fit_distance(ddata; key=:half_normal)
rhn = rref["distance_half_normal"]
row("hn: sigma", f_hn.key_params.sigma, rhn["sigma"])
row("hn: p_a", f_hn.p_a, rhn["p_a"])
row("hn: p_a_se", f_hn.p_a_se, rhn["p_a_se"])
row("hn: esw", f_hn.esw, rhn["esw"])
row("hn: density", f_hn.density, rhn["density"])
row("hn: density_se", f_hn.density_se, rhn["density_se"])
row("hn: loglik", f_hn.loglik, rhn["loglik"])

f_hr = fit_distance(ddata; key=:hazard_rate)
rhr = rref["distance_hazard_rate"]
row("hr: sigma", f_hr.key_params.sigma, rhr["sigma"])
row("hr: shape", f_hr.key_params.shape, rhr["shape"])
row("hr: p_a", f_hr.p_a, rhr["p_a"])
row("hr: p_a_se", f_hr.p_a_se, rhr["p_a_se"])
row("hr: esw", f_hr.esw, rhr["esw"])
row("hr: density", f_hr.density, rhr["density"])
row("hr: density_se", f_hr.density_se, rhr["density_se"])
row("hr: loglik", f_hr.loglik, rhr["loglik"])

println("\n=== R: marked::crm (Lebreton 1992 Dipper CJS) ===")
dip = CaptureHistoryData(Int.(inp["dipper_cjs"]["released"]),
                         Int.(json_mat_int(inp["dipper_cjs"]["recaptures"])))
f_dc = fit_cjs(dip; phi=:constant, p=:constant)
rdc = rref["cjs_dipper_const"]
row("const: phi", f_dc.phi[1], rdc["phi"])
row("const: phi_se", f_dc.phi_se[1], rdc["phi_se"])
row("const: p", f_dc.p[1], rdc["p"])
row("const: p_se", f_dc.p_se[1], rdc["p_se"])

f_df = fit_cjs(dip; phi=Float64.(inp["dipper_cjs"]["flood"]), p=:constant)
rdf = rref["cjs_dipper_flood"]
row("flood: phi_normal", f_df.phi[1], rdf["phi_normal"])
row("flood: phi_normal_se", f_df.phi_se[1], rdf["phi_normal_se"])
row("flood: phi_flood", f_df.phi[2], rdf["phi_flood"])
row("flood: phi_flood_se", f_df.phi_se[2], rdf["phi_flood_se"])
row("flood: p", f_df.p[1], rdf["p"])
row("flood: p_se", f_df.p_se[1], rdf["p_se"])
row("delta_neg2lnl (const - flood)", 2 * (f_df.loglik - f_dc.loglik),
    rdc["neg2lnl"] - rdf["neg2lnl"])

println("\n=== R: secr::secr.fit (2D SCR, detectfn='HHN') ===")
sc_in = inp["scr_grid"]
sdata = SCRData(Int.(json_arr3_int(sc_in["captures"])),
                json_mat_float(sc_in["traps"]),
                json_mat_float(sc_in["mask"]),
                Float64(sc_in["pixel_area"]))
f_scr = fit_scr(sdata)
rsc = rref["scr_hhn"]
row("D (per unit^2)", f_scr.density, rsc["density_per_unit_sq"])
row("D_se (per unit^2)", f_scr.density_se, rsc["density_se_per_unit_sq"])
row("g0 / lambda0", f_scr.g0, rsc["lambda0"])
row("g0_se / lambda0_se", f_scr.g0_se, rsc["lambda0_se"])
row("sigma", f_scr.sigma, rsc["sigma"])
row("sigma_se", f_scr.sigma_se, rsc["sigma_se"])
row("loglik", f_scr.loglik, rsc["loglik"])
row("aic", f_scr.aic, rsc["aic"])

println("\n=== Python SciPy: multiscale eDNA, Pradel, POPAN, Closed CMR, Removal, IPM, BACI/SPRT ===")
f_edna = fit_multiscale_occupancy(MultiscaleOccupancyData(json_arr3_int(inp["multiscale_edna"]["detections"])))
pe = pref["multiscale_edna"]
row("edna: psi", f_edna.psi, pe["psi"])
row("edna: psi_se", f_edna.psi_se, pe["psi_se"])
row("edna: theta", f_edna.theta, pe["theta"])
row("edna: theta_se", f_edna.theta_se, pe["theta_se"])
row("edna: p", f_edna.p, pe["p"])
row("edna: p_se", f_edna.p_se, pe["p_se"])
row("edna: loglik", f_edna.loglik, pe["loglik"])

H_open = Int.(json_mat_int(inp["open_cmr"]["histories"]))
f_pr = fit_pradel(H_open)
ppr = pref["pradel"]
row("pradel: phi", f_pr.phi[1], ppr["phi"])
row("pradel: phi_se", f_pr.phi_se[1], ppr["phi_se"])
row("pradel: f", f_pr.f[1], ppr["f"])
row("pradel: f_se", f_pr.f_se[1], ppr["f_se"])
row("pradel: p", f_pr.p[1], ppr["p"])
row("pradel: p_se", f_pr.p_se[1], ppr["p_se"])
row("pradel: lambda", f_pr.lambda[1], ppr["lambda"])
row("pradel: lambda_se", f_pr.lambda_se[1], ppr["lambda_se"])
row("pradel: gamma", f_pr.gamma[1], ppr["gamma"])
row("pradel: gamma_se", f_pr.gamma_se[1], ppr["gamma_se"])
row("pradel: loglik", f_pr.loglik, ppr["loglik"])

f_pop = fit_popan(H_open)
ppop = pref["popan"]
row("popan: N", f_pop.N, ppop["N"])
row("popan: N_se", f_pop.N_se, ppop["N_se"])
row("popan: phi", f_pop.phi[1], ppop["phi"])
row("popan: phi_se", f_pop.phi_se[1], ppop["phi_se"])
row("popan: p", f_pop.p[1], ppop["p"])
row("popan: p_se", f_pop.p_se[1], ppop["p_se"])
row("popan: max |b - ref|", maximum(abs.(f_pop.b .- Float64.(ppop["b"]))), 0.0)
row("popan: loglik", f_pop.loglik, ppop["loglik"])

f_m0 = fit_closed_cmr(Int.(json_mat_int(inp["closed_cmr_m0"]["histories"])); model=:M0)
pm0 = pref["closed_cmr_m0"]
row("M0: N", f_m0.N, pm0["N"])
row("M0: N_se", f_m0.N_se, pm0["N_se"])
row("M0: N_ci_lo", f_m0.N_ci[1], pm0["N_ci"][1])
row("M0: N_ci_hi", f_m0.N_ci[2], pm0["N_ci"][2])
row("M0: p", f_m0.p[1], pm0["p"])
row("M0: p_se", f_m0.p_se[1], pm0["p_se"])
row("M0: loglik", f_m0.loglik, pm0["loglik"])

f_mb = fit_closed_cmr(Int.(json_mat_int(inp["closed_cmr_mb"]["histories"])); model=:Mb)
pmb = pref["closed_cmr_mb"]
row("Mb: N", f_mb.N, pmb["N"])
row("Mb: N_se", f_mb.N_se, pmb["N_se"])
row("Mb: p", f_mb.p[1], pmb["p"])
row("Mb: p_se", f_mb.p_se[1], pmb["p_se"])
row("Mb: c", f_mb.c, pmb["c"])
row("Mb: c_se", f_mb.c_se, pmb["c_se"])
row("Mb: loglik", f_mb.loglik, pmb["loglik"])

f_rem = fit_removal(Int.(inp["removal"]["counts"]))
prem = pref["removal"]
row("removal: N", f_rem.N, prem["N"])
row("removal: N_se", f_rem.N_se, prem["N_se"])
row("removal: p", f_rem.p, prem["p"])
row("removal: p_se", f_rem.p_se, prem["p_se"])
row("removal: loglik", f_rem.loglik, prem["loglik"])

di = inp["ipm"]
ipm_d = IntegratedPopulationData(; counts=Float64.(di["counts"]),
                                 adult_cmr=MArray(Int.(di["adult_released"]),
                                                  Int.(json_mat_int(di["adult_recaptures"]))),
                                 juvenile_cmr=MArray(Int.(di["juvenile_released"]),
                                                     Int.(json_mat_int(di["juvenile_recaptures"]))),
                                 broods=Int.(di["broods"]),
                                 offspring=Int.(di["offspring"]),
                                 fecundity_scale=Float64(di["fecundity_scale"]),
                                 count_model=:poisson)
f_ipm = fit_ipm(ipm_d)
pipm = pref["ipm"]
row("ipm: phi_j", f_ipm.phi_j, pipm["phi_j"])
row("ipm: phi_j_se", f_ipm.phi_j_se, pipm["phi_j_se"])
row("ipm: phi_a", f_ipm.phi_a, pipm["phi_a"])
row("ipm: phi_a_se", f_ipm.phi_a_se, pipm["phi_a_se"])
row("ipm: f", f_ipm.f, pipm["f"])
row("ipm: f_se", f_ipm.f_se, pipm["f_se"])
row("ipm: p_cmr", f_ipm.p_cmr, pipm["p_cmr"])
row("ipm: p_cmr_se", f_ipm.p_cmr_se, pipm["p_cmr_se"])
row("ipm: N_init", f_ipm.N_init, pipm["N_init"])
row("ipm: N_init_se", f_ipm.N_init_se, pipm["N_init_se"])
row("ipm: lambda", f_ipm.lambda, pipm["lambda"])
row("ipm: lambda_se", f_ipm.lambda_se, pipm["lambda_se"])
row("ipm: loglik_counts", f_ipm.loglik_counts, pipm["loglik_counts"])
row("ipm: loglik_cmr", f_ipm.loglik_cmr, pipm["loglik_cmr"])
row("ipm: loglik_productivity", f_ipm.loglik_productivity, pipm["loglik_productivity"])
row("ipm: loglik", f_ipm.loglik, pipm["loglik"])

bs = inp["baci_sprt"]
bc = bs["baci"]
bp = baci_power(; effect_size=bc["effect_size"], sigma_obs=bc["sigma_obs"],
                sigma_site=bc["sigma_site"], n_control=bc["n_control"],
                n_impact=bc["n_impact"], n_before=bc["n_before"], n_after=bc["n_after"],
                alpha=bc["alpha"], paired=true)
bu = baci_power(; effect_size=bc["effect_size"], sigma_obs=bc["sigma_obs"],
                sigma_site=bc["sigma_site"], n_control=bc["n_control"],
                n_impact=bc["n_impact"], n_before=bc["n_before"], n_after=bc["n_after"],
                alpha=bc["alpha"], paired=false)
pbs = pref["baci_sprt"]
row("baci paired power", bp.power, pbs["baci_paired_power"])
row("baci paired se", bp.se_effect, pbs["baci_paired_se"])
row("baci unpaired power", bu.power, pbs["baci_unpaired_power"])
row("baci unpaired se", bu.se_effect, pbs["baci_unpaired_se"])
sb = bs["sprt_bern"]
rb = sprt_test(Int.(sb["observations"]); h0=sb["h0"], h1=sb["h1"], alpha=sb["alpha"],
               beta=sb["beta"])
sp = bs["sprt_pois"]
rp = sprt_test(Int.(sp["observations"]); distribution=:poisson, h0=sp["h0"], h1=sp["h1"],
               alpha=sp["alpha"], beta=sp["beta"])
row("sprt lower", rb.lower, pbs["sprt_lower"])
row("sprt upper", rb.upper, pbs["sprt_upper"])
row("sprt bern max |llr|", maximum(abs.(rb.llr .- Float64.(pbs["sprt_bern"]["llr"]))), 0.0)
row("sprt pois max |llr|", maximum(abs.(rp.llr .- Float64.(pbs["sprt_pois"]["llr"]))), 0.0)
