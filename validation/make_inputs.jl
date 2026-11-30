# Generate clean, deterministic, licence-free shared validation inputs for cross-checking
# EcologicalMonitoring.jl against R (`unmarked`, `Distance`, `marked`, `secr`) and Python
# (`numpy`, `scipy`). Never copies datasets from GPL R packages.
#
# Run from the package root:
#   julia +1.13 --project=validation/gen validation/make_inputs.jl
# or with JSON available in a temp environment alongside EcologicalMonitoring.

using EcologicalMonitoring
using JSON
using Random: Xoshiro

const ROOT = normpath(joinpath(@__DIR__, ".."))
const OUT = joinpath(ROOT, "test", "fixtures", "validation", "shared_inputs.json")

function to_nested(M::AbstractMatrix)
    return [Any[M[i, j] === missing ? nothing : M[i, j]
                for j in axes(M, 2)] for i in axes(M, 1)]
end

function to_nested3(A::AbstractArray{T,3}) where {T}
    return [[Any[A[i, j, k] === missing ? nothing : A[i, j, k]
                 for k in axes(A, 3)] for j in axes(A, 2)] for i in axes(A, 1)]
end

# Construct exact capture histories whose CJS m-array matches `released` and `recaptures`
# identically (greedy pairing of recaptures onto newly-released cohorts at each occasion).
function histories_from_marray(released::Vector{Int}, recaptures::Matrix{Int})
    K = length(released)
    T = K + 1
    H_rows = Vector{Vector{Int}}()
    # Track pools of individuals currently active at occasion `t` (index into H_rows)
    active = [Int[] for _ in 1:T]
    for t in 1:K
        # Ensure `released[t]` individuals are present at occasion t
        need = released[t] - length(active[t])
        @assert need >= 0 "inconsistent m-array at occasion $t"
        for _ in 1:need
            row = zeros(Int, T)
            row[t] = 1
            push!(H_rows, row)
            push!(active[t], length(H_rows))
        end
        # Assign first recaptures from `active[t]`
        cursor = 1
        for j in t:K
            cnt = recaptures[t, j]
            for _ in 1:cnt
                idx = active[t][cursor]
                cursor += 1
                H_rows[idx][j + 1] = 1
                push!(active[j + 1], idx)
            end
        end
    end
    H = reduce(vcat, [r' for r in H_rows])
    ma = m_array(H)
    @assert ma.released == released && ma.recaptures == recaptures
    return H
end

function build_inputs()
    # 1. MacKenzie et al. (2002/2006) Blue Ridge salamander exact sufficient matrix (39x5)
    Y_sal = zeros(Int, 39, 5)
    for i in 1:10
        Y_sal[i, 1] = 1
    end
    for i in 11:15
        Y_sal[i, 1:2] .= 1
    end
    for i in 16:17
        Y_sal[i, 1:3] .= 1
    end
    Y_sal[18, 1:4] .= 1

    # 2. Single-season occupancy with site & visit covariates + missing visits
    rng2 = Xoshiro(202601)
    S2, K2 = 120, 4
    hab = round.(randn(rng2, S2); digits=4)
    eff = round.(randn(rng2, S2, K2); digits=4)
    ψ2 = 1.0 ./ (1.0 .+ exp.(-(0.25 .+ 1.1 .* hab)))
    p2 = 1.0 ./ (1.0 .+ exp.(-(-0.15 .+ 0.75 .* eff)))
    sim_occ_cov = simulate_occupancy(rng2, S2, K2, ψ2, p2; missing_prob=0.08)

    # 3. Royle & Link (2006) false-positive occupancy (200x5)
    sim_fp = simulate_false_positive_occupancy(Xoshiro(202602), 200, 5, 0.45, 0.70, 0.08)

    # 4. Dynamic multi-season occupancy (120 sites x 4 seasons x 3 visits)
    sim_dyn = simulate_dynamic_occupancy(Xoshiro(202603), 120, 4, 3, 0.60, 0.25, 0.20,
                                         0.65)

    # 5. N-mixture Poisson & NegBin (80 sites x 4 visits, K = 60)
    sim_nm_p = simulate_nmixture(Xoshiro(202604), 80, 4, 5.0, 0.55; mixture=:poisson)
    sim_nm_nb = simulate_nmixture(Xoshiro(202605), 80, 4, 4.5, 0.50; mixture=:negbin,
                                  dispersion=2.5)

    # 6. Distance sampling: continuous multi-transect line survey (15 transects x 100 m, w = 20 m)
    eff_ds = fill(100.0, 15)
    sim_ds = simulate_distance(Xoshiro(202606), 0.008, eff_ds, 20.0; survey_type=:line,
                               key=:half_normal, sigma=8.5, area=10_000.0)
    dists_rounded = round.(sim_ds.data.distances; digits=6)

    # 7. Lebreton et al. (1992) European Dipper exact m-array + equivalent capture histories
    dip_rel = [22, 60, 78, 80, 88, 98]
    dip_rec = [11 2 0 0 0 0;
               0 24 1 0 0 0;
               0 0 34 2 0 0;
               0 0 0 45 1 2;
               0 0 0 0 51 0;
               0 0 0 0 0 52]
    dip_H = histories_from_marray(dip_rel, dip_rec)

    # 8. 2D Spatial Capture-Recapture (5x5 traps, buffer 2.0, spacing 0.5, K = 5)
    xs = collect(0.0:1.0:4.0)
    traps = reduce(vcat, [[x y] for y in xs for x in xs])
    m = make_scr_mask(traps; buffer=2.0, spacing=0.5)
    sim_scr = simulate_scr(Xoshiro(202607), traps, m.mask, m.pixel_area, 5, 1.8, 0.35,
                           0.85)

    # 9. Multiscale 3-level eDNA occupancy (120 sites x 4 samples x 3 pcrs)
    sim_edna = simulate_multiscale_occupancy(Xoshiro(202608), 120, 4, 3, 0.55, 0.65, 0.75)

    # 10. Open-population capture histories for Pradel (1996) & POPAN (6 occasions)
    rng_op = Xoshiro(202609)
    T_op = 6
    rows_op = [zeros(Int, T_op) for _ in 1:180]
    alive = collect(1:180)
    for t in 1:T_op
        for id in alive
            rand(rng_op) < 0.60 && (rows_op[id][t] = 1)
        end
        t == T_op && break
        nxt = [id for id in alive if rand(rng_op) < 0.70]
        for _ in 1:round(Int, 0.35 * length(alive))
            push!(rows_op, zeros(Int, T_op))
            push!(nxt, length(rows_op))
        end
        alive = nxt
    end
    H_open = reduce(vcat, [r' for r in rows_op if any(==(1), r)])

    # 11. Closed CMR (M0 and Mb, 5 occasions)
    rng_cl = Xoshiro(202610)
    H_m0_all = [rand(rng_cl) < 0.35 ? 1 : 0 for _ in 1:160, _ in 1:5]
    H_m0 = H_m0_all[[i for i in 1:160 if any(==(1), view(H_m0_all, i, :))], :]
    H_mb_all = zeros(Int, 180, 5)
    for i in 1:180
        caught = false
        for j in 1:5
            if rand(rng_cl) < (caught ? 0.65 : 0.25)
                H_mb_all[i, j] = 1
                caught = true
            end
        end
    end
    H_mb = H_mb_all[[i for i in 1:180 if any(==(1), view(H_mb_all, i, :))], :]

    # 12. Removal counts (4 passes)
    rem_counts = [82, 48, 29, 17]

    # 13. Integrated Population Model (10 years, Poisson counts + adult/juv CMR + broods)
    sim_ipm = simulate_ipm(Xoshiro(202611), 10; N0=140.0, phi_j=0.35, phi_a=0.68, f=2.2,
                           p_cmr=0.65, fecundity_scale=0.5, count_model=:poisson,
                           n_adults_marked=35, n_juveniles_marked=35, n_broods=20)

    # 14. BACI power & SPRT scenarios
    sprt_obs_bern = [0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0]
    sprt_obs_pois = [3, 5, 4, 6, 4, 5, 7, 3, 5, 6]

    payload = Dict("provenance" => Dict("generator" => "validation/make_inputs.jl",
                                        "seeds" => "Xoshiro(202601..202611)",
                                        "note" => "Clean synthetic deterministic inputs plus published Lebreton (1992) Dipper m-array and MacKenzie (2002/2006) salamander sufficient totals; zero GPL R package datasets copied."),
                   "salamander" => Dict("detections" => to_nested(Y_sal)),
                   "occupancy_cov" =>
                       Dict("detections" => to_nested(sim_occ_cov.detections),
                            "habitat" => hab,
                            "effort" => to_nested(eff)),
                   "false_positive" => Dict("detections" => to_nested(sim_fp.detections)),
                   "dynamic_occupancy" =>
                       Dict("detections" => to_nested3(sim_dyn.detections)),
                   "nmixture_poisson" =>
                       Dict("counts" => to_nested(sim_nm_p.counts), "K" => 60),
                   "nmixture_negbin" =>
                       Dict("counts" => to_nested(sim_nm_nb.counts), "K" => 60),
                   "distance_line" => Dict("distances" => dists_rounded,
                                           "transect_ids" => sim_ds.data.transect_ids,
                                           "effort" => eff_ds,
                                           "truncation" => 20.0,
                                           "area" => 10_000.0),
                   "dipper_cjs" => Dict("released" => dip_rel,
                                        "recaptures" => to_nested(dip_rec),
                                        "histories" => to_nested(dip_H),
                                        "flood" => [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
                   "scr_grid" => Dict("traps" => to_nested(traps),
                                      "mask" => to_nested(m.mask),
                                      "pixel_area" => m.pixel_area,
                                      "n_occasions" => 5,
                                      "captures" => to_nested3(sim_scr.captures),
                                      "capture_counts" => to_nested(sim_scr.data.capture_counts)),
                   "multiscale_edna" =>
                       Dict("detections" => to_nested3(sim_edna.detections)),
                   "open_cmr" => Dict("histories" => to_nested(H_open)),
                   "closed_cmr_m0" => Dict("histories" => to_nested(H_m0)),
                   "closed_cmr_mb" => Dict("histories" => to_nested(H_mb)),
                   "removal" => Dict("counts" => rem_counts),
                   "ipm" => Dict("counts" => Float64.(sim_ipm.data.counts),
                                 "adult_released" => sim_ipm.data.adult_cmr.released,
                                 "adult_recaptures" =>
                                     to_nested(sim_ipm.data.adult_cmr.recaptures),
                                 "juvenile_released" => sim_ipm.data.juvenile_cmr.released,
                                 "juvenile_recaptures" =>
                                     to_nested(sim_ipm.data.juvenile_cmr.recaptures),
                                 "broods" => sim_ipm.data.broods,
                                 "offspring" => sim_ipm.data.offspring,
                                 "fecundity_scale" => 0.5),
                   "baci_sprt" =>
                       Dict("baci" => Dict("effect_size" => 1.5, "sigma_obs" => 1.2,
                                           "sigma_site" => 1.8,
                                           "n_control" => 10, "n_impact" => 10, "n_before" => 4,
                                           "n_after" => 4, "alpha" => 0.05),
                            "sprt_bern" =>
                                Dict("observations" => sprt_obs_bern, "h0" => 0.10,
                                     "h1" => 0.45,
                                     "alpha" => 0.05, "beta" => 0.10),
                            "sprt_pois" =>
                                Dict("observations" => sprt_obs_pois, "h0" => 2.5,
                                     "h1" => 5.0,
                                     "alpha" => 0.05, "beta" => 0.10)))
    mkpath(dirname(OUT))
    open(OUT, "w") do io
        return JSON.print(io, payload, 2)
    end
    println("wrote ", OUT)
    return nothing
end

build_inputs()
