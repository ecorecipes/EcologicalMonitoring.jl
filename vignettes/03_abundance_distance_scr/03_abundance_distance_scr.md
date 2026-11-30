# Abundance estimation: distance sampling, N-mixture, SCR, and monitoring power
Simon Frost

- [Overview](#overview)
- [1. Distance sampling (Anderson & Pospahala 1970; Buckland et
  al. 2001)](#1-distance-sampling-anderson--pospahala-1970-buckland-et-al-2001)
  - [Published benchmark: Monte Vista duck nests (534 nests, 0–8
    ft)](#published-benchmark-monte-vista-duck-nests-534-nests-08-ft)
  - [Continuous multi-transect line survey
    (illustrative)](#continuous-multi-transect-line-survey-illustrative)
- [2. N-mixture abundance models and truncation diagnostics (Royle
  2004)](#2-n-mixture-abundance-models-and-truncation-diagnostics-royle-2004)
- [3. 2D Spatial Capture–Recapture (Efford 2004; Royle et
  al. 2014)](#3-2d-spatial-capturerecapture-efford-2004-royle-et-al-2014)
- [4. Monitoring power (BACI & trends) and Wald SPRT
  surveillance](#4-monitoring-power-baci--trends-and-wald-sprt-surveillance)
- [References](#references)

## Overview

Estimating population density and abundance under imperfect detection is
central to wildlife management and conservation impact evaluation. This
vignette demonstrates:

1.  **Line-transect distance sampling** (Buckland et al. 2001):
    replicating the classic Anderson & Pospahala (1970) duck-nest
    histogram ($n = 534$ nests, $8$ one-foot bins) and comparing
    half-normal, hazard-rate, and uniform-cosine detection functions
    with Horvitz–Thompson density estimation on a continuous
    multi-transect survey;
2.  **N-mixture count models** (Royle 2004): quantifying naive-count
    bias, empirical Bayes site abundance estimation, and
    finite-truncation `tail_mass` fidelity certificates via
    `ResilienceCore.coarsening_bound`;
3.  **2D Spatial Capture–Recapture (SCR)** (Efford 2004; Royle et
    al. 2014): estimating spatial density $D$, encounter hazard $g_0$,
    and home-range scale $\sigma$ over a discrete habitat mask;
4.  **BACI power analysis, log-linear trend power, and Wald SPRT** for
    invasive-species surveillance and adaptive stopping.

``` julia
using EcologicalMonitoring
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Distance sampling (Anderson & Pospahala 1970; Buckland et al. 2001)

### Published benchmark: Monte Vista duck nests (534 nests, 0–8 ft)

Anderson & Pospahala (1970) recorded $n = 534$ duck nests in 1-foot
perpendicular distance bins out to $w = 8\text{ ft}$ across
$L = 128.75\text{ miles}$ of belt transects at Monte Vista National
Wildlife Refuge (featured in Buckland et al. 2001). We fit all three key
functions directly to the exact published binned counts using
Gauss–Legendre quadrature:

``` julia
cuts_duck = collect(0.0:1.0:8.0)
counts_duck = [74, 73, 79, 66, 78, 58, 52, 54]
duck_data = DistanceData(cuts_duck, counts_duck; survey_type=:line,
                         effort=128.75 * 5280.0, area=5280.0^2) # density per sq mile

d_hn = fit_distance(duck_data; key=:half_normal)
d_hr = fit_distance(duck_data; key=:hazard_rate)
d_uc = fit_distance(duck_data; key=:uniform_cosine)

compare_models((; half_normal=d_hn, hazard_rate=d_hr, uniform_cosine=d_uc))
```

    ModelComparisonTable (ranked by aicc):
      model           k    logLik      AIC     AICc  delta  weight
      --------------  -  --------  -------  -------  -----  ------
      half_normal     1   -1105.9  2213.81  2213.81    0.0    0.46
      uniform_cosine  1  -1106.22  2214.44  2214.45   0.64   0.335
      hazard_rate     2  -1105.71  2215.41  2215.43   1.62   0.205

``` julia
md_table(["key function", "f(0) (ft^-1)", "ESW (ft)", "P_a", "SE(P_a)", "AICc"],
         [["half-normal", d_hn.f0, d_hn.esw, d_hn.p_a, d_hn.p_a_se, d_hn.aicc],
          ["hazard-rate", d_hr.f0, d_hr.esw, d_hr.p_a, d_hr.p_a_se, d_hr.aicc],
          ["uniform-cosine", d_uc.f0, d_uc.esw, d_uc.p_a, d_uc.p_a_se, d_uc.aicc],
          ["Anderson & Pospahala (1970) ref", "~0.146", "~6.86", "~0.86", "-", "-"]]; digits=4)
```

| key function | f(0) (ft^-1) | ESW (ft) | P_a | SE(P_a) | AICc |
|:---|---:|---:|---:|---:|---:|
| half-normal | 0.1442 | 6.9369 | 0.8671 | 0.0393 | 2213.814 |
| hazard-rate | 0.1401 | 7.1367 | 0.8921 | 0.0449 | 2215.4349 |
| uniform-cosine | 0.1477 | 6.7711 | 0.8464 | 0.0444 | 2214.4494 |
| Anderson & Pospahala (1970) ref | ~0.146 | ~6.86 | ~0.86 | \- | \- |

All three key functions recover the published detection probability
($\hat{P}_a \approx 0.85\text{–}0.88$,
$\hat{f}(0) \approx 0.143\text{–}0.148\,\text{ft}^{-1}$), confirming
that roughly $12\text{–}15\%$ of nests within the 8-foot strip were
missed.

### Continuous multi-transect line survey (illustrative)

**All remaining simulations in this vignette use clearly labelled
illustrative parameters** with seeded `Xoshiro` RNGs. We simulate $20$
transects of length $100\text{ m}$ ($w = 20\text{ m}$) at true density
$D = 0.008\text{ m}^{-2}$ ($80\text{ ha}^{-1}$) under a half-normal
detection curve ($\sigma = 8.5\text{ m}$):

``` julia
sim_ds = simulate_distance(Xoshiro(301), 0.008, fill(100.0, 20), 20.0;
                           survey_type=:line, key=:half_normal, sigma=8.5, area=10_000.0)
fit_ds_hn = fit_distance(sim_ds.data; key=:half_normal)
fit_ds_hr = fit_distance(sim_ds.data; key=:hazard_rate)
fit_ds_uc = fit_distance(sim_ds.data; key=:uniform_cosine)

md_table(["quantity", "true (illustrative)", "half-normal MLE", "SE", "95% CI"],
         [["density (per ha)", 80.0, fit_ds_hn.abundance, fit_ds_hn.abundance_se,
           "($(round(fit_ds_hn.density_ci[1]*1e4; digits=1)), $(round(fit_ds_hn.density_ci[2]*1e4; digits=1)))"],
          ["ESW (m)", sim_ds.true_esw_or_edr, fit_ds_hn.esw, fit_ds_hn.esw_se, "-"],
          ["P_a", sim_ds.true_pa, fit_ds_hn.p_a, fit_ds_hn.p_a_se, "-"],
          ["sigma (m)", 8.5, fit_ds_hn.key_params.sigma, "-", "-"]]; digits=3)
```

| quantity         | true (illustrative) | half-normal MLE |    SE |        95% CI |
|:-----------------|--------------------:|----------------:|------:|--------------:|
| density (per ha) |                80.0 |          85.118 | 7.056 | (72.4, 100.1) |
| ESW (m)          |              10.455 |          10.074 |  0.43 |            \- |
| P_a              |               0.523 |           0.504 | 0.021 |            \- |
| sigma (m)        |                 8.5 |           8.154 |    \- |            \- |

``` julia
xg = range(0.0, 20.0; length=200)
plt_ds = histogram(sim_ds.data.distances; bins=0:2:20, normalize=:pdf, alpha=0.35,
                   label="observed distances (n = $(sim_ds.n_detected))",
                   xlabel="perpendicular distance x (m)", ylabel="density f(x)",
                   title="Fitted distance-sampling detection densities (illustrative)")
plot!(plt_ds, xg, [detection_probability(fit_ds_hn, x) / fit_ds_hn.esw for x in xg];
      linewidth=2.5, label="half-normal")
plot!(plt_ds, xg, [detection_probability(fit_ds_hr, x) / fit_ds_hr.esw for x in xg];
      linestyle=:dash, label="hazard-rate")
plot!(plt_ds, xg, [detection_probability(fit_ds_uc, x) / fit_ds_uc.esw for x in xg];
      linestyle=:dot, label="uniform-cosine")
png_figure(plt_ds)
```

![](03_abundance_distance_scr_files/figure-commonmark/cell-6-output-1.png)

## 2. N-mixture abundance models and truncation diagnostics (Royle 2004)

We simulate $S = 100$ sites visited $J = 4$ times with true Poisson
abundance $\lambda = 6.0$ and per-visit individual detection probability
$p = 0.50$ (illustrative). Taking the naïve maximum count per site
severely underestimates true total abundance, whereas `fit_nmixture`
recovers both $\lambda$, $p$, and total abundance via empirical Bayes
posteriors:

``` julia
sim_nm = simulate_nmixture(Xoshiro(302), 100, 4, 6.0, 0.50; mixture=:poisson)
fit_nm = fit_nmixture(sim_nm.data; mixture=:poisson, K=50)
naive_max_total = sum(maximum(skipmissing(view(sim_nm.counts, i, :))) for i in 1:100)

# Compare tight truncation K=max_count against well-converged K=50 using ResilienceCore.CoarseningBound
max_obs = maximum(skipmissing(sim_nm.counts))
fit_nm_tight = fit_nmixture(sim_nm.data; mixture=:poisson, K=max_obs)
cb_safe = coarsening_bound(fit_nm)
cb_tight = coarsening_bound(fit_nm_tight)

md_table(["quantity", "true (illustrative)", "N-mixture (K=50)", "naive max count"],
         [["mean abundance lambda", 6.0, fit_nm.mean_lambda, naive_max_total / 100],
          ["detection p", 0.50, fit_nm.mean_p, "-"],
          ["total abundance across 100 sites", sum(sim_nm.N), fit_nm.total_abundance,
           naive_max_total],
          ["truncation TV bound (K=50 vs tight K=$max_obs)", 0.0,
           cb_safe.error_bound, cb_tight.error_bound]]; digits=4)
```

    ┌ Warning: N-mixture truncation tail mass exceeds 1e-4; consider increasing K
    │   K = 10
    │   tail_mass = 0.021917524206771653
    └ @ EcologicalMonitoring ~/Projects/decisiontheory/EcologicalMonitoring.jl/src/abundance.jl:309

| quantity | true (illustrative) | N-mixture (K=50) | naive max count |
|:---|---:|---:|---:|
| mean abundance lambda | 6.0 | 5.7706 | 4.37 |
| detection p | 0.5 | 0.5528 | \- |
| total abundance across 100 sites | 618 | 577.056 | 437 |
| truncation TV bound (K=50 vs tight K=10) | 0.0 | 0.0 | 0.0219 |

## 3. 2D Spatial Capture–Recapture (Efford 2004; Royle et al. 2014)

Standard closed capture–recapture cannot separate population density
from the unknown effective trapping area around a trap grid. Spatial
Capture–Recapture solves this by modelling encounter probability as a
function of distance from latent individual activity centres $s_i$:
$p_{ij}(s_i) = 1 - \exp(-g_0 \exp(-d(s_i, x_j)^2 / (2 \sigma^2)))$.

``` julia
xs = collect(0.0:1.0:4.0)
traps = reduce(vcat, [[x y] for y in xs for x in xs])
mask_info = make_scr_mask(traps; buffer=2.5, spacing=0.5)
sim_scr = simulate_scr(Xoshiro(303), traps, mask_info.mask, mask_info.pixel_area,
                       5, 1.8, 0.35, 0.85)
fit_scr_mod = fit_scr(sim_scr.data)

md_table(["SCR parameter", "true (illustrative)", "MLE", "SE"],
         [["density D (per unit area)", 1.80, fit_scr_mod.density, fit_scr_mod.density_se],
          ["baseline hazard g0", 0.35, fit_scr_mod.g0, fit_scr_mod.g0_se],
          ["spatial scale sigma", 0.85, fit_scr_mod.sigma, fit_scr_mod.sigma_se],
          ["effective sampling area (ESA)", "-", fit_scr_mod.esa, fit_scr_mod.esa_se],
          ["detected / true N on mask", "$(sim_scr.n_detected) / $(sim_scr.N_true)",
           fit_scr_mod.N_mask, "-"]]; digits=3)
```

| SCR parameter                 | true (illustrative) |     MLE |    SE |
|:------------------------------|--------------------:|--------:|------:|
| density D (per unit area)     |                 1.8 |   1.611 | 0.194 |
| baseline hazard g0            |                0.35 |   0.316 |  0.03 |
| spatial scale sigma           |                0.85 |   0.863 | 0.039 |
| effective sampling area (ESA) |                  \- |  47.173 | 1.738 |
| detected / true N on mask     |            76 / 136 | 130.499 |    \- |

``` julia
plt_scr = scatter(mask_info.mask[:, 1], mask_info.mask[:, 2]; markersize=2, alpha=0.25,
                  color=:gray, label="state-space mask", aspect_ratio=:equal,
                  xlabel="x coordinate", ylabel="y coordinate",
                  title="2D SCR trap grid and simulated activity centres (illustrative)")
det_idx = sim_scr.detected_indices
undet_idx = setdiff(1:sim_scr.N_true, det_idx)
scatter!(plt_scr, sim_scr.activity_centers[undet_idx, 1],
         sim_scr.activity_centers[undet_idx, 2]; markersize=4, color=:orange,
         label="undetected centres")
scatter!(plt_scr, sim_scr.activity_centers[det_idx, 1],
         sim_scr.activity_centers[det_idx, 2]; markersize=4.5, color=:steelblue,
         label="detected centres (n=$(sim_scr.n_detected))")
scatter!(plt_scr, traps[:, 1], traps[:, 2]; marker=:xcross, markersize=6, color=:black,
         label="25 traps")
png_figure(plt_scr)
```

![](03_abundance_distance_scr_files/figure-commonmark/cell-9-output-1.png)

## 4. Monitoring power (BACI & trends) and Wald SPRT surveillance

Designing long-term monitoring programmes requires knowing how many
years or paired sites are needed to detect an ecological decline or
management impact, and when an ongoing invasive-species survey can stop
early.

``` julia
years = 4:15
plt_pwr = plot(; xlabel="monitoring duration (years)", ylabel="statistical power (alpha = 0.05)",
               ylims=(0, 1.02), title="Log-linear trend power across site counts (illustrative)")
for ns in (2, 5, 10)
    pwrs = [trend_power(; annual_change=-0.05, n_years=T, n_sites=ns, sigma_obs=0.25).power
            for T in years]
    plot!(plt_pwr, collect(years), pwrs; marker=:circle, markersize=3,
          label="$ns sites (-5%/yr)")
end
hline!(plt_pwr, [0.80]; linestyle=:dash, color=:black, label="80% target power")
png_figure(plt_pwr)
```

![](03_abundance_distance_scr_files/figure-commonmark/cell-10-output-1.png)

``` julia
b_paired = baci_power(; effect_size=1.2, sigma_obs=1.0, sigma_site=1.8, n_control=8,
                      n_impact=8, n_before=3, n_after=3, paired=true)
b_unpaired = baci_power(; effect_size=1.2, sigma_obs=1.0, sigma_site=1.8, n_control=8,
                        n_impact=8, n_before=3, n_after=3, paired=false)

# Wald SPRT: testing invasive occupancy H0: p = 0.05 (eradicated/absent) vs H1: p = 0.30
rng_sprt = Xoshiro(305)
stream_invaded = [rand(rng_sprt) < 0.30 ? 1 : 0 for _ in 1:35]
stream_clear = [rand(rng_sprt) < 0.04 ? 1 : 0 for _ in 1:35]
res_inv = sprt_test(stream_invaded; h0=0.05, h1=0.30, alpha=0.05, beta=0.10)
res_clr = sprt_test(stream_clear; h0=0.05, h1=0.30, alpha=0.05, beta=0.10)

md_table(["design / test", "metric", "value"],
         [["paired BACI (8 control, 8 impact)", "analytical power", b_paired.power],
          ["unpaired BACI (same sites)", "analytical power", b_unpaired.power],
          ["SPRT invaded stream (p=0.30)", "decision / stopping n",
           "$(res_inv.decision) at n = $(res_inv.stopping_n)"],
          ["SPRT clear stream (p=0.04)", "decision / stopping n",
           "$(res_clr.decision) at n = $(res_clr.stopping_n)"],
          ["SPRT expected sample size (ASN)", "under H0 / H1",
           "$(round(res_inv.asn_h0; digits=1)) / $(round(res_inv.asn_h1; digits=1))"]];
         digits=3)
```

| design / test | metric | value |
|:---|---:|---:|
| paired BACI (8 control, 8 impact) | analytical power | 0.78 |
| unpaired BACI (same sites) | analytical power | 0.133 |
| SPRT invaded stream (p=0.30) | decision / stopping n | reject_h0 at n = 9 |
| SPRT clear stream (p=0.04) | decision / stopping n | accept_h0 at n = 15 |
| SPRT expected sample size (ASN) | under H0 / H1 | 9.9 / 7.3 |

``` julia
plt_sprt = plot(1:35, res_inv.llr; marker=:circle, markersize=2.5,
                label="invaded site (p=0.30): $(res_inv.decision) @ $(res_inv.stopping_n)",
                xlabel="sequential survey number", ylabel="cumulative log-likelihood ratio",
                title="Wald SPRT sequential stopping trajectories (illustrative)")
plot!(plt_sprt, 1:35, res_clr.llr; marker=:square, markersize=2.5,
      label="clear site (p=0.04): $(res_clr.decision) @ $(res_clr.stopping_n)")
hline!(plt_sprt, [res_inv.upper]; linestyle=:dash, color=:red, label="reject H0 boundary")
hline!(plt_sprt, [res_inv.lower]; linestyle=:dash, color=:green, label="accept H0 boundary")
png_figure(plt_sprt)
```

![](03_abundance_distance_scr_files/figure-commonmark/cell-12-output-1.png)

## References

- Anderson DR, Pospahala RS (1970). Correction of bias in belt transect
  studies of immotile objects. *Journal of Wildlife Management*
  34:141–146.
- Buckland ST, Anderson DR, Burnham KP, Laake JL, Borchers DL, Thomas L
  (2001). *Introduction to Distance Sampling: Estimating Abundance of
  Biological Populations*. Oxford University Press.
- Efford MG (2004). Density estimation in live-trapping studies. *Oikos*
  106:598–610.
- Gerrodette T (1987). A power analysis for detecting trends. *Ecology*
  68:1364–1372.
- Royle JA (2004). N-mixture models for estimating population size from
  spatially replicated counts. *Biometrics* 60:108–115.
- Royle JA, Chandler RB, Sollmann R, Gardner B (2014). *Spatial
  Capture–Recapture*. Academic Press.
- Wald A (1945). Sequential tests of statistical hypotheses. *Annals of
  Mathematical Statistics* 16:117–186.
