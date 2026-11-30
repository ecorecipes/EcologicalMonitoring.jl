# European Dipper survival and Integrated Population Models
Simon Frost

- [About this case study](#about-this-case-study)
- [1. European Dipper CJS replication (Lebreton et
  al. 1992)](#1-european-dipper-cjs-replication-lebreton-et-al-1992)
- [2. Integrated Population Models (Besbeas et al. 2002; Schaub & Kéry
  2021)](#2-integrated-population-models-besbeas-et-al-2002-schaub--kéry-2021)
- [3. Provenance ledger and decision analysis from IPM posterior
  draws](#3-provenance-ledger-and-decision-analysis-from-ipm-posterior-draws)
- [References](#references)

## About this case study

Part 1 replicates the landmark Cormack–Jolly–Seber (CJS) survival
analysis of the European Dipper (*Cinclus cinclus*, 1981–1987, eastern
France; originally collected by G. Marzolin) from Lebreton et al. (1992,
*Ecological Monographs* 62:67–118), using the exact published m-array of
$294$ ringed adult birds ($426$ total releases across six release
occasions). Part 2 illustrates an Integrated Population Model (IPM)
after Besbeas et al. (2002) and Schaub & Kéry (2021) on a clearly
labelled synthetic three-stream demographic dataset, quantifying
variance reduction from data fusion, inspecting provenance via
`ResilienceCore.derivation_ledger`, and feeding `parameter_draws`
directly into `DecisionAnalysis.jl`.

``` julia
using EcologicalMonitoring
using DecisionAnalysis
using EcologicalInterfaces: apply_action, no_intervention, outcome, parameter_draws,
                            simulate, with_parameters
using Plots
using Random
using ResilienceCore
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. European Dipper CJS replication (Lebreton et al. 1992)

A severe spring flood in 1983 affected breeding European Dippers across
the 1982–1983 and 1983–1984 survival intervals (intervals 2 and 3 of the
1981–1987 study). We construct the exact published m-array directly via
`CaptureHistoryData`:

``` julia
released = [22, 60, 78, 80, 88, 98]
recaptures = [11  2  0  0  0  0;
               0 24  1  0  0  0;
               0  0 34  2  0  0;
               0  0  0 45  1  2;
               0  0  0  0 51  0;
               0  0  0  0  0 52]
dipper = CaptureHistoryData(released, recaptures)
dipper.m_array
```

    MArray: 7 occasions (426 total releases)
      rel   R  t2  t3  t4  t5  t6  t7  never
      ---  --  --  --  --  --  --  --  -----
      t1   22  11   2   0   0   0   0      9
      t2   60   .  24   1   0   0   0     35
      t3   78   .   .  34   2   0   0     42
      t4   80   .   .   .  45   1   2     32
      t5   88   .   .   .   .  51   0     37
      t6   98   .   .   .   .   .  52     46

We fit the four canonical candidate models from Lebreton et al. (1992):
constant survival and recapture $\phi(\cdot)\,p(\cdot)$, the biological
flood hypothesis $\phi(\text{flood})\,p(\cdot)$, time-varying survival
$\phi(t)\,p(\cdot)$, and the full Cormack–Jolly–Seber model
$\phi(t)\,p(t)$. In $\phi(t)\,p(t)$, the terminal product $\phi_6 p_7$
is structurally confounded; `fit_cjs` detects `rank_deficiency = 1` from
the exact `ForwardDiff` observed Fisher information and reports the
correct estimable parameter count $k = 11$.

``` julia
flood = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]

m_dot = fit_cjs(dipper; phi=:constant, p=:constant)
m_flood = fit_cjs(dipper; phi=flood, p=:constant)
m_phit = fit_cjs(dipper; phi=:time, p=:constant)
m_full = fit_cjs(dipper; phi=:time, p=:time)

cmp = compare_models((; phi_flood_p_dot=m_flood, phi_dot_p_dot=m_dot,
                      phi_t_p_dot=m_phit, phi_t_p_t=m_full))
cmp
```

    ModelComparisonTable (ranked by aicc):
      model             k  logLik    AIC   AICc  delta  weight
      ---------------  --  ------  -----  -----  -----  ------
      phi_flood_p_dot   3  -28.05  62.09  62.15    0.0   0.896
      phi_dot_p_dot     2  -31.41  66.83  66.86   4.71   0.085
      phi_t_p_dot       7  -27.86  69.72  69.99   7.84   0.018
      phi_t_p_t        11  -26.47  74.94  75.58  13.43   0.001

Comparing the top-ranked flood model $\phi(\text{flood})\,p(\cdot)$ and
the null model $\phi(\cdot)\,p(\cdot)$ against the published Lebreton et
al. (1992) / Program MARK estimates:

``` julia
md_table(["model / parameter", "EcologicalMonitoring.jl", "SE", "Lebreton et al. (1992) target"],
         [["phi(.)p(.): phi", m_dot.phi[1], m_dot.phi_se[1], 0.560],
          ["phi(.)p(.): p", m_dot.p[1], m_dot.p_se[1], 0.903],
          ["phi(flood)p(.): phi_normal", m_flood.phi[1], m_flood.phi_se[1], 0.607],
          ["phi(flood)p(.): phi_flood", m_flood.phi[2], m_flood.phi_se[2], 0.469],
          ["phi(flood)p(.): p", m_flood.p[1], m_flood.p_se[1], 0.900],
          ["phi(flood)p(.): GOF c-hat", m_flood.gof.c_hat, "-", "~1.0"]]; digits=3)
```

| model / parameter | EcologicalMonitoring.jl | SE | Lebreton et al. (1992) target |
|:---|---:|---:|---:|
| phi(.)p(.): phi | 0.56 | 0.025 | 0.56 |
| phi(.)p(.): p | 0.903 | 0.029 | 0.903 |
| phi(flood)p(.): phi_normal | 0.607 | 0.031 | 0.607 |
| phi(flood)p(.): phi_flood | 0.469 | 0.043 | 0.469 |
| phi(flood)p(.): p | 0.9 | 0.029 | 0.9 |
| phi(flood)p(.): GOF c-hat | 0.775 | \- | ~1.0 |

``` julia
intervals_lbl = ["81-82", "82-83*", "83-84*", "84-85", "85-86", "86-87"]
x = 1:6
plt_dip = plot(x, m_phit.phi; yerror=1.96 .* m_phit.phi_se, seriestype=:scatter,
               markersize=5, label="phi(t)p(.) +/- 95% CI",
               xticks=(x, intervals_lbl), ylims=(0.25, 0.90),
               xlabel="annual interval (* = flood years)", ylabel="apparent annual survival (phi)",
               title="European Dipper survival (Lebreton et al. 1992)")
plot!(plt_dip, x, m_flood.phi; linewidth=2.5, linestyle=:solid, marker=:diamond,
      markersize=4, label="phi(flood)p(.) (AICc weight $(round(cmp.weight[1]; digits=2)))")
hline!(plt_dip, [m_dot.phi[1]]; linestyle=:dash, color=:gray, label="phi(.)p(.) constant")
png_figure(plt_dip)
```

![](02_ecology_dipper_and_ipm_files/figure-commonmark/cell-6-output-1.png)

Annual survival fell by nearly $14$ percentage points during the
1982–1983 flood years ($\hat{\phi}_{\text{flood}} = 0.469$
vs. $\hat{\phi}_{\text{normal}} = 0.607$), and the two-level flood model
receives nearly $90\%$ of the AICc weight across the candidate set.

## 2. Integrated Population Models (Besbeas et al. 2002; Schaub & Kéry 2021)

**All numbers in Section 2 are illustrative** (simulated from a known
two-stage passerine life cycle with seeded `Xoshiro`) to demonstrate
exact likelihood fusion and precision gains.

An Integrated Population Model (IPM) fuses three complementary
monitoring streams over $T = 10$ years into a single joint
log-likelihood
$\ell_{\text{IPM}}(\theta) = \ell_{\text{counts}} + \ell_{\text{CMR}} + \ell_{\text{prod}}$:

1.  Annual breeding-pair counts around stage-structured dynamics
    $N_{t+1} = (\phi_a + \tfrac{1}{2} f \phi_j) N_t$,
2.  Adult and juvenile capture–recapture m-arrays informing
    $(\phi_j, \phi_a, p_{\text{cmr}})$,
3.  Nest-monitoring brood counts informing fecundity $f$.

``` julia
sim_ipm = simulate_ipm(Xoshiro(404), 10; N0=140.0, phi_j=0.35, phi_a=0.68, f=2.2,
                       p_cmr=0.65, fecundity_scale=0.5, count_model=:poisson,
                       n_adults_marked=35, n_juveniles_marked=35, n_broods=20)
ipm = fit_ipm(sim_ipm.data)
ipm
```

    IntegratedPopulationModel (10 years, count_model=:poisson; converged=true)
      joint logLik = -166.98 (counts=-35.98, cmr=-100.75, prod=-30.25), AICc = 344.0
      vital rate  estimate      SE
      ----------  --------  ------
      phi_j         0.3316  0.0189
      phi_a         0.6978  0.0154
      f             2.1493  0.0943
      lambda        1.0541  0.0084
      N_init        145.83    6.63
      p_cmr         0.6511  0.0222

By additivity of Fisher information
($\mathcal{I}_{\text{IPM}} = \mathcal{I}_{\text{counts}} + \mathcal{I}_{\text{CMR}} + \mathcal{I}_{\text{prod}}$),
joint estimation strictly sharpens precision compared to fitting CMR and
brood counts separately:

``` julia
vr_rows = compare_ipm_separate(ipm)
md_table(["vital rate", "IPM est", "IPM SE", "separate est", "separate SE", "variance reduction (%)"],
         [[r.parameter, r.ipm_est, r.ipm_se, r.separate_est, r.separate_se,
           r.variance_reduction_pct] for r in vr_rows]; digits=4)
```

| vital rate | IPM est | IPM SE | separate est | separate SE | variance reduction (%) |
|:-----------|--------:|-------:|-------------:|------------:|-----------------------:|
| `phi_j`    |  0.3316 | 0.0189 |       0.3291 |      0.0307 |                62.1069 |
| `phi_a`    |  0.6978 | 0.0154 |       0.6972 |      0.0167 |                14.8049 |
| `f`        |  2.1493 | 0.0943 |        2.145 |      0.1036 |                17.0745 |
| `lambda`   |  1.0541 | 0.0084 |       1.0502 |      0.0404 |                95.7049 |
| `p_cmr`    |  0.6511 | 0.0222 |       0.6516 |      0.0229 |                 5.3889 |

Even more strikingly, if juveniles are never ringed
(`juvenile_cmr = nothing`), standalone CMR + productivity cannot
estimate juvenile survival $\phi_j$ or $\lambda$ at all—yet the IPM
recovers the hidden rate $\phi_j$ through the population count
trajectory:

``` julia
data_nojuv = IntegratedPopulationData(; counts=sim_ipm.data.counts,
                                      adult_cmr=sim_ipm.data.adult_cmr,
                                      juvenile_cmr=nothing,
                                      broods=sim_ipm.data.broods,
                                      offspring=sim_ipm.data.offspring,
                                      fecundity_scale=0.5, count_model=:poisson)
ipm_nojuv = fit_ipm(data_nojuv)
md_table(["quantity", "true (illustrative)", "full IPM (with juv CMR)", "reduced IPM (no juv CMR)"],
         [["phi_j (SE)", "0.350",
           "$(round(ipm.phi_j; digits=3)) ($(round(ipm.phi_j_se; digits=3)))",
           "$(round(ipm_nojuv.phi_j; digits=3)) ($(round(ipm_nojuv.phi_j_se; digits=3)))"],
          ["phi_a (SE)", "0.680",
           "$(round(ipm.phi_a; digits=3)) ($(round(ipm.phi_a_se; digits=3)))",
           "$(round(ipm_nojuv.phi_a; digits=3)) ($(round(ipm_nojuv.phi_a_se; digits=3)))"],
          ["lambda (SE)", string(round(sim_ipm.lambda; digits=3)),
           "$(round(ipm.lambda; digits=3)) ($(round(ipm.lambda_se; digits=3)))",
           "$(round(ipm_nojuv.lambda; digits=3)) ($(round(ipm_nojuv.lambda_se; digits=3)))"]])
```

| quantity | true (illustrative) | full IPM (with juv CMR) | reduced IPM (no juv CMR) |
|:---|---:|---:|---:|
| phi_j (SE) | 0.350 | 0.332 (0.019) | 0.337 (0.024) |
| phi_a (SE) | 0.680 | 0.698 (0.015) | 0.693 (0.017) |
| lambda (SE) | 1.065 | 1.054 (0.008) | 1.054 (0.009) |

``` julia
yrs = 1:10
plt_ipm = scatter(yrs, Float64.(sim_ipm.data.counts); label="observed counts",
                  markersize=5, xlabel="year", ylabel="breeding population size",
                  title="IPM latent trajectory vs. observed counts (illustrative)")
plot!(plt_ipm, yrs, sim_ipm.true_N; linestyle=:dash, label="true latent N_t")
plot!(plt_ipm, yrs, ipm.N_hat; linewidth=2.5, label="IPM fitted N_hat (lambda = $(round(ipm.lambda; digits=3)))")
png_figure(plt_ipm)
```

![](02_ecology_dipper_and_ipm_files/figure-commonmark/cell-10-output-1.png)

## 3. Provenance ledger and decision analysis from IPM posterior draws

`EcologicalMonitoringResilienceCoreExt` records the multi-stream IPM
fusion as an auditable `ResilienceCore.ModelLedger`, while
`parameter_draws(ipm)` passes demographic uncertainty directly into
`DecisionAnalysis.jl` via `MonitoringDesignProblem`:

``` julia
ledger = derivation_ledger(ipm; model_name=:passerine_ipm)
md_table(["step", "kind", "target", "verification"],
         [[k, e.kind, e.target, e.verification]
          for (k, e) in enumerate(derivation_events(ledger))])
```

| step |           kind |             target |      verification |
|:-----|---------------:|-------------------:|------------------:|
| 1    | `parameterize` |       `ipm_counts` | `checked_runtime` |
| 2    | `parameterize` |          `ipm_cmr` | `checked_runtime` |
| 3    | `parameterize` | `ipm_productivity` | `checked_runtime` |
| 4    |      `compose` |    `passerine_ipm` | `checked_runtime` |

``` julia
# Illustrative conservation decision: no intervention vs. predator control (+0.08 juvenile
# survival) vs. nest-box provisioning (+0.35 fledglings/brood), valued in final individuals.
draws = parameter_draws(ipm; n_draws=300, seed=77)
belief = SampleBelief(draws)

function manage_effect(θ, action)
    if action === :predator_control
        return merge(θ, (; phi_j=min(0.95, θ.phi_j + 0.08)))
    elseif action === :nest_boxes
        return merge(θ, (; f=θ.f + 0.35))
    end
    return θ
end

prob_sim = MonitoringDesignProblem((; phi_j=ipm.phi_j, phi_a=ipm.phi_a, f=ipm.f,
                                    N_init=ipm.N_init), 5; action_effect=manage_effect)
action_map = (; no_intervention=no_intervention,
              predator_control=:predator_control,
              nest_boxes=:nest_boxes)
ot = outcomes(prob_sim, action_map, belief; replicates=8, seed=88)
dec_prob = DecisionProblem(ot, FunctionUtility(o -> o.final_abundance; name=:individuals);
                           baseline=:no_intervention)
res_meu = decide(dec_prob, MaxExpectedUtility())
gains = expected_gain_over_baseline(dec_prob)
evpi_est = evpi(dec_prob, SampleAverage())

md_table(["metric", "value"],
         [["expected gain: no_intervention", gains[1]],
          ["expected gain: predator_control", gains[2]],
          ["expected gain: nest_boxes", gains[3]],
          ["recommended action (MEU)", first_choice(res_meu)],
          ["EVPI across IPM vital rates (individuals)", evpi_est.value],
          ["EVPI Monte Carlo SE", evpi_est.standard_error]]; digits=2)
```

| metric                                    |              value |
|:------------------------------------------|-------------------:|
| expected gain: no_intervention            |                  0 |
| expected gain: predator_control           |              90.95 |
| expected gain: nest_boxes                 |               59.4 |
| recommended action (MEU)                  | `predator_control` |
| EVPI across IPM vital rates (individuals) |               0.05 |
| EVPI Monte Carlo SE                       |               0.04 |

Propagating full observed-information parameter uncertainty from the
fitted IPM directly into `DecisionAnalysis.outcomes` enables exact
common-random-numbers comparison of candidate management interventions
alongside the value of resolving demographic uncertainty.

## References

- Besbeas P, Freeman SN, Morgan BJT, Catchpole EA (2002). Integrating
  mark-recapture-recovery and census data to estimate animal abundance
  and demographic parameters. *Biometrics* 58:540–547.
- Lebreton J-D, Burnham KP, Clobert J, Anderson DR (1992). Modeling
  survival and testing biological hypotheses using marked animals: a
  unified approach with case studies. *Ecological Monographs* 62:67–118.
- Schaub M, Kéry M (2021). *Integrated Population Models: Theory and
  Ecological Applications with R and JAGS*. Academic Press.
