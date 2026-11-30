# Imperfect-detection occupancy, multiscale eDNA, and optimal survey design
Simon Frost

- [Overview](#overview)
- [1. Published benchmark: Blue Ridge two-lined salamander (MacKenzie et
  al. 2002,
  2006)](#1-published-benchmark-blue-ridge-two-lined-salamander-mackenzie-et-al-2002-2006)
- [2. Optimal survey effort allocation (MacKenzie & Royle
  2005)](#2-optimal-survey-effort-allocation-mackenzie--royle-2005)
- [3. False-positive occupancy bias correction (Royle & Link 2006;
  Miller et
  al. 2011)](#3-false-positive-occupancy-bias-correction-royle--link-2006-miller-et-al-2011)
- [4. Multiscale 3-level eDNA occupancy and Fisher-information
  allocation](#4-multiscale-3-level-edna-occupancy-and-fisher-information-allocation)
- [5. Exact Observation Channel algebra, `FiniteKernels`, and
  `DecisionAnalysis`](#5-exact-observation-channel-algebra-finitekernels-and-decisionanalysis)
- [References](#references)

## Overview

Ecological surveys rarely detect every individual or occupied site.
Treating raw detection proportions as true occupancy systematically
underestimates distribution when detection probability $p < 1$ and
overestimates it when false positives occur ($p_{10} > 0$). This
vignette demonstrates single-season occupancy (MacKenzie et al. 2002),
optimal site-versus-visit effort allocation (MacKenzie & Royle 2005),
false-positive occupancy correction (Royle & Link 2006; Miller et
al. 2011), 3-level environmental DNA (eDNA) occupancy and
Fisher-information design (Nichols et al. 2008; Dorazio & Erickson
2018), and the Catlab-free `ObservationChannel` algebra bridged to
`FiniteKernels.jl` and `DecisionAnalysis.jl`.

``` julia
using EcologicalMonitoring
using DecisionAnalysis
using FiniteKernels
using Plots
using Random
using Statistics
include(joinpath("..", "_common.jl"))
```

## 1. Published benchmark: Blue Ridge two-lined salamander (MacKenzie et al. 2002, 2006)

A canonical occupancy benchmark is the survey of Blue Ridge two-lined
salamanders (*Eurycea wilderae*) in Great Smoky Mountains National Park
(Hyde & Simons 2001; MacKenzie et al. 2006, Chapter 4, *Occupancy
Estimation and Modeling*): $S = 39$ transects were each surveyed $K = 5$
times between April and mid-June. Salamanders were detected at $18$ of
the $39$ transects (naïve occupancy $18 / 39 = 0.4615$), with $30$
detections in total across the $195$ site-visits.

For the constant-parameter MacKenzie et al. (2002) model
$\psi(\cdot)\,p(\cdot)$, the pair
`(sites_detected = 18, total_detections = 30)` is the exact minimal
sufficient statistic: every $39 \times 5$ binary matrix with those
sufficient totals yields the exact same log-likelihood,
maximum-likelihood estimates, and observed Fisher information.

``` julia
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

fit_sal = fit_occupancy(Y_sal)
fit_sal
```

    OccupancyModel (39 sites x 5 visits; converged=true)
      logLik = -80.879, k = 2, AIC = 165.76, AICc = 166.09
      naive occupancy = 0.4615, mean psi = 0.5946 (SE 0.1226), mean p = 0.2587 (SE 0.0577)
      parameter (logit)  estimate      SE
      -----------------  --------  ------
      psi_intercept        0.3831  0.5086
      p_intercept         -1.0526  0.3009

Comparing our exact `ForwardDiff` maximum-likelihood estimates against
the published benchmark values from MacKenzie et al. (2006) and the
analytical asymptotic standard error of MacKenzie & Royle (2005, Eq. 1):

``` julia
md_table(["quantity", "EcologicalMonitoring.jl", "published / analytical target"],
         [["naive occupancy (18/39)", fit_sal.naive_occupancy, 18 / 39],
          ["occupancy psi_hat", fit_sal.mean_psi, 0.5947],
          ["SE(psi_hat)", fit_sal.mean_psi_se, 0.1226],
          ["detection p_hat", fit_sal.mean_p, 0.2587],
          ["SE(p_hat)", fit_sal.mean_p_se, 0.0569]]; digits=4)
```

| quantity | EcologicalMonitoring.jl | published / analytical target |
|:---|---:|---:|
| naive occupancy (18/39) | 0.4615 | 0.4615 |
| occupancy psi_hat | 0.5946 | 0.5947 |
| SE(psi_hat) | 0.1226 | 0.1226 |
| detection p_hat | 0.2587 | 0.2587 |
| SE(p_hat) | 0.0577 | 0.0569 |

Imperfect detection ($p \approx 0.259$ per visit) causes the naïve
proportion ($0.462$) to underestimate site occupancy by roughly $0.133$.
Even after five visits without a detection, the empirical Bayes
conditional occupancy probability $\Pr(Z_i = 1 \mid y_i = 0)$ remains
substantial:

``` julia
cond = conditional_occupancy(fit_sal)
md_table(["site category", "count", "conditional Pr(Z = 1 given y)"],
         [["detected (>= 1 visit)", 18, cond[1]],
          ["not detected (0/5 visits)", 21, cond[19]]]; digits=4)
```

| site category             | count | conditional Pr(Z = 1 given y) |
|:--------------------------|------:|------------------------------:|
| detected (\>= 1 visit)    |    18 |                           1.0 |
| not detected (0/5 visits) |    21 |                        0.2472 |

## 2. Optimal survey effort allocation (MacKenzie & Royle 2005)

Given a fixed budget of total site-visits $E = S K$ (or travel-weighted
cost $C = S (c_0 + K c_1)$), should a monitoring programme visit more
sites fewer times or fewer sites more times? MacKenzie & Royle (2005)
minimise the asymptotic variance of $\hat{\psi}$ over integer $K \ge 2$.
Below we compute the optimal allocation at $\psi = 0.50$ across four
detection probabilities (matching Table 1 of MacKenzie & Royle 2005 for
total effort $E = 200$ visits with zero travel setup cost):

``` julia
p_grid = [0.20, 0.30, 0.50, 0.70]
opt_rows = map(p_grid) do p_val
    d = optimal_occupancy_design(0.50, p_val; budget=200.0, site_cost=0.0, visit_cost=1.0)
    return [p_val, d.K, d.S, d.p_star, d.expected_se]
end
md_table(["detection p", "optimal K*", "sites S*", "cumulative p*", "expected SE(psi)"],
         opt_rows; digits=3)
```

| detection p | optimal K\* | sites S\* | cumulative p\* | expected SE(psi) |
|:------------|------------:|----------:|---------------:|-----------------:|
| 0.2         |         8.0 |      25.0 |          0.832 |            0.129 |
| 0.3         |         6.0 |      33.0 |          0.882 |            0.103 |
| 0.5         |         3.0 |      66.0 |          0.875 |            0.075 |
| 0.7         |         2.0 |     100.0 |           0.91 |            0.058 |

``` julia
plt_mr = plot(; xlabel="repeat visits per site (K)",
              ylabel="asymptotic SE(psi_hat)",
              title="MacKenzie & Royle (2005) effort trade-off (psi = 0.5, budget = 200 visits)")
for p_val in p_grid
    d = optimal_occupancy_design(0.50, p_val; budget=200.0, site_cost=0.0, visit_cost=1.0,
                                 max_visits=14)
    ks = [r.K for r in d.profile]
    ses = [r.expected_se for r in d.profile]
    plot!(plt_mr, ks, ses; marker=:circle, markersize=3, label="p = $p_val (K* = $(d.K))")
end
png_figure(plt_mr)
```

![](01_occupancy_and_survey_design_files/figure-commonmark/cell-7-output-1.png)

When detectability is low ($p = 0.20$), too few visits leave $\psi$ and
$p$ weakly identifiable, driving up $\mathrm{SE}(\hat{\psi})$; when
detectability is high ($p = 0.70$), $K^* = 2$ or $3$ suffices and
spending extra visits per site wastes sites.

## 3. False-positive occupancy bias correction (Royle & Link 2006; Miller et al. 2011)

**The parameters in Sections 3–5 are illustrative** (simulated with
seeded `Xoshiro` RNGs) to demonstrate bias correction, hierarchical eDNA
inference, and decision-analytic value of information on known ground
truth.

When acoustic monitors, citizen-science reports, or unverified eDNA
assays generate even a modest false-positive rate $p_{10} = 0.06$ across
$K = 5$ visits, a standard occupancy model that assumes $p_{10} = 0$ is
severely biased upwards:

``` julia
sim_fp = simulate_false_positive_occupancy(Xoshiro(101), 240, 5, 0.40, 0.70, 0.06)
fit_std = fit_occupancy(sim_fp.detections)
fit_rl = fit_false_positive_occupancy(sim_fp.data)

# With 40% of true detections confirmed via secondary verification (Miller et al. 2011)
sim_conf = simulate_false_positive_occupancy(Xoshiro(101), 240, 5, 0.40, 0.70, 0.06; b=0.40)
fit_conf = fit_false_positive_occupancy(sim_conf.data)

md_table(["estimator", "psi_hat", "SE(psi)", "p11_hat", "p10_hat", "b_hat"],
         [["true value (illustrative)", 0.400, "-", 0.700, 0.060, "0 / 0.400"],
          ["standard MacKenzie (ignores FP)", fit_std.mean_psi, fit_std.mean_psi_se,
           fit_std.mean_p, 0.0, "-"],
          ["Royle & Link (2006)", fit_rl.psi, fit_rl.psi_se, fit_rl.p11, fit_rl.p10, "-"],
          ["Miller et al. (2011, confirmed)", fit_conf.psi, fit_conf.psi_se, fit_conf.p11,
           fit_conf.p10, fit_conf.b]]; digits=3)
```

| estimator                       | psi_hat | SE(psi) | p11_hat | p10_hat |     b_hat |
|:--------------------------------|--------:|--------:|--------:|--------:|----------:|
| true value (illustrative)       |     0.4 |      \- |     0.7 |    0.06 | 0 / 0.400 |
| standard MacKenzie (ignores FP) |   0.566 |   0.033 |   0.572 |     0.0 |        \- |
| Royle & Link (2006)             |   0.439 |   0.037 |   0.676 |   0.049 |        \- |
| Miller et al. (2011, confirmed) |   0.402 |   0.034 |   0.707 |   0.059 |     0.431 |

Ignoring a $6\%$ false-positive rate inflates estimated occupancy from
$0.40$ to over $0.50$, whereas both the Royle–Link estimator and the
Miller et al. confirmed-detection extension recover the true occupancy
rate cleanly—with confirmation shrinking $\mathrm{SE}(\hat{\psi})$
markedly.

## 4. Multiscale 3-level eDNA occupancy and Fisher-information allocation

Environmental DNA surveys separate three nested processes (Nichols et
al. 2008; Dorazio & Erickson 2018): site occupancy ($\psi$), target DNA
availability in a water sample ($\theta$), and qPCR laboratory replicate
detection ($p$).

``` julia
sim_edna = simulate_multiscale_occupancy(Xoshiro(202), 180, 4, 3, 0.50, 0.65, 0.80)
fit_edna = fit_multiscale_occupancy(sim_edna.data)

md_table(["parameter", "true (illustrative)", "MLE", "SE"],
         [["site occupancy (psi)", 0.50, fit_edna.psi, fit_edna.psi_se],
          ["sample availability (theta)", 0.65, fit_edna.theta, fit_edna.theta_se],
          ["qPCR detection (p)", 0.80, fit_edna.p, fit_edna.p_se],
          ["per-sample detection p_sample", 0.65 * (1 - 0.2^3), fit_edna.p_sample, "-"],
          ["cumulative site detection p_site", 1 - (1 - 0.65 * (1 - 0.2^3))^4,
           fit_edna.p_site, "-"]]; digits=3)
```

| parameter                        | true (illustrative) |   MLE |    SE |
|:---------------------------------|--------------------:|------:|------:|
| site occupancy (psi)             |                 0.5 | 0.507 | 0.038 |
| sample availability (theta)      |                0.65 | 0.659 | 0.027 |
| qPCR detection (p)               |                 0.8 | 0.806 | 0.015 |
| per-sample detection p_sample    |               0.645 | 0.654 |    \- |
| cumulative site detection p_site |               0.984 | 0.986 |    \- |

Using exact 3-level Fisher information (zero Monte Carlo jitter),
`optimal_edna_design` allocates a monitoring budget across sites ($S$),
water samples ($J$), and qPCR replicates ($K$):

``` julia
opt_edna = optimal_edna_design(0.50, 0.65, 0.80; budget=1200.0, site_cost=12.0,
                               sample_cost=4.0, pcr_cost=1.0, max_samples=6, max_pcrs=6)
top5 = sort(opt_edna.candidates; by=c -> c.expected_se)[1:5]
md_table(["sites S", "samples J", "qPCRs K", "cost", "site detection p*", "expected SE(psi)"],
         [[c.S, c.J, c.K, c.total_cost, c.p_site, c.expected_se] for c in top5]; digits=4)
```

| sites S | samples J | qPCRs K |   cost | site detection p\* | expected SE(psi) |
|:--------|----------:|--------:|-------:|-------------------:|-----------------:|
| 40.0    |       3.0 |     2.0 | 1200.0 |             0.9468 |            0.085 |
| 36.0    |       3.0 |     3.0 | 1188.0 |             0.9552 |           0.0884 |
| 33.0    |       4.0 |     2.0 | 1188.0 |               0.98 |           0.0891 |
| 33.0    |       3.0 |     4.0 | 1188.0 |             0.9567 |           0.0921 |
| 50.0    |       2.0 |     2.0 | 1200.0 |             0.8586 |           0.0929 |

## 5. Exact Observation Channel algebra, `FiniteKernels`, and `DecisionAnalysis`

`ObservationChannel` represents discrete imperfect-detection protocols
as column-stochastic matrices that preserve exact `Rational` arithmetic.
A 3-level eDNA protocol factors as the exact sequential composition of
sample availability and qPCR detection:

``` julia
ch_avail = edna_availability_channel(2 // 3, 2)
ch_pcr = edna_pcr_channel(4 // 5, 2, 3)
ch_edna = compose_channels(ch_avail, ch_pcr)
ch_edna == multiscale_edna_channel(2 // 3, 4 // 5, 2, 3)
```

    true

Combining an independent visual survey and the eDNA protocol on the same
site via `joint_observation_channel` strictly increases Shannon mutual
information, and converts losslessly into `FiniteKernels.FiniteKernel`
with exact agreement on Bayesian inversion:

``` julia
prior = [1 // 2, 1 // 2]
ch_vis = occupancy_channel(1 // 2, 2; obs_name=:visual)
ch_both = joint_observation_channel(ch_vis, ch_edna)

# Verify exact parity with FiniteKernels.invert_kernel
fk_prior = state(FiniteSpace(FiniteAxis(:occupancy, [:unoccupied, :occupied])), prior)
inv_em = posterior_belief(prior, ch_edna)
inv_fk = invert_kernel(fk_prior, to_finite_kernel(ch_edna))
parity_ok = (vec(kernel_matrix(inv_fk.evidence)) == inv_em.evidence) &&
            (kernel_matrix(inv_fk.inverse) == inv_em.inverse)

md_table(["protocol", "signals", "Shannon MI (bits)", "FiniteKernels parity"],
         [["visual search (p=1/2, K=2)", length(ch_vis.observations),
           shannon_mutual_information(prior, ch_vis), "-"],
          ["eDNA (theta=2/3, p=4/5, J=2, K=3)", length(ch_edna.observations),
           shannon_mutual_information(prior, ch_edna), string(parity_ok)],
          ["joint visual + eDNA", length(ch_both.observations),
           shannon_mutual_information(prior, ch_both), "-"]]; digits=4)
```

| protocol | signals | Shannon MI (bits) | FiniteKernels parity |
|:---|---:|---:|---:|
| visual search (p=1/2, K=2) | 3 | 0.5488 | \- |
| eDNA (theta=2/3, p=4/5, J=2, K=3) | 3 | 0.7335 | true |
| joint visual + eDNA | 9 | 0.9056 | \- |

Finally, `EcologicalMonitoringDecisionAnalysisExt` connects both exact
finite channels (`to_experiment`, `survey_or_act`) and continuous
monitoring designs (`monitoring_study_design`, `evsi`, `enbs_curve`,
`optimal_sample_size`) directly to `DecisionAnalysis.jl`. Consider an
illustrative habitat-management decision valued in individuals (no
monetary valuation): protecting an occupied wetland yields $100$
individuals vs. $20$ under no action, while unnecessary intervention at
an unoccupied site costs $15$ individuals in disturbance ($85$
vs. $100$).

``` julia
payoff = PayoffTable([:no_intervention, :protect], [:unoccupied, :occupied],
                     [100 20; 85 100])
prob_fin = DecisionProblem(payoff, FiniteBelief([:unoccupied, :occupied], prior);
                           baseline=:no_intervention)

evsi_vis = evsi(prob_fin, to_experiment(ch_vis))
evsi_edna = evsi(prob_fin, to_experiment(ch_edna))
evsi_both = evsi(prob_fin, to_experiment(ch_both))
soa = survey_or_act(prob_fin, to_experiment(ch_edna);
                    action_costs=(; no_intervention=0, protect=40), survey_cost=4)

md_table(["protocol", "exact EVSI (individuals)", "rational form"],
         [["visual search", Float64(evsi_vis), exact(evsi_vis)],
          ["eDNA protocol", Float64(evsi_edna), exact(evsi_edna)],
          ["joint visual + eDNA", Float64(evsi_both), exact(evsi_both)],
          ["`survey_or_act` choice (eDNA)", string(soa.choice), "-"]]; digits=3)
```

| protocol                      | exact EVSI (individuals) | rational form |
|:------------------------------|-------------------------:|--------------:|
| visual search                 |                      0.0 |             0 |
| eDNA protocol                 |                    2.912 |  163811/56250 |
| joint visual + eDNA           |                    6.353 |  357359/56250 |
| `survey_or_act` choice (eDNA) |                   survey |            \- |

We can also propagate the fitted eDNA parameter uncertainty
(`parameter_draws(fit_edna)`) into a sample-based EVSI / ENBS curve over
candidate monitoring sample sizes $S$:

``` julia
draws = parameter_draws(fit_edna; n_draws=600, seed=55)
sb = SampleBelief(draws)
Q_samp = vcat((100.0 .* (1.0 .- draws.psi) .+ 20.0 .* draws.psi)',
              (85.0 .* (1.0 .- draws.psi) .+ 100.0 .* draws.psi)')
prob_samp = DecisionProblem(PayoffTable([:no_intervention, :protect],
                                        [Symbol(:s, i) for i in 1:600], Q_samp),
                            sb; baseline=:no_intervention)
site_counts = [5, 10, 20, 40, 80]
evsi_vals = [evsi(prob_samp,
                  SummaryStatistics(prob_samp,
                                    monitoring_study_design(:multiscale_edna; sites=s,
                                                            samples=3, pcrs=3);
                                    seed=100 + s)) for s in site_counts]
curve = enbs_curve(evsi_vals; n=site_counts, setup_cost=0.5, per_sample_cost=0.04,
                   population=10)
opt_n = optimal_sample_size(curve)

plt_enbs = plot(site_counts, [r.population_evsi for r in curve];
                marker=:circle, label="population EVSI",
                xlabel="sites surveyed (S)", ylabel="individuals-equivalent",
                title="Multiscale eDNA EVSI and ENBS (optimal S = $(Int(opt_n.n)))")
plot!(plt_enbs, site_counts, [r.cost for r in curve]; linestyle=:dash, label="survey cost")
plot!(plt_enbs, site_counts, [r.enbs for r in curve]; marker=:square, label="ENBS")
hline!(plt_enbs, [0.0]; color=:black, linewidth=1, label="")
png_figure(plt_enbs)
```

![](01_occupancy_and_survey_design_files/figure-commonmark/cell-14-output-1.png)

## References

- Dorazio RM, Erickson RA (2018). ednaoccupancy: An R package for
  multiscale occupancy modelling of environmental DNA data. *Molecular
  Ecology Resources* 18:368–380.
- Hyde EJ, Simons TR (2001). Sampling plethodontid salamanders: sources
  of variability. *Journal of Wildlife Management* 65:624–632.
- MacKenzie DI, Nichols JD, Lachman GB, Droege S, Royle JA, Langtimm CA
  (2002). Estimating site occupancy rates when detection probabilities
  are less than one. *Ecology* 83:2248–2255.
- MacKenzie DI, Royle JA (2005). Designing occupancy studies: general
  advice and allocating survey effort. *Journal of Applied Ecology*
  42:1105–1114.
- MacKenzie DI, Nichols JD, Royle JA, Pollock KH, Bailey LL, Hines JE
  (2006). *Occupancy Estimation and Modeling*. Academic Press.
- Miller DA, Nichols JD, McClintock BT, Campbell Grant EH, Bailey LL,
  Weir LA (2011). Improving occupancy estimation when two types of
  observational error occur. *Ecology* 92:1422–1428.
- Nichols JD, Bailey LL, O’Connell AF, Talancy NW, Campbell Grant EH,
  Gilbert AT, Annand EM, Husband TP, Hines JE (2008). Multi-scale
  occupancy estimation and modelling using multiple detection methods.
  *Journal of Applied Ecology* 45:1321–1329.
- Royle JA, Link WA (2006). Generalized site occupancy models allowing
  for false positive and false negative errors. *Ecology* 87:835–841.
