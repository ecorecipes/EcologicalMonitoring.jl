# Validation against other software

Comparisons of `EcologicalMonitoring.jl` with established R packages (`unmarked`,
`Distance`, `marked`, `secr`) and with independent Python implementations (`numpy`, `scipy`).
The scripts here write small, provenance-stamped JSON fixture files under
`test/fixtures/validation/`; the Julia test suite (`test/test_validation.jl`) only reads
those fixtures, so `Pkg.test()` remains 100% pure Julia with neither R nor Python required.

## Licence & GPL boundary

The R reference packages (`unmarked`, `Distance`/`mrds`, `marked`, `secr`) are licensed under
the GPL. No R source code and no GPL-licensed datasets shipped inside R packages are copied
into this repository. All shared validation inputs in
`test/fixtures/validation/shared_inputs.json` are generated deterministically by
`validation/make_inputs.jl` from seeded synthetic draws (`Random.Xoshiro(202601..202611)`)
together with two small published summary tables from the peer-reviewed literature:

- **MacKenzie et al. (2002, *Ecology* 83:2248–2255; 2006, Table 4.1)**: blue-ridge two-lined
  salamander sufficient detection matrix (39 sites × 5 visits, 18 sites with at least one
  detection, 30 total detections).
- **Lebreton et al. (1992, *Ecological Monographs* 62:67–118, Table 2)**: European Dipper
  (*Cinclus cinclus*) 7-occasion capture–recapture m-array (294 releases across 6 cohorts),
  expanded deterministically into individual capture histories via `histories_from_marray`
  for `marked::crm`.

## What is compared

| Model / Estimator | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Single-season occupancy (`fit_occupancy`): constant salamander & site/visit covariates with missing visits | R `unmarked::occu` 1.5.2 | `unmarked_distance_marked_reference.R` | `test/fixtures/validation/r_monitoring_reference.json` |
| Royle–Link false-positive occupancy (`fit_false_positive_occupancy`) | R `unmarked::occuFP` 1.5.2 | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| Dynamic multi-season occupancy (`fit_dynamic_occupancy`) | R `unmarked::colext` 1.5.2 | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| N-mixture abundance (`fit_nmixture`, `:poisson` & `:negbin` at `K = 60`) & empirical Bayes site abundances | R `unmarked::pcount` + `unmarked::ranef` / `bup` 1.5.2 | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| Line-transect distance sampling (`fit_distance`, `:half_normal` & `:hazard_rate`, no adjustments) | R `Distance::ds` 2.0.1 (`mrds` 3.0.1) | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| Cormack–Jolly–Seber (`fit_cjs`, Dipper `phi(.)p(.)` & `phi(flood)p(.)`) | R `marked::crm` 1.2.8 | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| 2D Spatial Capture–Recapture (`fit_scr`, hazard half-normal on shared mask) | R `secr::secr.fit` 5.6.1 (`detectfn = "HHN"`) | `unmarked_distance_marked_reference.R` | `r_monitoring_reference.json` |
| Multiscale 3-level eDNA occupancy (`fit_multiscale_occupancy`) | Independent Python (`scipy.optimize.minimize`, BFGS + central-difference Hessian) | `scipy_reference.py` | `test/fixtures/validation/py_monitoring_reference.json` |
| Pradel (1996) temporal-symmetry CMR (`fit_pradel`) | Independent Python (`scipy`) | `scipy_reference.py` | `py_monitoring_reference.json` |
| Jolly–Seber POPAN super-population CMR (`fit_popan`) | Independent Python (`scipy`) | `scipy_reference.py` | `py_monitoring_reference.json` |
| Closed-population CMR (`fit_closed_cmr`, `:M0` + profile CI, `:Mb`) & Zippin removal (`fit_removal`) | Independent Python (`scipy.optimize` + `brentq`) | `scipy_reference.py` | `py_monitoring_reference.json` |
| Integrated Population Model (`fit_ipm`, joint counts + juvenile/adult CMR + productivity) | Independent Python (`scipy`) | `scipy_reference.py` | `py_monitoring_reference.json` |
| Analytical BACI power (`baci_power`, paired & unpaired) & Wald SPRT (`sprt_test`, Bernoulli & Poisson) | Independent Python (`scipy.stats.nct`, exact log-likelihood ratios) | `scipy_reference.py` | `py_monitoring_reference.json` |

## Versions used

- **Julia**: 1.13 (`EcologicalMonitoring.jl` 0.1.0, `ForwardDiff` 1.5.0, `Optim` 2.3.2, `JSON` 1.13.4).
- **R**: 4.6.0 (2026-04-24), `unmarked` 1.5.2, `Distance` 2.0.1 (`mrds` 3.0.1), `marked` 1.2.8, `secr` 5.6.1, `jsonlite` 2.0.0.
- **Python**: 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`requirements.txt`).

## How to run

From the package root:

```sh
# 1. Regenerate deterministic shared inputs (only if changing synthetic benchmarks)
julia +1.13 --project -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add("JSON"); include("validation/make_inputs.jl")'

# 2. R reference fixtures (requires unmarked, Distance, marked, secr, jsonlite)
Rscript -e 'install.packages(c("unmarked", "Distance", "marked", "secr", "jsonlite"), repos = "https://cloud.r-project.org")'
Rscript validation/unmarked_distance_marked_reference.R

# 3. Python reference fixtures (local venv, ignored by git)
python3 -m venv validation/.venv
validation/.venv/bin/pip install -r validation/requirements.txt
validation/.venv/bin/python validation/scipy_reference.py

# 4. Run the pure-Julia test suite (reads fixtures only; needs neither R nor Python)
julia +1.13 --project -e 'using Pkg; Pkg.test()'

# 5. Print side-by-side numerical comparison table
julia +1.13 -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add("JSON"); include("validation/compare_all.jl")'
```

## Results

### R reference packages (`unmarked`, `Distance`, `marked`, `secr`)

#### Occupancy (`unmarked::occu`, `occuFP`, `colext`)

| Model & Quantity | Ours | R reference | `\|Diff\|` |
|:--|:--|--:|--:|
| `occu` salamander: $\hat{\psi}$ | `0.594623` | `0.594623` | `6.05e-8` |
| `occu` salamander: $\mathrm{SE}(\hat{\psi})$ | `0.122599` | `0.122599` | `1.39e-8` |
| `occu` salamander: $\hat{p}$ | `0.258729` | `0.258729` | `1.07e-7` |
| `occu` salamander: $\mathrm{SE}(\hat{p})$ | `0.057702` | `0.057702` | `1.80e-8` |
| `occu` salamander: $\log L$ | `-80.879295` | `-80.879295` | `3.41e-12` |
| `occu` salamander: AIC | `165.758589` | `165.758589` | `6.82e-12` |
| `occu` covariates + missing: $\hat{\beta}_{\psi,0}$ (SE) | `0.290452` (`0.260705`) | `0.290448` (`0.260705`) | `3.70e-6` (`1.40e-7`) |
| `occu` covariates + missing: $\hat{\beta}_{\psi,\text{hab}}$ (SE) | `1.355118` (`0.323271`) | `1.355120` (`0.323271`) | `2.41e-6` (`1.50e-7`) |
| `occu` covariates + missing: $\hat{\beta}_{p,0}$ (SE) | `-0.306606` (`0.161464`) | `-0.306606` (`0.161464`) | `4.38e-8` (`4.20e-8`) |
| `occu` covariates + missing: $\hat{\beta}_{p,\text{eff}}$ (SE) | `0.915489` (`0.168458`) | `0.915490` (`0.168459`) | `9.73e-7` (`5.57e-8`) |
| `occu` covariates + missing: $\log L$ | `-197.985223` | `-197.985223` | `1.82e-10` |
| `occuFP` Royle–Link: $\hat{\psi}$ (SE) | `0.430792` (`0.045778`) | `0.430792` (`0.045778`) | `3.45e-8` (`6.05e-9`) |
| `occuFP` Royle–Link: $\hat{p}_{11}$ (SE) | `0.697133` (`0.031925`) | `0.697133` (`0.031925`) | `7.35e-8` (`3.47e-9`) |
| `occuFP` Royle–Link: $\hat{p}_{10}$ (SE) | `0.103092` (`0.019148`) | `0.103092` (`0.019148`) | `1.76e-9` (`3.12e-9`) |
| `occuFP` Royle–Link: $\log L$ | `-559.410101` | `-559.410101` | `6.93e-12` |
| `colext` dynamic: $\hat{\psi}_1$ (SE) | `0.632579` (`0.046437`) | `0.632594` (`0.046437`) | `1.48e-5` (`3.09e-7`) |
| `colext` dynamic: $\hat{\gamma}$ (SE) | `0.294456` (`0.040406`) | `0.294457` (`0.040406`) | `1.08e-6` (`3.16e-7`) |
| `colext` dynamic: $\hat{\varepsilon}$ (SE) | `0.210783` (`0.029897`) | `0.210833` (`0.029899`) | `5.02e-5` (`1.86e-6`) |
| `colext` dynamic: $\hat{p}$ (SE) | `0.674767` (`0.017829`) | `0.674772` (`0.017828`) | `4.86e-6` (`2.90e-7`) |
| `colext` dynamic: $\log L$ | `-793.256773` | `-793.256774` | `1.48e-6` |

#### N-mixture abundance (`unmarked::pcount`, `K = 60`, and `ranef`/`bup`)

| Model & Quantity | Ours | R reference | `\|Diff\|` |
|:--|:--|--:|--:|
| `pcount` Poisson: $\hat{\lambda}$ (SE) | `5.490279` (`0.424841`) | `5.490338` (`0.424861`) | `5.91e-5` (`2.02e-5`) |
| `pcount` Poisson: $\hat{p}$ (SE) | `0.553251` (`0.035729`) | `0.553240` (`0.035730`) | `1.03e-5` (`1.23e-6`) |
| `pcount` Poisson: $\log L$ | `-552.238100` | `-552.238100` | `4.74e-8` |
| `pcount` Poisson: $\max_i |\hat{N}_i^{\text{EB}} - \text{bup}_i|$ (80 sites) | `0.000132` | `0` | `1.32e-4` |
| `pcount` NegBin: $\hat{\lambda}$ (SE) | `4.038865` (`0.421640`) | `4.038863` (`0.421639`) | `1.98e-6` (`7.35e-7`) |
| `pcount` NegBin: $\hat{p}$ (SE) | `0.553992` (`0.038206`) | `0.553993` (`0.038206`) | `2.89e-7` (`6.58e-8`) |
| `pcount` NegBin: dispersion $\hat{\alpha}$ | `3.405687` | `3.405699` | `1.16e-5` |
| `pcount` NegBin: $\log L$ | `-505.139535` | `-505.139535` | `6.76e-11` |
| `pcount` NegBin: $\max_i |\hat{N}_i^{\text{EB}} - \text{bup}_i|$ (80 sites) | `0.000008` | `0` | `7.82e-6` |

#### Distance sampling (`Distance::ds`, line transect, 15 transects, `w = 20`)

| Model & Quantity | Ours | R reference | `\|Diff\|` | Notes |
|:--|:--|--:|--:|:--|
| Half-normal: $\hat{\sigma}$ | `8.598389` | `8.598383` | `6.11e-6` | |
| Half-normal: $\hat{P}_a$ | `0.528038` | `0.528038` | `3.28e-7` | |
| Half-normal: $\widehat{\mathrm{ESW}}$ | `10.560763` | `10.560756` | `6.55e-6` | |
| Half-normal: $\hat{D}$ | `0.008143` | `0.008143` | `5.05e-9` | |
| Half-normal: $\log L$ | `-720.809988` | `-720.809988` | `7.70e-11` | |
| Half-normal: $\mathrm{SE}(\hat{P}_a)$ | `0.026518` | `0.026015` | `5.03e-4` | Observed Fisher vs `mrds` BHHH (Finding 2) |
| Half-normal: $\mathrm{SE}(\hat{D})$ | `0.000614` | `0.000609` | `5.14e-6` | Identical Fewster R2 `cv.ER = 0.05622541` |
| Hazard-rate: $\hat{\sigma}$ | `6.232703` | `6.226120` | `6.58e-3` | Verified against `QuadGK` exact MLE (Finding 3) |
| Hazard-rate: $\hat{b}$ | `1.637779` | `1.636244` | `1.53e-3` | |
| Hazard-rate: $\hat{P}_a$ | `0.482940` | `0.482698` | `2.43e-4` | |
| Hazard-rate: $\hat{D}$ | `0.008904` | `0.008908` | `4.48e-6` | |
| Hazard-rate: $\log L$ | `-721.343813` | `-721.343945` | `1.32e-4` | Ours higher; `QuadGK` exact = `-721.343813` |
| Hazard-rate: $\mathrm{SE}(\hat{P}_a)$ | `0.055393` | `0.043453` | `1.19e-2` | Observed Fisher vs `mrds` BHHH (Finding 2) |

#### Cormack–Jolly–Seber (`marked::crm`, Lebreton 1992 Dipper)

| Model & Quantity | Ours | R reference | `\|Diff\|` |
|:--|:--|--:|--:|
| `phi(.)p(.)`: $\hat{\phi}$ (SE) | `0.560243` (`0.025133`) | `0.560213` (`0.025133`) | `3.02e-5` (`3.13e-7`) |
| `phi(.)p(.)`: $\hat{p}$ (SE) | `0.902584` (`0.028586`) | `0.902608` (`0.028582`) | `2.40e-5` (`3.92e-6`) |
| `phi(flood)p(.)`: $\hat{\phi}_{\text{normal}}$ (SE) | `0.607096` (`0.030949`) | `0.607095` (`0.030949`) | `7.65e-7` (`1.70e-8`) |
| `phi(flood)p(.)`: $\hat{\phi}_{\text{flood}}$ (SE) | `0.468827` (`0.043235`) | `0.468826` (`0.043235`) | `8.86e-7` (`1.63e-8`) |
| `phi(flood)p(.)`: $\hat{p}$ (SE) | `0.899789` (`0.029270`) | `0.899790` (`0.029269`) | `7.73e-7` (`1.19e-7`) |
| Likelihood-ratio $\Delta(-2\ell)$ (const vs flood) | `6.734888` | `6.734890` | `1.74e-6` |

#### 2D Spatial Capture–Recapture (`secr::secr.fit`, `detectfn = "HHN"`, shared mask)

| Quantity | Ours | R `secr` | `\|Diff\|` | Notes |
|:--|:--|--:|--:|:--|
| Density $\hat{D}$ (per unit$^2$) | `1.629814` | `1.629807` | `7.34e-6` | `secr` output divided by `10000` (ha → unit$^2$) |
| $\mathrm{SE}(\hat{D})$ (delta vs log-normal) | `0.195440` | `0.196051` | `6.10e-4` | Exact log-normal SE from our `se[1]` = `0.19614` (Finding 4) |
| Baseline hazard $\hat{g}_0$ / $\hat{\lambda}_0$ | `0.353946` | `0.353946` | `3.96e-8` | Both use $p = 1 - \exp(-\lambda_0 e^{-d^2/(2\sigma^2)})$ |
| $\mathrm{SE}(\hat{g}_0)$ (delta vs log-normal) | `0.033435` | `0.033510` | `7.57e-5` | Exact log-normal SE from our `se[2]` = `0.033510` |
| Spatial scale $\hat{\sigma}$ | `0.823002` | `0.823002` | `1.71e-7` | |
| $\mathrm{SE}(\hat{\sigma})$ (delta vs log-normal) | `0.035875` | `0.035899` | `2.38e-5` | Exact log-normal SE from our `se[3]` = `0.035892` |
| $\log L$ (Borchers & Efford 2008 Eq. 5) | `-438.206819` | `-438.206819` | `8.15e-10` | After Finding 1 fix |
| AIC | `882.413638` | `882.414` | `3.62e-4` | `secr::AIC` rounds to 3 decimal places |

---

### Independent Python (`numpy` / `scipy`) reference suite

| Model & Quantity | Ours | Python `scipy` | `\|Diff\|` |
|:--|:--|--:|--:|
| Multiscale eDNA: $\hat{\psi}$ (SE) | `0.575086` (`0.047007`) | `0.575086` (`0.046997`) | `1.12e-7` (`1.03e-5`) |
| Multiscale eDNA: $\hat{\theta}$ (SE) | `0.592635` (`0.032899`) | `0.592635` (`0.032896`) | `1.59e-8` (`3.11e-6`) |
| Multiscale eDNA: $\hat{p}$ (SE) | `0.786510` (`0.019591`) | `0.786510` (`0.019590`) | `2.40e-8` (`7.87e-7`) |
| Multiscale eDNA: $\log L$ | `-505.950188` | `-505.950188` | `3.92e-12` |
| Pradel: $\hat{\phi}$ (SE) | `0.715331` (`0.021986`) | `0.715331` (`0.021985`) | `4.89e-9` (`5.80e-7`) |
| Pradel: $\hat{f}$ (SE) | `0.329492` (`0.025911`) | `0.329492` (`0.025910`) | `9.94e-9` (`8.21e-7`) |
| Pradel: $\hat{p}$ (SE) | `0.586861` (`0.029883`) | `0.586861` (`0.029882`) | `7.47e-9` (`1.02e-6`) |
| Pradel: $\hat{\lambda}$ (SE) | `1.044823` (`0.022216`) | `1.044823` (`0.022216`) | `5.05e-9` (`1.58e-7`) |
| Pradel: $\hat{\gamma}$ (SE) | `0.684643` (`0.021519`) | `0.684643` (`0.021519`) | `7.99e-9` (`7.58e-7`) |
| Pradel: $\log L$ | `-1324.574705` | `-1324.574705` | `2.27e-13` |
| POPAN: $\hat{N}$ (SE) | `524.620300` (`17.807743`) | `524.620316` (`17.806836`) | `1.53e-5` (`9.06e-4`) |
| POPAN: $\hat{\phi}$ (SE) | `0.714529` (`0.022117`) | `0.714529` (`0.022115`) | `3.13e-10` (`1.43e-6`) |
| POPAN: $\hat{p}$ (SE) | `0.587537` (`0.030567`) | `0.587537` (`0.030564`) | `9.50e-9` (`3.36e-6`) |
| POPAN: $\max_t |\hat{b}_t - b_t^{\text{ref}}|$ (6 occasions) | `0` | `0` | `2.28e-7` |
| POPAN: $\log L$ | `-113.391046` | `-113.391046` | `8.28e-11` |
| Closed CMR $M_0$: $\hat{N}$ (SE) | `165.972738` (`6.720569`) | `165.972738` (`6.720102`) | `5.33e-8` (`4.67e-4`) |
| Closed CMR $M_0$: profile 95% CI | `[154.709370, 181.351590]` | `[154.709370, 181.351590]` | `8.53e-13` |
| Closed CMR $M_0$: $\hat{p}$ (SE) | `0.324150` (`0.020887`) | `0.324150` (`0.020886`) | `3.42e-9` (`6.42e-7`) |
| Closed CMR $M_0$: $\log L$ | `-59.641163` | `-59.641163` | `8.53e-14` |
| Closed CMR $M_b$: $\hat{N}$ (SE) | `274.372131` (`86.213747`) | `274.372121` (`86.185867`) | `1.01e-5` (`2.79e-2`) |
| Closed CMR $M_b$: $\hat{p}$ (SE) | `0.128897` (`0.053278`) | `0.128897` (`0.053261`) | `4.68e-9` (`1.70e-5`) |
| Closed CMR $M_b$: $\hat{c}$ (SE) | `0.692557` (`0.026250`) | `0.692557` (`0.026250`) | `3.11e-9` (`4.99e-8`) |
| Closed CMR $M_b$: $\log L$ | `-54.065245` | `-54.065245` | `5.68e-14` |
| Removal (Zippin): $\hat{N}$ (SE) | `199.017806` (`9.576245`) | `199.017800` (`9.573248`) | `6.17e-6` (`3.00e-3`) |
| Removal (Zippin): $\hat{p}$ (SE) | `0.414048` (`0.044305`) | `0.414048` (`0.044295`) | `2.72e-8` (`1.02e-5`) |
| Removal (Zippin): $\log L$ | `-9.870275` | `-9.870275` | `1.56e-13` |
| IPM: $\hat{\phi}_j$ (SE) | `0.373603` (`0.020312`) | `0.373603` (`0.020311`) | `1.70e-8` (`7.10e-7`) |
| IPM: $\hat{\phi}_a$ (SE) | `0.673492` (`0.016421`) | `0.673492` (`0.016420`) | `2.73e-9` (`6.04e-7`) |
| IPM: $\hat{f}$ (SE) | `2.145322` (`0.093039`) | `2.145322` (`0.093037`) | `1.34e-7` (`2.06e-6`) |
| IPM: $\hat{p}_{\text{cmr}}$ (SE) | `0.626474` (`0.024128`) | `0.626474` (`0.024128`) | `4.06e-9` (`1.37e-7`) |
| IPM: $\hat{N}_1$ (SE) | `134.786871` (`6.259058`) | `134.786871` (`6.259028`) | `1.08e-7` (`3.02e-5`) |
| IPM: $\hat{\lambda}$ (SE) | `1.074241` (`0.008528`) | `1.074241` (`0.008528`) | `4.11e-9` (`3.52e-8`) |
| IPM: component $\log L$ (counts / CMR / prod) | `-42.295 / -100.310 / -29.879` | `-42.295 / -100.310 / -29.879` | `<= 8.19e-7` |
| IPM: joint $\log L$ | `-172.484535` | `-172.484535` | `1.82e-12` |
| BACI power (paired / unpaired) | `0.962002` / `0.219707` | `0.962002` / `0.219707` | `3.07e-13` / `9.79e-14` |
| BACI interaction SE (paired / unpaired) | `0.379473` / `1.200000` | `0.379473` / `1.200000` | `0.00e+0` / `0.00e+0` |
| Wald SPRT bounds (`lower` / `upper`) | `-2.251292` / `2.890372` | `-2.251292` / `2.890372` | `0.00e+0` / `0.00e+0` |
| Wald SPRT LLR trajectories (Bernoulli & Poisson) | exact match (`stopping_n = 5, 6`) | exact match (`stopping_n = 5, 6`) | `0.00e+0` |

## Findings & Conventions

1. **SCR combinatorial constant aligned to Borchers & Efford (2008, Eq. 5) — fixed in `src/cmr.jl`.**
   On the first comparison run, `fit_scr` matched `secr::secr.fit` (`detectfn = "HHN"`) on
   every parameter ($\hat{D}$ to `7.3e-6`, $\hat{g}_0 = \hat{\lambda}_0$ to `4.0e-8`,
   $\hat{\sigma}$ to `1.7e-7`), but reported `loglik = -674.636` against `secr`'s
   `-438.207`. The difference was purely the unlabeled-individual multinomial constant:
   `_scr_loglik` had included the Poisson $-\log(n!)$ term without cancelling it against the
   multinomial numerator $+\log(n!) - \sum_h \log(n_h!)$ over unique capture-count histories
   (Borchers & Efford 2008, *Biometrics* 64:377–385, Eq. 5). Updating `_scr_loglik` in
   `src/cmr.jl` to use `comb_const = binom_const - sum_h log(n_h!)` left all MLEs, SEs, and
   $\Delta\text{AIC}$ unchanged while bringing `loglik` into agreement with `secr::secr.fit`
   to **`8.15e-10`**.

2. **`Distance::ds` (`mrds 3.0.1`) uses the BHHH score outer product rather than the observed Hessian.**
   For both half-normal and hazard-rate line transects, our exact `ForwardDiff` observed
   Fisher information ($H_{\text{HN}} = 302.456$, matching the closed-form `erf` second
   derivative to 14 digits; $H_{\text{HR}} = [73.057, -64.429; -64.429, 75.587]$) differs
   slightly from `ds$ddf$hessian` ($314.271$ and $[67.941, -57.356; -57.356, 82.203]$).
   Evaluating the Berndt–Hall–Hall–Hausman outer product of individual log-density scores
   $\sum_{i=1}^n \nabla\ell_i(\hat{\theta})\nabla\ell_i(\hat{\theta})^\top$ in Julia
   reproduces `mrds`'s reported Hessian to all 7 printed digits (`314.2701` and
   `[67.94121, -57.35614; -57.35614, 82.20349]`), accounting for the entire `p_a_se`
   difference (`0.026518` vs `0.026015` for HN; `0.055393` vs `0.043453` for HR). The
   Fewster et al. (2009) R2 encounter-rate CV agrees identically (`0.05622541` on both sides).

3. **Hazard-rate distance-sampling quadrature accuracy.**
   On the hazard-rate fit, `EcologicalMonitoring.jl` attains a slightly higher log-likelihood
   (`-721.343813` at $\hat{\sigma} = 6.232703, \hat{b} = 1.637779$) than default
   `Distance::ds` (`-721.343945` at $\hat{\sigma} = 6.226120, \hat{b} = 1.636244$).
   Independent verification with adaptive `QuadGK` (`rtol = 1e-13`) confirms our 64-point
   Gauss–Legendre integral matches `QuadGK` to `3.1e-13` and our MLE matches the exact
   `QuadGK` optimum (`6.232704`, `1.637779`, `-721.343813`) to 7 significant digits.

4. **`secr::predict` back-transformation SEs and area units.**
   `secr::secr.fit` reports density per hectare (`10,000` coordinate square units);
   `unmarked_distance_marked_reference.R` divides `secr`'s density and SE by `10,000` to
   match coordinate square units. On log-linked parameters, `secr::predict` computes
   exact log-normal standard errors $\hat{\theta}\sqrt{\exp(\mathrm{SE}(\log\hat{\theta})^2) - 1}$,
   whereas `EcologicalMonitoring.jl` reports first-order delta-method SEs
   $\hat{\theta}\,\mathrm{SE}(\log\hat{\theta})$. Applying `secr`'s log-normal formula to
   our `fit_scr.se` reproduces `secr`'s reported SEs to `<= 1e-4` (checked directly in
   `test/test_validation.jl`).

5. **`marked::crm` individual-history vs m-array log-likelihood constant.**
   `marked::crm` evaluates the individual capture-history deviance $-2\ell$ without the
   multinomial m-array combinatorial coefficient $\sum_i \log(R_i! / (n_{i0}!\prod_j m_{ij}!))$.
   The parameter estimates ($\hat{\phi}, \hat{p}$), standard errors, and the likelihood-ratio
   statistic $\Delta(-2\ell)$ between `phi(.)p(.)` and `phi(flood)p(.)` (`6.734888` vs
   `6.734890`, `|diff| = 1.74e-6`) agree tightly.

6. **Exact `ForwardDiff` Hessians vs finite-difference Hessians.**
   In `unmarked`, `marked`, `secr`, and our Python `scipy` reference, parameter covariance
   matrices come from finite-difference Hessians (central differences in Python, `optim`/`nlm`
   Hessians in R), whereas `EcologicalMonitoring.jl` computes exact observed Fisher
   information via `ForwardDiff.hessian`. This accounts for the tiny (`1e-6` to `3e-4`
   relative) SE differences on curved likelihoods such as closed CMR $M_b$ (`N_se`: `86.214`
   vs `86.186`).
