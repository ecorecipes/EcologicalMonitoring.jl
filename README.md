# EcologicalMonitoring.jl

Statistical ecological monitoring, imperfect-detection inference, Integrated Population
Models (IPMs), survey design, and Catlab-free observation channel algebra for the
`ecorecipes` Julia ecosystem (Julia 1.13+).

## Features

- **Occupancy models**: single-season site occupancy with covariates (MacKenzie et al.
  2002), false-positive occupancy with optional confirmed detections (Royle & Link 2006;
  Miller et al. 2011), dynamic multi-season occupancy via scaled HMM forward recursion
  (MacKenzie et al. 2003), and 3-level multiscale eDNA occupancy (Nichols et al. 2008;
  Dorazio & Erickson 2018).
- **Abundance estimation**: Royle (2004) N-mixture models (`:poisson`, `:negbin`, `:zip`)
  with truncation tail-mass diagnostics and empirical Bayes site abundances; Buckland et al.
  (2001) line- and point-transect distance sampling (`:half_normal`, `:hazard_rate`,
  `:uniform_cosine`) using 64-point Gauss–Legendre quadrature and Horvitz–Thompson variance;
  and Zippin / Farnsworth removal sampling.
- **Capture–mark–recapture & SCR**: Otis et al. (1978) closed models (`:M0`, `:Mt`, `:Mb`)
  with exact profile-likelihood intervals, Lebreton et al. (1992) Cormack–Jolly–Seber m-array
  models with goodness-of-fit diagnostics, Pradel (1996) temporal-symmetry growth rate and
  seniority, Schwarz & Arnason (1996) Jolly–Seber POPAN, and 2D Spatial Capture–Recapture
  (Efford 2004; Royle et al. 2014).
- **Integrated Population Models (IPM)**: Besbeas et al. (2002) / Schaub & Kéry (2021) joint
  likelihood fusing count time series, adult and juvenile CMR m-arrays, and brood
  productivity counts, with direct variance-reduction comparison against separate analyses.
- **Survey design & Observation Channel Algebra**: MacKenzie & Royle (2005) optimal
  site-vs.-visit allocation, exact 3-level eDNA Fisher-information design, BACI & trend
  power analysis, Wald SPRT, and exact `Rational`-preserving `ObservationChannel`
  sequential/parallel composition and Bayesian inversion.
- **Ecosystem integration**: implements `EcologicalInterfaces` (`parameter_draws`,
  `draw_weights`, `with_parameters`, `apply_action`, `simulate`, `outcome`), `StatsAPI`,
  `Tables.jl`, and optional weak-dependency bridges to `FiniteKernels.jl`,
  `DecisionAnalysis.jl`, and `ResilienceCore.jl` while remaining strictly Catlab-free
  (ADR 0009).

## Quick example

```julia
using EcologicalMonitoring

# Lebreton et al. (1992) European Dipper (Cinclus cinclus, 1981-1987) m-array
released = [22, 60, 78, 80, 88, 98]
recaptures = [11  2  0  0  0  0;
               0 24  1  0  0  0;
               0  0 34  2  0  0;
               0  0  0 45  1  2;
               0  0  0  0 51  0;
               0  0  0  0  0 52]
dipper = CaptureHistoryData(released, recaptures)
flood = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]

m_const = fit_cjs(dipper; phi=:constant, p=:constant)
m_flood = fit_cjs(dipper; phi=flood, p=:constant)
compare_models((; phi_flood_p_dot=m_flood, phi_dot_p_dot=m_const))
```

## Documentation and vignettes

- Tutorials and published-study replications live under `vignettes/` and are synced to
  `docs/src/tutorials/`.
- See `docs/src/categorical.md` for the category-theoretic blueprint connecting
  `EcologicalMonitoring.jl` to a companion `CategoricalEcologicalMonitoring.jl`.
