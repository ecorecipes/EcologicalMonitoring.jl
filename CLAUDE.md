# EcologicalMonitoring.jl

Statistical ecological monitoring, imperfect-detection inference, capture–mark–recapture,
spatial capture–recapture, Integrated Population Models (IPMs), survey design, power
analysis, sequential testing, and Catlab-free observation channel algebra for the
`ecorecipes` Julia 1.13 ecosystem.

## Place in the ecosystem

`EcologicalMonitoring.jl` sits in the Catlab-free numerical core of `ecorecipes` (ADR 0009).
Its hard dependencies are registered Julia statistical/numerical packages (`Distributions`,
`ForwardDiff`, `LogExpFunctions`, `Optim`, `SpecialFunctions`, `StatsAPI`, `Tables`),
standard libraries (`LinearAlgebra`, `Logging`, `Random`, `Statistics`), and the
zero-dependency `EcologicalInterfaces.jl`.

Three optional weak-dependency extensions bridge directly into the rest of the ecosystem
without adding hard dependencies:

- `ext/EcologicalMonitoringFiniteKernelsExt.jl` (`FiniteKernels`): exact `Rational`-preserving
  `to_finite_kernel` / `FiniteKernel(::ObservationChannel)` and `from_finite_kernel` /
  `ObservationChannel(::FiniteKernel)`.
- `ext/EcologicalMonitoringDecisionAnalysisExt.jl` (`DecisionAnalysis`): `to_experiment` /
  `Experiment(::ObservationChannel)` and `MonitoringStudyDesign <: AbstractStudyDesign`
  (`:occupancy`, `:multiscale_edna`, `:nmixture`, `:distance`) implementing `simulate_study`
  and `study_loglikelihood` for `evsi`, `enbs_curve`, `optimal_sample_size`, and
  `survey_or_act`.
- `ext/EcologicalMonitoringResilienceCoreExt.jl` (`ResilienceCore`): `derivation_events` /
  `derivation_ledger` on all fitted models (multi-stream composition ledger for IPMs;
  truncation event for N-mixture), plus `coarsening_bound` emitting `CoarseningBound` TV
  fidelity certificates for truncated N-mixture fits and observation-channel coarsening.

A companion `CategoricalEcologicalMonitoring.jl` can lift `ObservationChannel` into
`MarkovCategories` / **FinStoch** and IPM fusion into undirected wiring diagrams /
structured cospans without modifying this package (see `docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: ZERO `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`.
- **Reserved ecosystem names**: NEVER define, import, or export `:compose`, `:otimes`,
  `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, or `:regrets`.
  Enforced by `test/test_docstrings.jl`.
- **Zero `Core.Box` closures**: Every method owned by `EcologicalMonitoring` must be free of
  boxed closure variables. Use immutable functor structs for objective, gradient, and
  delta-method transforms. Enforced by `test/test_docstrings.jl`.
- **Exact AD & observed Fisher information**: Every log-likelihood is generic over `Real`
  (AD-safe under `ForwardDiff.Dual`), uses `LogExpFunctions` for overflow-free log-space
  arithmetic, and computes delta-method SEs from the exact `ForwardDiff` Hessian.
- **Exact `Rational` preservation**: `ObservationChannel`, `identity_channel`,
  `compose_channels`, `parallel_channels`, `joint_observation_channel`,
  `marginal_observations`, `posterior_belief`, and all domain channel constructors preserve
  exact `Rational` arithmetic when given exact inputs.
- **Immutable types & seeded `Xoshiro`**: All public structs are immutable and copy their
  input arrays. All simulation and Monte Carlo routines use seeded `Random.Xoshiro`.
- **Every owned exported symbol has a docstring** (`test/test_docstrings.jl`) and is
  included in the strict Documenter manual (`docs/make.jl`, no `warnonly`).

## Layout

- `src/errors.jl`: `EcologicalMonitoringError` and typed subclasses (`MonitoringDomainError`,
  `ConvergenceError`, `DesignError`, `MissingMonitoringExtensionError`).
- `src/utils.jl`: `AbstractMonitoringFit`, AD-backed BFGS MLE solver, rank-deficiency
  observed Fisher inversion, exact Golub–Welsch Gauss–Legendre quadrature, `StatsAPI`
  methods, and `compare_models` (`ModelComparisonTable`).
- `src/occupancy.jl`: single-season occupancy (MacKenzie et al. 2002), false-positive
  occupancy (Royle & Link 2006; Miller et al. 2011), dynamic multi-season occupancy via
  scaled HMM forward recursion (MacKenzie et al. 2003), and multiscale 3-level eDNA
  occupancy (Nichols et al. 2008; Dorazio & Erickson 2018).
- `src/abundance.jl`: N-mixture models (Royle 2004: `:poisson`, `:negbin`, `:zip`, explicit
  `tail_mass` truncation diagnostic, empirical Bayes site abundances), distance sampling
  (Buckland et al. 2001: `:line` & `:point`, ungrouped & binned, `:half_normal`,
  `:hazard_rate`, `:uniform_cosine`, Horvitz–Thompson density & variance), and removal
  sampling (Zippin 1956; Farnsworth et al. 2002).
- `src/cmr.jl`: closed CMR (Otis et al. 1978: `:M0`, `:Mt`, `:Mb` with exact profile-likelihood
  CIs), Cormack–Jolly–Seber m-array models (Lebreton et al. 1992), Pradel (1996)
  temporal-symmetry recruitment & growth rate, Jolly–Seber POPAN (Schwarz & Arnason 1996),
  and 2D Spatial Capture–Recapture (Efford 2004; Borchers & Efford 2008; Royle et al. 2014).
- `src/ipm.jl`: Integrated Population Models (Besbeas et al. 2002; Schaub & Kéry 2021)
  fusing counts, adult/juvenile CMR m-arrays, and brood productivity, plus
  `compare_ipm_separate`.
- `src/design.jl`: MacKenzie & Royle (2005) optimal occupancy allocation, exact 3-level
  eDNA Fisher-information design, BACI & trend power analysis, Wald SPRT, and Catlab-free
  `ObservationChannel` algebra.
- `src/interfaces.jl`: `EcologicalInterfaces` adapters (`parameter_draws`, `draw_weights`,
  `MonitoringDesignProblem`), extension stubs, `Tables.jl` row access, and `Base.show`.
- `ext/`: weak-dependency extensions for `FiniteKernels`, `DecisionAnalysis`, and
  `ResilienceCore`.
- `vignettes/`: three executed Quarto vignettes rendered once to `.md`, `.html`, and `.pdf`
  and synced to `docs/src/tutorials/`.
- `validation/` & `test/fixtures/validation/`: cross-language validation scripts against
  R (`unmarked`, `Distance`, `marked`, `secr`) and Python (`numpy`, `scipy`) plus
  provenance-stamped JSON fixtures read by pure-Julia `test/test_validation.jl`.

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl --check
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

Formatted with `Runic.jl` (`julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
