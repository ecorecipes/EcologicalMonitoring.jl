# Changelog

All notable changes to `EcologicalMonitoring.jl` are documented in this file.

## [0.1.2] - 2026-12-08

### Added
- **Exact 2-stage Galton–Watson branching evaluation for `MonitoringDesignProblem`:**
  - Added `expected_outcome(prob[, θ[, action]])` computing exact analytical conditional
    mean abundance trajectories (`final_abundance`, `mean_abundance`, `mean_trajectory`),
    exact demographic variances (`final_abundance_var`, `mean_abundance_var`,
    `persisted_var`, `variance_trajectory`), and exact finite-horizon persistence /
    extinction probabilities (`persisted`, `extinction_probability`,
    `persistence_trajectory`) via exact Poisson thinning and 2-type PGF recursion in
    `O(horizon)` time without Monte Carlo sampling.
  - Added opt-in `exact = true` keyword on `MonitoringDesignProblem` (defaulting to
    `exact = false` so the existing stochastic `simulate(prob; rng)` contract is preserved
    unchanged) enabling zero-variance analytical evaluation through standard
    `EcologicalInterfaces` (`with_parameters`, `apply_action`, `simulate`, `outcome`) loops.

## [0.1.1] - 2026-12-01

- Added `OptimalEDNADesign`, `compare_channels_mi_evsi`, Runic.jl formatting, and
  enforced Aqua.jl + JET.jl CI checks.

## [0.1.0] - 2026-11-29

- Initial release: occupancy, N-mixture, distance/removal sampling, CMR/SCR, IPMs,
  survey design, observation channel algebra, and weak-dependency ecosystem bridges.
