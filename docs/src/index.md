# EcologicalMonitoring.jl

`EcologicalMonitoring.jl` is the Catlab-free statistical monitoring and observation layer of
the `ecorecipes` Julia ecosystem. It implements exact automatic-differentiation
maximum-likelihood estimation, observed Fisher information standard errors, survey-effort
optimisation, power analysis, sequential decision testing, and an exact
`Rational`-preserving observation channel algebra that bridges directly to
`FiniteKernels.jl`, `DecisionAnalysis.jl`, and `ResilienceCore.jl`.

## Overview of modules

| domain | primary types and functions |
|---|---|
| Occupancy | [`OccupancyData`](@ref), [`fit_occupancy`](@ref), [`fit_false_positive_occupancy`](@ref), [`fit_dynamic_occupancy`](@ref), [`fit_multiscale_occupancy`](@ref) |
| Abundance | [`NMixtureData`](@ref), [`fit_nmixture`](@ref), [`DistanceData`](@ref), [`fit_distance`](@ref), [`fit_removal`](@ref) |
| Capture–recapture & SCR | [`fit_closed_cmr`](@ref), [`CaptureHistoryData`](@ref), [`m_array`](@ref), [`fit_cjs`](@ref), [`fit_pradel`](@ref), [`fit_popan`](@ref), [`SCRData`](@ref), [`fit_scr`](@ref) |
| Integrated population models | [`IntegratedPopulationData`](@ref), [`fit_ipm`](@ref), [`compare_ipm_separate`](@ref), [`simulate_ipm`](@ref) |
| Design & power | [`optimal_occupancy_design`](@ref), [`optimal_edna_design`](@ref), [`baci_power`](@ref), [`trend_power`](@ref), [`sprt_test`](@ref) |
| Observation channels | [`ObservationChannel`](@ref), [`compose_channels`](@ref), [`parallel_channels`](@ref), [`joint_observation_channel`](@ref), [`posterior_belief`](@ref), [`shannon_mutual_information`](@ref) |
| Ecosystem adapters | [`MonitoringDesignProblem`](@ref), [`compare_models`](@ref), [`to_finite_kernel`](@ref), [`to_experiment`](@ref), [`monitoring_study_design`](@ref) |

## Quick start

```jldoctest
julia> using EcologicalMonitoring

julia> ch = occupancy_channel(3 // 4, 2);

julia> eltype(ch)
Rational{Int64}

julia> marginal_observations([1 // 2, 1 // 2], ch)
3-element Vector{Rational{Int64}}:
 17//32
  3//16
  9//32

julia> posterior_belief([1 // 2, 1 // 2], ch, :d0)
2-element Vector{Rational{Int64}}:
 16//17
  1//17
```

## Design conventions

- **Exact AD gradients and Hessians**: every log-likelihood is written generically over
  `Real` using `LogExpFunctions` for overflow-free log-space evaluation, differentiated
  exactly by `ForwardDiff`, and inverted with explicit rank-deficiency detection for
  confounded terminal parameters (such as `φ_{T-1} p_T` in `phi(t)p(t)` CJS models).
- **Exact rational observation algebra**: [`ObservationChannel`](@ref) stores a
  column-stochastic matrix `L[y, θ] = P(y | θ)` and preserves exact `Rational` arithmetic
  through composition, tensor products, Bayesian inversion, and conversion to
  `FiniteKernels.FiniteKernel` and `DecisionAnalysis.Experiment`.
- **Reproducible stochasticity**: every simulator and Monte Carlo routine accepts an
  explicit `Random.AbstractRNG` or seeds a `Random.Xoshiro`.
- **Strictly Catlab-free core (ADR 0009)**: zero dependency on `Catlab`, `GATlab`, or
  `ACSets`; see the [Category-theoretic blueprint](categorical.md) for how a companion
  `CategoricalEcologicalMonitoring.jl` lifts these exact structures into Markov categories
  and undirected wiring diagrams.
