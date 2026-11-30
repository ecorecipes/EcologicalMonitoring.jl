"""
    EcologicalMonitoring

Statistical ecological monitoring, imperfect-detection inference, Integrated Population
Models (IPMs), survey design, and Catlab-free observation channel algebra for the
`ecorecipes` ecosystem (ADR 0009).

Provides:
- **Occupancy models**: single-season site occupancy with covariates (MacKenzie et al.
  2002), false-positive occupancy with optional confirmed detections (Royle & Link 2006;
  Miller et al. 2011), dynamic multi-season occupancy via scaled HMM forward recursion
  (MacKenzie et al. 2003), and multiscale 3-level eDNA occupancy (Nichols et al. 2008;
  Dorazio & Erickson 2018).
- **Abundance models**: Royle (2004) N-mixture models (`:poisson`, `:negbin`, `:zip`) with
  explicit truncation tail-mass diagnostics and empirical Bayes abundances; Buckland et al.
  (2001) line- and point-transect distance sampling (`:half_normal`, `:hazard_rate`,
  `:uniform_cosine`) via exact Gauss–Legendre quadrature and Horvitz–Thompson variance; and
  Zippin / Farnsworth removal sampling.
- **Capture–mark–recapture (CMR)**: Otis et al. (1978) closed models (`:M0`, `:Mt`, `:Mb`)
  with profile-likelihood intervals, Lebreton et al. (1992) Cormack–Jolly–Seber m-array
  models with goodness-of-fit diagnostics, Pradel (1996) temporal-symmetry recruitment and
  growth rate, Schwarz & Arnason (1996) POPAN super-population models, and 2D Spatial
  Capture–Recapture (Efford 2004; Royle et al. 2014).
- **Integrated Population Models (IPM)**: Besbeas et al. (2002) / Schaub & Kéry (2021)
  joint likelihood fusing population counts, adult/juvenile CMR m-arrays, and brood
  productivity counts.
- **Survey design & Observation Channel Algebra**: MacKenzie & Royle (2005) optimal effort
  allocation, 3-level eDNA Fisher-information allocation, BACI & trend power analysis, Wald
  SPRT, and exact `Rational`-preserving [`ObservationChannel`](@ref) sequential/parallel
  composition and Bayesian inversion.
- **Ecosystem bridges**: `EcologicalInterfaces` adapter verbs, plus optional weak-dependency
  extensions for `FiniteKernels.jl`, `DecisionAnalysis.jl`, and `ResilienceCore.jl`.

Strictly Catlab-free core (ADR 0009).
"""
module EcologicalMonitoring

using Distributions: Binomial, Chisq, NegativeBinomial, NoncentralT, Normal, Poisson, TDist,
                     ccdf, cdf, quantile
using EcologicalInterfaces: EcologicalInterfaces, NoIntervention, apply_action,
                            draw_weights, no_intervention, outcome, parameter_draws,
                            simulate, with_parameters
using ForwardDiff: ForwardDiff
using LinearAlgebra: Diagonal, I, Symmetric, SymTridiagonal, dot, eigen, mul!, norm
using LogExpFunctions: log1mexp, log1pexp, logaddexp, logistic, logit, logsumexp
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro
using SpecialFunctions: loggamma
using Statistics: mean, var
using StatsAPI: StatsAPI
using Tables: Tables

# Errors
export EcologicalMonitoringError, MonitoringDomainError, ConvergenceError, DesignError,
       MissingMonitoringExtensionError

# Base fitted-model abstraction & model selection
export AbstractMonitoringFit, ModelComparisonTable, compare_models

# Occupancy
export OccupancyData, OccupancyModel, occupancy_loglikelihood, fit_occupancy,
       conditional_occupancy, simulate_occupancy
export FalsePositiveOccupancyData, FalsePositiveOccupancyModel,
       fit_false_positive_occupancy, simulate_false_positive_occupancy
export DynamicOccupancyData, DynamicOccupancyModel, fit_dynamic_occupancy,
       simulate_dynamic_occupancy
export MultiscaleOccupancyData, MultiscaleOccupancyModel, fit_multiscale_occupancy,
       simulate_multiscale_occupancy

# Abundance
export NMixtureData, NMixtureModel, fit_nmixture, simulate_nmixture
export DistanceData, DistanceModel, detection_probability, fit_distance, simulate_distance
export RemovalModel, fit_removal, simulate_removal

# Capture–mark–recapture & SCR
export ClosedCMRModel, fit_closed_cmr
export MArray, CaptureHistoryData, m_array, cjs_loglikelihood, CJSModel, fit_cjs,
       simulate_cjs
export PradelModel, fit_pradel
export POPANModel, fit_popan
export SCRData, SCRModel, make_scr_mask, fit_scr, simulate_scr

# Integrated Population Models
export IntegratedPopulationData, IntegratedPopulationModel, fit_ipm, compare_ipm_separate,
       simulate_ipm

# Survey design, power analysis, SPRT, and Observation Channel Algebra
export optimal_occupancy_design, optimal_edna_design
export baci_power, trend_power
export sprt_thresholds, sprt_test
export ObservationChannel, identity_channel, compose_channels, parallel_channels,
       joint_observation_channel, marginal_observations, posterior_belief,
       shannon_mutual_information
export occupancy_channel, edna_availability_channel, edna_pcr_channel,
       multiscale_edna_channel, nmixture_channel, cmr_detection_channel

# Ecosystem adapter & weak-dependency extension hooks
export MonitoringDesignProblem
export to_finite_kernel, from_finite_kernel, to_experiment, monitoring_study_design

include("errors.jl")
include("utils.jl")
include("occupancy.jl")
include("abundance.jl")
include("cmr.jl")
include("ipm.jl")
include("design.jl")
include("interfaces.jl")

end # module EcologicalMonitoring
