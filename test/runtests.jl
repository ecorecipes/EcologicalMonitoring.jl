using Test
using EcologicalMonitoring
using EcologicalInterfaces: EcologicalInterfaces, apply_action, draw_weights,
                            no_intervention, outcome, parameter_draws, simulate,
                            with_parameters
using JSON: JSON
using Random: Xoshiro
using Statistics: mean, std
using StatsAPI: StatsAPI, aic, aicc, bic, coef, confint, dof, loglikelihood, nobs, stderror,
                vcov
using Tables: Tables

@testset "EcologicalMonitoring" begin
    # Run error & missing-extension checks BEFORE loading weak dependencies!
    include("test_errors.jl")
    include("test_occupancy.jl")
    include("test_abundance.jl")
    include("test_cmr.jl")
    include("test_ipm.jl")
    include("test_design.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
end
