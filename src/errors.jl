# Typed exception hierarchy for EcologicalMonitoring.

"""
    EcologicalMonitoringError <: Exception

Abstract root exception type for all domain, convergence, design, and extension errors
raised by `EcologicalMonitoring.jl`.
"""
abstract type EcologicalMonitoringError <: Exception end

"""
    MonitoringDomainError(parameter, value, detail)

Thrown when a parameter, probability, count, distance, or observation alphabet lies outside
the valid domain of a monitoring model or [`ObservationChannel`](@ref).
"""
struct MonitoringDomainError <: EcologicalMonitoringError
    parameter::Symbol
    value::Any
    detail::String
    function MonitoringDomainError(parameter::Symbol, value, detail::AbstractString)
        return new(parameter, value, String(detail))
    end
end

function Base.showerror(io::IO, e::MonitoringDomainError)
    print(io, "MonitoringDomainError(", e.parameter, " = ", repr(e.value), "): ", e.detail)
    return nothing
end

"""
    ConvergenceError(model, iterations, gradient_norm, detail)

Thrown when maximum-likelihood optimisation fails to converge to a finite stationary point.
"""
struct ConvergenceError <: EcologicalMonitoringError
    model::Symbol
    iterations::Int
    gradient_norm::Float64
    detail::String
    function ConvergenceError(
            model::Symbol, iterations::Integer, gradient_norm::Real,
            detail::AbstractString
        )
        return new(model, Int(iterations), Float64(gradient_norm), String(detail))
    end
end

function Base.showerror(io::IO, e::ConvergenceError)
    print(
        io, "ConvergenceError(", e.model, ", iterations=", e.iterations,
        ", gradient_norm=", round(e.gradient_norm; sigdigits = 4), "): ", e.detail
    )
    return nothing
end

"""
    DesignError(design, detail)

Thrown when a survey design, effort allocation, power analysis, or sequential test cannot be
evaluated under the supplied constraints (for example, an infeasible budget or insufficient
degrees of freedom).
"""
struct DesignError <: EcologicalMonitoringError
    design::Symbol
    detail::String
    function DesignError(design::Symbol, detail::AbstractString)
        return new(design, String(detail))
    end
end

function Base.showerror(io::IO, e::DesignError)
    print(io, "DesignError(", e.design, "): ", e.detail)
    return nothing
end

"""
    MissingMonitoringExtensionError(operation, package, detail)

Thrown when an optional ecosystem bridge (`FiniteKernels`, `DecisionAnalysis`, or
`ResilienceCore`) is invoked before the corresponding package has been loaded.
"""
struct MissingMonitoringExtensionError <: EcologicalMonitoringError
    operation::Symbol
    package::Symbol
    detail::String
    function MissingMonitoringExtensionError(
            operation::Symbol, package::Symbol,
            detail::AbstractString = ""
        )
        msg = isempty(detail) ?
            "load `$package` (`using $package`) before calling `$operation`" :
            String(detail)
        return new(operation, package, msg)
    end
end

function Base.showerror(io::IO, e::MissingMonitoringExtensionError)
    print(
        io, "MissingMonitoringExtensionError(", e.operation, " requires ", e.package,
        "): ", e.detail
    )
    return nothing
end
