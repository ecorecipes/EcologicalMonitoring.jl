# Internal numerical utilities, AD-safe MLE solver, Gauss-Legendre quadrature,
# information criteria, and model-comparison table.

"""
    AbstractMonitoringFit

Abstract supertype for all fitted statistical monitoring models in `EcologicalMonitoring.jl`.
Every concrete subtype implements `StatsAPI.loglikelihood`, `StatsAPI.aic`, `StatsAPI.aicc`,
`StatsAPI.bic`, `StatsAPI.coef`, `StatsAPI.vcov`, `StatsAPI.stderror`, `StatsAPI.dof`,
`StatsAPI.nobs`, `StatsAPI.confint`, `Tables.jl` row access, and
`EcologicalInterfaces.parameter_draws` / `EcologicalInterfaces.draw_weights`.
"""
abstract type AbstractMonitoringFit end

# Safe log utilities that preserve ForwardDiff Dual types.
@inline function _xlogy(x::Real, y::Real)
    T = promote_type(typeof(x), typeof(y))
    return iszero(x) ? zero(T) : T(x) * log(T(y))
end

@inline _log_logistic(η::Real) = -log1pexp(-η)
@inline _log1m_logistic(η::Real) = -log1pexp(η)

@inline function _clamp_prob(p::Float64, eps::Float64 = 1.0e-6)
    return clamp(p, eps, 1.0 - eps)
end

# Functor wrappers avoid closure boxing (`Core.Box`).
struct _GradFunctor{F}
    f::F
end
function (gf::_GradFunctor)(G::AbstractVector, x::AbstractVector)
    ForwardDiff.gradient!(G, gf.f, x)
    return G
end

struct _IndexTransform{F}
    f::F
    idx::Int
end
(t::_IndexTransform)(θ::AbstractVector) = t.f(θ)[t.idx]

struct _ScalarTransform{F}
    f::F
end
(t::_ScalarTransform)(θ::AbstractVector) = t.f(θ)

# Information criteria.
_aic(loglik::Real, k::Integer) = -2.0 * Float64(loglik) + 2.0 * k

function _aicc(loglik::Real, k::Integer, n::Integer)
    a = _aic(loglik, k)
    return n > k + 1 ? a + 2.0 * k * (k + 1) / (n - k - 1) : Inf
end

function _bic(loglik::Real, k::Integer, n::Integer)
    return -2.0 * Float64(loglik) + k * log(max(Float64(n), 1.0))
end

# Observed Fisher information inversion with rank-deficiency detection.
function _observed_vcov(H::AbstractMatrix{<:Real}; rtol::Float64 = 1.0e-7)
    d = size(H, 1)
    d == 0 && return Matrix{Float64}(undef, 0, 0), Float64[], 0, Bool[]
    Hsym = Symmetric(0.5 .* (Matrix{Float64}(H) .+ Matrix{Float64}(H)'))
    if !all(isfinite, Hsym)
        return fill(NaN, d, d), fill(NaN, d), d, fill(false, d)
    end
    F = eigen(Hsym)
    λ = F.values
    U = F.vectors
    λmax = maximum(abs, λ; init = 0.0)
    tol = max(1.0e-9, rtol * max(λmax, 1.0))
    keep = λ .> tol
    rank_def = count(!, keep)
    inv_λ = [keep[i] ? 1.0 / λ[i] : 0.0 for i in 1:d]
    V = U * Diagonal(inv_λ) * U'
    V = 0.5 .* (V .+ V')
    identifiable = Vector{Bool}(undef, d)
    se = Vector{Float64}(undef, d)
    for j in 1:d
        null_weight = 0.0
        for i in 1:d
            keep[i] || (null_weight += U[j, i]^2)
        end
        identifiable[j] = null_weight <= 1.0e-4 && V[j, j] >= 0.0
        se[j] = identifiable[j] ? sqrt(max(V[j, j], 0.0)) : NaN
    end
    return V, se, rank_def, identifiable
end

# Exact ForwardDiff delta-method standard error for a scalar function g(θ).
function _delta_se(g, θ::AbstractVector{Float64}, V::AbstractMatrix{Float64})
    all(isfinite, V) || return NaN
    grad = ForwardDiff.gradient(g, θ)
    all(isfinite, grad) || return NaN
    var = dot(grad, V * grad)
    return var >= -1.0e-12 ? sqrt(max(var, 0.0)) : NaN
end

# Exact ForwardDiff delta-method standard errors for a vector-valued function g(θ).
function _delta_se_vec(g, θ::AbstractVector{Float64}, V::AbstractMatrix{Float64})
    y = g(θ)
    m = length(y)
    all(isfinite, V) || return fill(NaN, m)
    J = ForwardDiff.jacobian(g, θ)
    all(isfinite, J) || return fill(NaN, m)
    out = Vector{Float64}(undef, m)
    for i in 1:m
        gi = vec(J[i, :])
        v = dot(gi, V * gi)
        out[i] = v >= -1.0e-12 ? sqrt(max(v, 0.0)) : NaN
    end
    return out
end

# Unified AD-backed BFGS MLE routine with optional multi-start.
function _optimize_mle(
        nll, x0::AbstractVector{<:Real};
        model::Symbol = :model,
        restarts::AbstractVector{<:AbstractVector{<:Real}} = Vector{Float64}[],
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-8,
        throw_on_failure::Bool = false
    )
    starts = Vector{Vector{Float64}}()
    push!(starts, collect(Float64, x0))
    for s in restarts
        push!(starts, collect(Float64, s))
    end
    gf = _GradFunctor(nll)
    opts = Optim.Options(;
        iterations = Int(maxiter), g_tol = Float64(g_tol),
        allow_f_increases = true
    )
    best_x = copy(starts[1])
    best_f = Inf
    best_conv = false
    best_iter = 0
    best_gnorm = Inf
    for s in starts
        f0 = try
            Float64(nll(s))
        catch
            Inf
        end
        isfinite(f0) || continue
        res = try
            Optim.optimize(nll, gf, s, Optim.BFGS(), opts)
        catch
            try
                Optim.optimize(
                    nll, s, Optim.NelderMead(),
                    Optim.Options(; iterations = Int(maxiter))
                )
            catch
                nothing
            end
        end
        res === nothing && continue
        fx = Optim.minimum(res)
        xhat = Optim.minimizer(res)
        if isfinite(fx) && fx < best_f
            best_f = Float64(fx)
            best_x = collect(Float64, xhat)
            best_conv = Optim.converged(res)
            best_iter = Optim.iterations(res)
            g = ForwardDiff.gradient(nll, best_x)
            best_gnorm = all(isfinite, g) ? norm(g, Inf) : Inf
        end
    end
    if !isfinite(best_f)
        throw(
            ConvergenceError(
                model, best_iter, best_gnorm,
                "objective did not reach a finite value from any starting point"
            )
        )
    end
    # Polish with BFGS if Nelder-Mead won or gradient norm is still slightly above tolerance.
    if best_gnorm > 1.0e-6
        res2 = try
            Optim.optimize(nll, gf, best_x, Optim.BFGS(), opts)
        catch
            nothing
        end
        if res2 !== nothing && isfinite(Optim.minimum(res2)) &&
                Optim.minimum(res2) <= best_f + 1.0e-10
            best_f = Float64(Optim.minimum(res2))
            best_x = collect(Float64, Optim.minimizer(res2))
            best_conv = Optim.converged(res2)
            best_iter += Optim.iterations(res2)
            g = ForwardDiff.gradient(nll, best_x)
            best_gnorm = all(isfinite, g) ? norm(g, Inf) : Inf
        end
    end
    if throw_on_failure && !(best_conv || best_gnorm <= 1.0e-5)
        throw(
            ConvergenceError(
                model, best_iter, best_gnorm,
                "BFGS did not converge within $maxiter iterations"
            )
        )
    end
    H = ForwardDiff.hessian(nll, best_x)
    V, se, rank_def, identifiable = _observed_vcov(H)
    return (;
        coef = best_x, loglik = -best_f, vcov = V, se, rank_deficiency = rank_def,
        identifiable, converged = best_conv || best_gnorm <= 1.0e-5,
        iterations = best_iter, gradient_norm = best_gnorm,
    )
end

# Exact n-point Gauss-Legendre quadrature on [-1, 1] via Golub-Welsch tridiagonal eigen.
function _gauss_legendre(n::Integer)
    n >= 1 || throw(ArgumentError("quadrature order n must be >= 1, got $n"))
    n == 1 && return [0.0], [2.0]
    k = collect(1:(n - 1))
    off = k ./ sqrt.(4.0 .* k .^ 2 .- 1.0)
    T = SymTridiagonal(zeros(Float64, n), off)
    F = eigen(T)
    nodes = F.values
    weights = 2.0 .* (F.vectors[1, :] .^ 2)
    return nodes, weights
end

# Draw from a symmetric possibly-PSD multivariate normal via eigendecomposition.
function _mvnormal_draws(
        rng::AbstractRNG, μ::AbstractVector{Float64},
        V::AbstractMatrix{Float64}, n_draws::Integer
    )
    d = length(μ)
    out = Matrix{Float64}(undef, d, n_draws)
    if !all(isfinite, V)
        for j in 1:n_draws
            out[:, j] .= μ
        end
        return out
    end
    F = eigen(Symmetric(0.5 .* (V .+ V')))
    s = sqrt.(max.(F.values, 0.0))
    L = F.vectors * Diagonal(s)
    Z = randn(rng, d, n_draws)
    mul!(out, L, Z)
    for j in 1:n_draws, i in 1:d
        out[i, j] += μ[i]
    end
    return out
end

# Design-matrix builders for CMR / occupancy specifications.
function _build_design_matrix(
        spec, n_rows::Int, prefix::Symbol;
        allow_time::Bool = true
    )
    if spec === :constant
        return ones(Float64, n_rows, 1), [Symbol(prefix, :_intercept)]
    elseif spec === :time
        allow_time ||
            throw(ArgumentError(":time specification is not supported for $prefix"))
        X = Matrix{Float64}(I, n_rows, n_rows)
        return X, [Symbol(prefix, :_, i) for i in 1:n_rows]
    elseif spec isa AbstractVector{<:Real}
        length(spec) == n_rows ||
            throw(DimensionMismatch("covariate vector for $prefix must have length $n_rows, got $(length(spec))"))
        x = collect(Float64, spec)
        all(isfinite, x) ||
            throw(MonitoringDomainError(prefix, x, "covariate entries must be finite"))
        X = hcat(ones(Float64, n_rows), x)
        return X, [Symbol(prefix, :_intercept), Symbol(prefix, :_cov)]
    elseif spec isa AbstractMatrix{<:Real}
        size(spec, 1) == n_rows ||
            throw(DimensionMismatch("design matrix for $prefix must have $n_rows rows, got $(size(spec, 1))"))
        X = Matrix{Float64}(spec)
        all(isfinite, X) ||
            throw(MonitoringDomainError(prefix, X, "design matrix entries must be finite"))
        return X, [Symbol(prefix, :_, j) for j in 1:size(X, 2)]
    else
        throw(
            ArgumentError(
                "unsupported design specification for $prefix: $(repr(spec)); " *
                    "expected :constant, :time, a covariate vector, or a design matrix"
            )
        )
    end
end

# StatsAPI methods for all fitted monitoring models.
StatsAPI.loglikelihood(m::AbstractMonitoringFit) = m.loglik
StatsAPI.dof(m::AbstractMonitoringFit) = m.n_params
StatsAPI.nobs(m::AbstractMonitoringFit) = m.n_obs
StatsAPI.aic(m::AbstractMonitoringFit) = m.aic
StatsAPI.aicc(m::AbstractMonitoringFit) = m.aicc
StatsAPI.bic(m::AbstractMonitoringFit) = _bic(m.loglik, m.n_params, m.n_obs)
StatsAPI.coef(m::AbstractMonitoringFit) = copy(m.coef)
StatsAPI.vcov(m::AbstractMonitoringFit) = copy(m.vcov)
StatsAPI.stderror(m::AbstractMonitoringFit) = copy(m.se)

function StatsAPI.confint(m::AbstractMonitoringFit; level::Real = 0.95)
    (0 < level < 1) ||
        throw(MonitoringDomainError(:level, level, "confidence level must lie in (0, 1)"))
    z = quantile(Normal(), 0.5 + level / 2)
    lo = m.coef .- z .* m.se
    hi = m.coef .+ z .* m.se
    return hcat(lo, hi)
end

"""
    ModelComparisonTable

Immutable AICc model-selection table produced by [`compare_models`](@ref), sorted in
ascending order of AICc (or AIC when `criterion = :aic`). Supports `Tables.jl` row access.
"""
struct ModelComparisonTable
    names::Vector{Symbol}
    loglik::Vector{Float64}
    k::Vector{Int}
    n_obs::Vector{Int}
    aic::Vector{Float64}
    aicc::Vector{Float64}
    bic::Vector{Float64}
    delta::Vector{Float64}
    weight::Vector{Float64}
    criterion::Symbol
end

"""
    compare_models(models; criterion = :aicc) -> ModelComparisonTable

Build an information-theoretic model-selection table (Burnham & Anderson 2002) from a
collection of `name => fit` pairs or a `NamedTuple` of [`AbstractMonitoringFit`](@ref)
objects. Models are ranked by `criterion` (`:aicc` default, or `:aic`), reporting
log-likelihood, estimable parameter count `k`, `AIC`, `AICc`, `BIC`, `Δ`, and Akaike
weights `w_i = exp(-Δ_i / 2) / Σ_j exp(-Δ_j / 2)`.
"""
function compare_models(models; criterion::Symbol = :aicc)
    criterion in (:aicc, :aic) ||
        throw(ArgumentError("criterion must be :aicc or :aic, got :$criterion"))
    items = models isa NamedTuple ? [k => v for (k, v) in pairs(models)] :
        [Symbol(first(p)) => last(p) for p in models]
    isempty(items) && throw(ArgumentError("provide at least one fitted model"))
    nms = Symbol[first(p) for p in items]
    fits = AbstractMonitoringFit[last(p) for p in items]
    lls = Float64[StatsAPI.loglikelihood(f) for f in fits]
    ks = Int[StatsAPI.dof(f) for f in fits]
    ns = Int[StatsAPI.nobs(f) for f in fits]
    aics = Float64[StatsAPI.aic(f) for f in fits]
    aiccs = Float64[StatsAPI.aicc(f) for f in fits]
    bics = Float64[StatsAPI.bic(f) for f in fits]
    scores = criterion === :aicc ? aiccs : aics
    ord = sortperm(scores)
    scores_s = scores[ord]
    best = minimum(scores_s)
    deltas = scores_s .- best
    raw_w = exp.(-0.5 .* deltas)
    w = raw_w ./ sum(raw_w)
    return ModelComparisonTable(
        nms[ord], lls[ord], ks[ord], ns[ord], aics[ord],
        aiccs[ord], bics[ord], deltas, w, criterion
    )
end
