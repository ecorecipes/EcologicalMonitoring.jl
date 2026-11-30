# Occupancy models:
#   1. Single-season site occupancy with covariates (MacKenzie et al. 2002)
#   2. False-positive occupancy with optional confirmed detections (Royle & Link 2006; Miller et al. 2011)
#   3. Dynamic multi-season occupancy via scaled HMM forward recursion (MacKenzie et al. 2003)
#   4. Multiscale 3-level eDNA occupancy (Nichols et al. 2008; Dorazio & Erickson 2018)

# ==============================================================================
# 1. Single-season occupancy (MacKenzie et al. 2002)
# ==============================================================================

"""
    OccupancyData(detections; site_covariates=nothing, obs_covariates=nothing,
                  site_cov_names=nothing, obs_cov_names=nothing, intercept=true)

Immutable container for single-season site occupancy detection/non-detection data
(MacKenzie et al. 2002, *Ecology* 83:2248–2255).

- `detections`: `S × K` matrix of `0`, `1`, or `missing` (unsurveyed visit).
- `site_covariates`: optional `S × p_ψ` matrix (or length-`S` vector) of site-level
  occupancy covariates; an intercept column is prepended when `intercept = true`.
- `obs_covariates`: optional `S × K × p_p` array (or `S × K` matrix) of site-by-visit
  detection covariates; an intercept slice is prepended when `intercept = true`.
"""
struct OccupancyData
    detections::Matrix{Union{Missing,Int}}
    site_covariates::Matrix{Float64}
    obs_covariates::Array{Float64,3}
    site_cov_names::Vector{Symbol}
    obs_cov_names::Vector{Symbol}
end

function _validate_binary_matrix(Y::AbstractMatrix, allow_two::Bool=false)
    S, K = size(Y)
    (S >= 1 && K >= 1) ||
        throw(MonitoringDomainError(:detections, size(Y),
                                    "detection matrix must have at least 1 site and 1 visit"))
    out = Matrix{Union{Missing,Int}}(undef, S, K)
    allowed = allow_two ? (0, 1, 2) : (0, 1)
    for j in 1:K, i in 1:S
        v = Y[i, j]
        if v === missing
            out[i, j] = missing
        elseif v isa Bool
            out[i, j] = v ? 1 : 0
        elseif v isa Integer && v in allowed
            out[i, j] = Int(v)
        else
            throw(MonitoringDomainError(:detections, v,
                                        "entries must be in $allowed or missing"))
        end
    end
    return out
end

function _prep_site_covariates(S::Int, cov, names, intercept::Bool, prefix::Symbol)
    if cov === nothing
        return ones(Float64, S, 1), [Symbol(prefix, :_intercept)]
    end
    M = cov isa AbstractVector ? reshape(collect(Float64, cov), S, 1) : Matrix{Float64}(cov)
    size(M, 1) == S ||
        throw(DimensionMismatch("site covariates must have $S rows, got $(size(M, 1))"))
    all(isfinite, M) ||
        throw(MonitoringDomainError(:site_covariates, M, "covariates must be finite"))
    raw_names = names === nothing ?
                [Symbol(prefix, :_x, j) for j in 1:size(M, 2)] :
                collect(Symbol, names)
    length(raw_names) == size(M, 2) ||
        throw(DimensionMismatch("expected $(size(M, 2)) site covariate names"))
    if intercept
        return hcat(ones(Float64, S), M), vcat(Symbol(prefix, :_intercept), raw_names)
    end
    return M, raw_names
end

function _prep_obs_covariates(S::Int, K::Int, cov, names, intercept::Bool, prefix::Symbol)
    if cov === nothing
        return ones(Float64, S, K, 1), [Symbol(prefix, :_intercept)]
    end
    A = if cov isa AbstractMatrix
        size(cov) == (S, K) ||
            throw(DimensionMismatch("obs covariates matrix must be $(S)×$(K), got $(size(cov))"))
        reshape(Matrix{Float64}(cov), S, K, 1)
    elseif cov isa AbstractArray{<:Real,3}
        size(cov, 1) == S && size(cov, 2) == K ||
            throw(DimensionMismatch("obs covariates must have leading dimensions $(S)×$(K), got $(size(cov))"))
        Array{Float64,3}(cov)
    else
        throw(ArgumentError("obs_covariates must be nothing, an S×K matrix, or an S×K×p array"))
    end
    all(isfinite, A) ||
        throw(MonitoringDomainError(:obs_covariates, A, "covariates must be finite"))
    p_obs = size(A, 3)
    raw_names = names === nothing ?
                [Symbol(prefix, :_x, j) for j in 1:p_obs] :
                collect(Symbol, names)
    length(raw_names) == p_obs ||
        throw(DimensionMismatch("expected $p_obs observation covariate names"))
    if intercept
        full = Array{Float64,3}(undef, S, K, p_obs + 1)
        full[:, :, 1] .= 1.0
        full[:, :, 2:(p_obs + 1)] .= A
        return full, vcat(Symbol(prefix, :_intercept), raw_names)
    end
    return A, raw_names
end

function OccupancyData(detections::AbstractMatrix;
                       site_covariates=nothing,
                       obs_covariates=nothing,
                       site_cov_names=nothing,
                       obs_cov_names=nothing,
                       intercept::Bool=true)
    Y = _validate_binary_matrix(detections, false)
    S, K = size(Y)
    Xψ, nψ = _prep_site_covariates(S, site_covariates, site_cov_names, intercept, :psi)
    Xp, np = _prep_obs_covariates(S, K, obs_covariates, obs_cov_names, intercept, :p)
    return OccupancyData(Y, Xψ, Xp, nψ, np)
end

"""
    OccupancyModel <: AbstractMonitoringFit

Fitted single-season site occupancy model (MacKenzie et al. 2002). Key fields:
`coef` (logit-scale `[β_ψ; β_p]`), `vcov`, `se`, `param_names`, `psi_hat`, `psi_se`,
`p_hat`, `p_se`, `conditional_occupancy` (`Pr(Z_i = 1 | y_i)`), `naive_occupancy`,
`mean_psi`, `mean_psi_se`, `mean_p`, `mean_p_se`, `loglik`, `n_params`, `n_obs`,
`aic`, `aicc`, `converged`, `iterations`, `gradient_norm`, and `rank_deficiency`.
"""
struct OccupancyModel <: AbstractMonitoringFit
    data::OccupancyData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    psi_hat::Vector{Float64}
    psi_se::Vector{Float64}
    p_hat::Matrix{Float64}
    p_se::Matrix{Float64}
    conditional_occupancy::Vector{Float64}
    naive_occupancy::Float64
    mean_psi::Float64
    mean_psi_se::Float64
    mean_p::Float64
    mean_p_se::Float64
    loglik::Float64
    n_params::Int
    n_obs::Int
    aic::Float64
    aicc::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64
    rank_deficiency::Int
end

"""
    occupancy_loglikelihood(data::OccupancyData, θ::AbstractVector) -> Real

Exact AD-safe log-likelihood of the MacKenzie et al. (2002) single-season occupancy model
at logit-scale parameter vector `θ = [β_ψ; β_p]`.
"""
function occupancy_loglikelihood(data::OccupancyData, θ::AbstractVector{T}) where {T<:Real}
    Y = data.detections
    Xψ = data.site_covariates
    Xp = data.obs_covariates
    S, K = size(Y)
    nψ = size(Xψ, 2)
    np = size(Xp, 3)
    length(θ) == nψ + np ||
        throw(DimensionMismatch("expected $(nψ + np) parameters, got $(length(θ))"))
    R = promote_type(T, Float64)
    ll = zero(R)
    for i in 1:S
        ηψ = zero(R)
        for c in 1:nψ
            ηψ += Xψ[i, c] * θ[c]
        end
        log_ψ = _log_logistic(ηψ)
        log_1mψ = _log1m_logistic(ηψ)
        detected = false
        lp = zero(R)
        any_obs = false
        for j in 1:K
            yij = Y[i, j]
            yij === missing && continue
            any_obs = true
            ηp = zero(R)
            for c in 1:np
                ηp += Xp[i, j, c] * θ[nψ + c]
            end
            if yij == 1
                detected = true
                lp += _log_logistic(ηp)
            else
                lp += _log1m_logistic(ηp)
            end
        end
        any_obs || continue
        if detected
            ll += log_ψ + lp
        else
            ll += logaddexp(log_ψ + lp, log_1mψ)
        end
    end
    return ll
end

struct _OccNLL
    data::OccupancyData
end
(f::_OccNLL)(θ::AbstractVector) = -occupancy_loglikelihood(f.data, θ)

struct _OccPsiVec
    Xψ::Matrix{Float64}
    nψ::Int
end
(f::_OccPsiVec)(θ::AbstractVector) = logistic.(f.Xψ * θ[1:f.nψ])

struct _OccMeanPsi
    Xψ::Matrix{Float64}
    nψ::Int
end
(f::_OccMeanPsi)(θ::AbstractVector) = mean(logistic.(f.Xψ * θ[1:f.nψ]))

struct _OccPVec
    Xp::Array{Float64,3}
    nψ::Int
    np::Int
end
function (f::_OccPVec)(θ::AbstractVector{T}) where {T<:Real}
    S, K, _ = size(f.Xp)
    R = promote_type(T, Float64)
    out = Vector{R}(undef, S * K)
    idx = 0
    for j in 1:K, i in 1:S
        idx += 1
        η = zero(R)
        for c in 1:f.np
            η += f.Xp[i, j, c] * θ[f.nψ + c]
        end
        out[idx] = logistic(η)
    end
    return out
end

struct _OccMeanP
    Xp::Array{Float64,3}
    nψ::Int
    np::Int
end
function (f::_OccMeanP)(θ::AbstractVector)
    return mean(_OccPVec(f.Xp, f.nψ, f.np)(θ))
end

"""
    fit_occupancy(data::OccupancyData; init=nothing, maxiter=1000, g_tol=1e-8) -> OccupancyModel
    fit_occupancy(detections::AbstractMatrix; kwargs...) -> OccupancyModel

Fit the MacKenzie et al. (2002) single-season site occupancy model by maximum likelihood
using exact `ForwardDiff` gradients and observed Fisher information.
"""
function fit_occupancy(data::OccupancyData;
                       init::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       maxiter::Integer=1000,
                       g_tol::Real=1e-8)
    Y = data.detections
    S, K = size(Y)
    nψ = size(data.site_covariates, 2)
    np = size(data.obs_covariates, 3)
    d = nψ + np
    n_det_sites = count(i -> any(==(1), skipmissing(view(Y, i, :))), 1:S)
    naive = n_det_sites / S
    x0 = if init === nothing
        v = zeros(Float64, d)
        v[1] = logit(_clamp_prob(min(0.95, max(0.05, naive * 1.25))))
        v[nψ + 1] = 0.0
        v
    else
        length(init) == d ||
            throw(DimensionMismatch("init must have length $d, got $(length(init))"))
        collect(Float64, init)
    end
    alt = zeros(Float64, d)
    alt[1] = logit(_clamp_prob(naive, 0.05))
    alt[nψ + 1] = logit(0.3)
    fit = _optimize_mle(_OccNLL(data), x0; model=:OccupancyModel, restarts=[alt],
                        maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    psi_fn = _OccPsiVec(data.site_covariates, nψ)
    psi_hat = psi_fn(θ)
    psi_se = _delta_se_vec(psi_fn, θ, V)
    p_fn = _OccPVec(data.obs_covariates, nψ, np)
    p_hat = reshape(p_fn(θ), S, K)
    p_se = reshape(_delta_se_vec(p_fn, θ, V), S, K)
    mean_psi = mean(psi_hat)
    mean_psi_se = _delta_se(_OccMeanPsi(data.site_covariates, nψ), θ, V)
    mean_p = mean(p_hat)
    mean_p_se = _delta_se(_OccMeanP(data.obs_covariates, nψ, np), θ, V)
    cond = Vector{Float64}(undef, S)
    for i in 1:S
        if any(==(1), skipmissing(view(Y, i, :)))
            cond[i] = 1.0
        else
            prod_miss = 1.0
            for j in 1:K
                Y[i, j] === missing && continue
                prod_miss *= 1.0 - p_hat[i, j]
            end
            num = psi_hat[i] * prod_miss
            cond[i] = num / (num + (1.0 - psi_hat[i]))
        end
    end
    k_est = max(1, d - fit.rank_deficiency)
    pnames = vcat(data.site_cov_names, data.obs_cov_names)
    return OccupancyModel(data, θ, V, fit.se, pnames, psi_hat, psi_se, p_hat, p_se, cond,
                          naive, mean_psi, mean_psi_se, mean_p, mean_p_se, fit.loglik,
                          k_est, S, _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, S),
                          fit.converged, fit.iterations, fit.gradient_norm,
                          fit.rank_deficiency)
end

function fit_occupancy(detections::AbstractMatrix;
                       site_covariates=nothing,
                       obs_covariates=nothing,
                       site_cov_names=nothing,
                       obs_cov_names=nothing,
                       intercept::Bool=true,
                       init=nothing,
                       maxiter::Integer=1000,
                       g_tol::Real=1e-8)
    data = OccupancyData(detections; site_covariates, obs_covariates, site_cov_names,
                         obs_cov_names, intercept)
    return fit_occupancy(data; init, maxiter, g_tol)
end

"""
    conditional_occupancy(fit::OccupancyModel) -> Vector{Float64}

Return the empirical Bayes conditional site occupancy probabilities `Pr(Z_i = 1 | y_i)` for
each site `i = 1, ..., S` (equal to `1.0` wherever the species was detected at least once).
"""
conditional_occupancy(fit::OccupancyModel) = copy(fit.conditional_occupancy)

"""
    simulate_occupancy(rng, S, K, ψ, p; missing_prob=0.0) -> NamedTuple
    simulate_occupancy(S, K, ψ, p; seed=1, missing_prob=0.0) -> NamedTuple

Simulate single-season site occupancy data across `S` sites and `K` visits with occupancy
probability `ψ` (scalar or length-`S` vector) and detection probability `p` (scalar,
length-`S` vector, or `S × K` matrix). Returns `(; data::OccupancyData, z, detections)`.
"""
function simulate_occupancy(rng::AbstractRNG, S::Integer, K::Integer, ψ, p;
                            missing_prob::Real=0.0)
    (S >= 1 && K >= 1) ||
        throw(MonitoringDomainError(:dimensions, (S, K), "S and K must be >= 1"))
    (0 <= missing_prob < 1) ||
        throw(MonitoringDomainError(:missing_prob, missing_prob,
                                    "missing_prob must lie in [0, 1)"))
    z = Vector{Int}(undef, S)
    Y = Matrix{Union{Missing,Int}}(undef, S, K)
    for i in 1:S
        ψi = Float64(ψ isa Real ? ψ : ψ[i])
        (0 <= ψi <= 1) || throw(MonitoringDomainError(:psi, ψi, "ψ must lie in [0, 1]"))
        zi = rand(rng) < ψi ? 1 : 0
        z[i] = zi
        for j in 1:K
            if missing_prob > 0 && rand(rng) < missing_prob
                Y[i, j] = missing
                continue
            end
            pij = Float64(p isa Real ? p : (p isa AbstractMatrix ? p[i, j] : p[i]))
            (0 <= pij <= 1) ||
                throw(MonitoringDomainError(:p, pij, "p must lie in [0, 1]"))
            Y[i, j] = zi == 1 && rand(rng) < pij ? 1 : 0
        end
    end
    return (; data=OccupancyData(Y), z, detections=Y)
end

function simulate_occupancy(S::Integer, K::Integer, ψ, p; seed::Integer=1,
                            missing_prob::Real=0.0)
    return simulate_occupancy(Xoshiro(seed), S, K, ψ, p; missing_prob)
end

# ==============================================================================
# 2. False-positive occupancy (Royle & Link 2006; Miller et al. 2011)
# ==============================================================================

"""
    FalsePositiveOccupancyData(detections)

Detection matrix for false-positive occupancy modelling (Royle & Link 2006, *Ecology*
87:835–841; Miller et al. 2011, *Ecology* 92:1422–1428). Entries are `0` (non-detection),
`1` (uncertain detection, susceptible to false positives), `2` (confirmed certain detection,
optional), or `missing`.
"""
struct FalsePositiveOccupancyData
    detections::Matrix{Union{Missing,Int}}
    has_confirmed::Bool
end

function FalsePositiveOccupancyData(detections::AbstractMatrix)
    Y = _validate_binary_matrix(detections, true)
    has_conf = any(x -> x !== missing && x == 2, Y)
    return FalsePositiveOccupancyData(Y, has_conf)
end

"""
    FalsePositiveOccupancyModel <: AbstractMonitoringFit

Fitted false-positive occupancy model (Royle & Link 2006; Miller et al. 2011) with occupancy
`psi`, true-positive detection `p11`, false-positive detection `p10` (`p10 < p11` enforced
via `p10 = p11 * logistic(η_fp)` to break label-switching symmetry), and optional
confirmation probability `b` when confirmed detections (`2`) are present.
"""
struct FalsePositiveOccupancyModel <: AbstractMonitoringFit
    data::FalsePositiveOccupancyData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    psi::Float64
    psi_se::Float64
    p11::Float64
    p11_se::Float64
    p10::Float64
    p10_se::Float64
    b::Union{Nothing,Float64}
    b_se::Union{Nothing,Float64}
    naive_occupancy::Float64
    loglik::Float64
    n_params::Int
    n_obs::Int
    aic::Float64
    aicc::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64
    rank_deficiency::Int
end

function _fp_unpack(θ::AbstractVector, has_conf::Bool)
    ψ = logistic(θ[1])
    p11 = logistic(θ[2])
    p10 = p11 * logistic(θ[3])
    b = has_conf ? logistic(θ[4]) : zero(ψ)
    return ψ, p11, p10, b
end

function _fp_loglik(data::FalsePositiveOccupancyData, θ::AbstractVector{T}) where {T<:Real}
    Y = data.detections
    S, K = size(Y)
    R = promote_type(T, Float64)
    has_conf = data.has_confirmed
    log_ψ = _log_logistic(θ[1])
    log_1mψ = _log1m_logistic(θ[1])
    p11 = logistic(θ[2])
    p10 = p11 * logistic(θ[3])
    log_p11 = _log_logistic(θ[2])
    log_1mp11 = _log1m_logistic(θ[2])
    log_p10 = log_p11 + _log_logistic(θ[3])
    log_1mp10 = log1p(-p10)
    log_b = has_conf ? _log_logistic(θ[4]) : zero(R)
    log_1mb = has_conf ? _log1m_logistic(θ[4]) : zero(R)
    ll = zero(R)
    for i in 1:S
        n0 = 0
        n1 = 0
        n2 = 0
        for j in 1:K
            v = Y[i, j]
            v === missing && continue
            if v == 0
                n0 += 1
            elseif v == 1
                n1 += 1
            else
                n2 += 1
            end
        end
        (n0 + n1 + n2 == 0) && continue
        if has_conf
            lp_occ = n0 * log_1mp11 + n1 * (log_p11 + log_1mb) + n2 * (log_p11 + log_b)
            if n2 > 0
                ll += log_ψ + lp_occ
            else
                lp_unocc = n0 * log_1mp10 + n1 * log_p10
                ll += logaddexp(log_ψ + lp_occ, log_1mψ + lp_unocc)
            end
        else
            lp_occ = n0 * log_1mp11 + n1 * log_p11
            lp_unocc = n0 * log_1mp10 + n1 * log_p10
            ll += logaddexp(log_ψ + lp_occ, log_1mψ + lp_unocc)
        end
    end
    return ll
end

struct _FPNLL
    data::FalsePositiveOccupancyData
end
(f::_FPNLL)(θ::AbstractVector) = -_fp_loglik(f.data, θ)

struct _FPNatTransform
    has_conf::Bool
end
function (f::_FPNatTransform)(θ::AbstractVector)
    ψ, p11, p10, b = _fp_unpack(θ, f.has_conf)
    return f.has_conf ? [ψ, p11, p10, b] : [ψ, p11, p10]
end

"""
    fit_false_positive_occupancy(data; maxiter=1000, g_tol=1e-8) -> FalsePositiveOccupancyModel

Fit the Royle & Link (2006) false-positive occupancy model (and Miller et al. 2011
confirmed-detection extension when entries of `2` are present) by multi-start maximum
likelihood with `ForwardDiff` gradients and observed Fisher information.
"""
function fit_false_positive_occupancy(data::FalsePositiveOccupancyData;
                                      maxiter::Integer=1000,
                                      g_tol::Real=1e-8)
    Y = data.detections
    S = size(Y, 1)
    has_conf = data.has_confirmed
    naive = count(i -> any(>(0), skipmissing(view(Y, i, :))), 1:S) / S
    starts = if has_conf
        [[logit(_clamp_prob(naive * 0.8, 0.05)), logit(0.6), logit(0.1), logit(0.5)],
         [0.0, logit(0.75), logit(0.05), logit(0.3)],
         [logit(0.3), logit(0.5), logit(0.2), logit(0.7)]]
    else
        [[logit(_clamp_prob(naive * 0.8, 0.05)), logit(0.6), logit(0.1)],
         [0.0, logit(0.75), logit(0.05)],
         [logit(0.3), logit(0.5), logit(0.2)]]
    end
    fit = _optimize_mle(_FPNLL(data), starts[1]; model=:FalsePositiveOccupancyModel,
                        restarts=starts[2:end], maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _FPNatTransform(has_conf)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    d = length(θ)
    k_est = max(1, d - fit.rank_deficiency)
    pnames = has_conf ? [:logit_psi, :logit_p11, :logit_fp_ratio, :logit_b] :
             [:logit_psi, :logit_p11, :logit_fp_ratio]
    return FalsePositiveOccupancyModel(data, θ, V, fit.se, pnames,
                                       vals[1], ses[1], vals[2], ses[2], vals[3], ses[3],
                                       has_conf ? vals[4] : nothing,
                                       has_conf ? ses[4] : nothing,
                                       naive, fit.loglik, k_est, S,
                                       _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, S),
                                       fit.converged, fit.iterations, fit.gradient_norm,
                                       fit.rank_deficiency)
end

function fit_false_positive_occupancy(detections::AbstractMatrix; kwargs...)
    return fit_false_positive_occupancy(FalsePositiveOccupancyData(detections); kwargs...)
end

"""
    simulate_false_positive_occupancy(rng, S, K, ψ, p11, p10; b=0.0) -> NamedTuple
    simulate_false_positive_occupancy(S, K, ψ, p11, p10; seed=1, b=0.0) -> NamedTuple

Simulate false-positive occupancy data across `S` sites and `K` visits with occupancy `ψ`,
true detection probability `p11`, false-positive rate `p10 < p11`, and confirmation
probability `b` (when `b > 0`, confirmed true detections are coded `2`).
"""
function simulate_false_positive_occupancy(rng::AbstractRNG, S::Integer, K::Integer,
                                           ψ::Real, p11::Real, p10::Real; b::Real=0.0)
    (0 <= ψ <= 1) || throw(MonitoringDomainError(:psi, ψ, "ψ must lie in [0, 1]"))
    (0 <= p10 < p11 <= 1) ||
        throw(MonitoringDomainError(:p10, p10, "require 0 <= p10 < p11 <= 1"))
    (0 <= b <= 1) || throw(MonitoringDomainError(:b, b, "b must lie in [0, 1]"))
    z = [rand(rng) < ψ ? 1 : 0 for _ in 1:S]
    Y = Matrix{Union{Missing,Int}}(undef, S, K)
    for i in 1:S, j in 1:K
        if z[i] == 1
            if rand(rng) < p11
                Y[i, j] = (b > 0 && rand(rng) < b) ? 2 : 1
            else
                Y[i, j] = 0
            end
        else
            Y[i, j] = rand(rng) < p10 ? 1 : 0
        end
    end
    return (; data=FalsePositiveOccupancyData(Y), z, detections=Y)
end

function simulate_false_positive_occupancy(S::Integer, K::Integer, ψ::Real, p11::Real,
                                           p10::Real; seed::Integer=1, b::Real=0.0)
    return simulate_false_positive_occupancy(Xoshiro(seed), S, K, ψ, p11, p10; b)
end

# ==============================================================================
# 3. Dynamic multi-season occupancy (MacKenzie et al. 2003)
# ==============================================================================

"""
    DynamicOccupancyData(detections)

Multi-season dynamic occupancy detection array (MacKenzie et al. 2003, *Ecology*
84:2200–2207). `detections` is an `S × T × K` array (sites × primary seasons × secondary
visits) or a vector of `T` site-by-visit matrices, with entries `0`, `1`, or `missing`.
"""
struct DynamicOccupancyData
    detections::Array{Union{Missing,Int},3}
end

function DynamicOccupancyData(detections::AbstractArray{<:Any,3})
    S, T, K = size(detections)
    (S >= 1 && T >= 2 && K >= 1) ||
        throw(MonitoringDomainError(:detections, size(detections),
                                    "need S >= 1 sites, T >= 2 seasons, K >= 1 visits"))
    out = Array{Union{Missing,Int},3}(undef, S, T, K)
    for t in 1:T
        out[:, t, :] .= _validate_binary_matrix(view(detections, :, t, :), false)
    end
    return DynamicOccupancyData(out)
end

function DynamicOccupancyData(seasons::AbstractVector{<:AbstractMatrix})
    T = length(seasons)
    T >= 2 || throw(MonitoringDomainError(:detections, T, "need at least 2 seasons"))
    S, K = size(seasons[1])
    arr = Array{Union{Missing,Int},3}(undef, S, T, K)
    for t in 1:T
        size(seasons[t]) == (S, K) ||
            throw(DimensionMismatch("season $t has size $(size(seasons[t])), expected ($S, $K)"))
        arr[:, t, :] .= _validate_binary_matrix(seasons[t], false)
    end
    return DynamicOccupancyData(arr)
end

"""
    DynamicOccupancyModel <: AbstractMonitoringFit

Fitted MacKenzie et al. (2003) dynamic occupancy model estimated by scaled HMM forward
recursion. Stores initial occupancy `psi1`, seasonal colonisation `gamma` (length `T - 1`),
local extinction `epsilon` (length `T - 1`), detection `p` (length `T`), derived seasonal
occupancy trajectory `psi_t` (length `T`), equilibrium occupancy `psi_eq` (when constant),
and exact `ForwardDiff` delta-method standard errors.
"""
struct DynamicOccupancyModel <: AbstractMonitoringFit
    data::DynamicOccupancyData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    psi1::Float64
    psi1_se::Float64
    gamma::Vector{Float64}
    gamma_se::Vector{Float64}
    epsilon::Vector{Float64}
    epsilon_se::Vector{Float64}
    p::Vector{Float64}
    p_se::Vector{Float64}
    psi_t::Vector{Float64}
    psi_eq::Union{Nothing,Float64}
    time_varying_gamma::Bool
    time_varying_epsilon::Bool
    time_varying_p::Bool
    loglik::Float64
    n_params::Int
    n_obs::Int
    aic::Float64
    aicc::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64
    rank_deficiency::Int
end

function _dyn_unpack(θ::AbstractVector, T::Int, tv_γ::Bool, tv_ε::Bool, tv_p::Bool)
    idx = 1
    ψ1 = logistic(θ[idx])
    idx += 1
    nγ = tv_γ ? T - 1 : 1
    γ_raw = logistic.(θ[idx:(idx + nγ - 1)])
    idx += nγ
    nε = tv_ε ? T - 1 : 1
    ε_raw = logistic.(θ[idx:(idx + nε - 1)])
    idx += nε
    np = tv_p ? T : 1
    p_raw = logistic.(θ[idx:(idx + np - 1)])
    γ = tv_γ ? γ_raw : fill(γ_raw[1], T - 1)
    ε = tv_ε ? ε_raw : fill(ε_raw[1], T - 1)
    p = tv_p ? p_raw : fill(p_raw[1], T)
    return ψ1, γ, ε, p
end

# Scaled HMM forward recursion for dynamic occupancy (AD-safe!).
function _dyn_loglik(data::DynamicOccupancyData, θ::AbstractVector{U},
                     tv_γ::Bool, tv_ε::Bool, tv_p::Bool) where {U<:Real}
    Y = data.detections
    S, T, K = size(Y)
    ψ1, γ, ε, p = _dyn_unpack(θ, T, tv_γ, tv_ε, tv_p)
    R = promote_type(U, Float64)
    ll = zero(R)
    for i in 1:S
        # State 1 = unoccupied (Z=0), State 2 = occupied (Z=1)
        a0 = one(R) - ψ1
        a1 = ψ1
        for t in 1:T
            if t > 1
                g = γ[t - 1]
                e = ε[t - 1]
                n0 = a0 * (one(R) - g) + a1 * e
                n1 = a0 * g + a1 * (one(R) - e)
                a0, a1 = n0, n1
            end
            # Emission likelihood for season t
            e0 = one(R)
            e1 = one(R)
            pt = p[t]
            for j in 1:K
                v = Y[i, t, j]
                v === missing && continue
                if v == 1
                    e0 = zero(R)
                    e1 *= pt
                else
                    e1 *= (one(R) - pt)
                end
            end
            a0 *= e0
            a1 *= e1
            c = a0 + a1
            if c <= zero(R)
                return R(-Inf)
            end
            ll += log(c)
            a0 /= c
            a1 /= c
        end
    end
    return ll
end

struct _DynNLL
    data::DynamicOccupancyData
    tv_γ::Bool
    tv_ε::Bool
    tv_p::Bool
end
(f::_DynNLL)(θ::AbstractVector) = -_dyn_loglik(f.data, θ, f.tv_γ, f.tv_ε, f.tv_p)

struct _DynNatTransform
    T::Int
    tv_γ::Bool
    tv_ε::Bool
    tv_p::Bool
end
function (f::_DynNatTransform)(θ::AbstractVector)
    ψ1, γ, ε, p = _dyn_unpack(θ, f.T, f.tv_γ, f.tv_ε, f.tv_p)
    return vcat(ψ1, γ, ε, p)
end

"""
    fit_dynamic_occupancy(data::DynamicOccupancyData; time_varying_gamma=false,
                          time_varying_epsilon=false, time_varying_p=false,
                          maxiter=1000, g_tol=1e-8) -> DynamicOccupancyModel

Fit the MacKenzie et al. (2003) dynamic multi-season occupancy model via scaled HMM forward
recursion with exact `ForwardDiff` gradients and observed Fisher information.
"""
function fit_dynamic_occupancy(data::DynamicOccupancyData;
                               time_varying_gamma::Bool=false,
                               time_varying_epsilon::Bool=false,
                               time_varying_p::Bool=false,
                               maxiter::Integer=1000,
                               g_tol::Real=1e-8)
    S, T, _ = size(data.detections)
    nγ = time_varying_gamma ? T - 1 : 1
    nε = time_varying_epsilon ? T - 1 : 1
    np = time_varying_p ? T : 1
    d = 1 + nγ + nε + np
    naive1 = count(i -> any(==(1), skipmissing(view(data.detections, i, 1, :))), 1:S) / S
    x0 = zeros(Float64, d)
    x0[1] = logit(_clamp_prob(naive1, 0.1))
    x0[2:(1 + nγ)] .= logit(0.25)
    x0[(2 + nγ):(1 + nγ + nε)] .= logit(0.25)
    x0[(2 + nγ + nε):d] .= logit(0.5)
    nll = _DynNLL(data, time_varying_gamma, time_varying_epsilon, time_varying_p)
    fit = _optimize_mle(nll, x0; model=:DynamicOccupancyModel, maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _DynNatTransform(T, time_varying_gamma, time_varying_epsilon, time_varying_p)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    ψ1 = vals[1]
    ψ1_se = ses[1]
    γ = vals[2:T]
    γ_se = ses[2:T]
    ε = vals[(T + 1):(2T - 1)]
    ε_se = ses[(T + 1):(2T - 1)]
    p = vals[(2T):(3T - 1)]
    p_se = ses[(2T):(3T - 1)]
    psi_t = Vector{Float64}(undef, T)
    psi_t[1] = ψ1
    for t in 2:T
        psi_t[t] = psi_t[t - 1] * (1.0 - ε[t - 1]) + (1.0 - psi_t[t - 1]) * γ[t - 1]
    end
    psi_eq = (!time_varying_gamma && !time_varying_epsilon) ?
             γ[1] / (γ[1] + ε[1]) : nothing
    pnames = Symbol[:logit_psi1]
    append!(pnames,
            time_varying_gamma ? [Symbol(:logit_gamma_, t) for t in 1:(T - 1)] :
            [:logit_gamma])
    append!(pnames,
            time_varying_epsilon ? [Symbol(:logit_epsilon_, t) for t in 1:(T - 1)] :
            [:logit_epsilon])
    append!(pnames, time_varying_p ? [Symbol(:logit_p_, t) for t in 1:T] : [:logit_p])
    k_est = max(1, d - fit.rank_deficiency)
    return DynamicOccupancyModel(data, θ, V, fit.se, pnames, ψ1, ψ1_se, γ, γ_se, ε, ε_se,
                                 p, p_se, psi_t, psi_eq, time_varying_gamma,
                                 time_varying_epsilon, time_varying_p, fit.loglik, k_est, S,
                                 _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, S),
                                 fit.converged, fit.iterations, fit.gradient_norm,
                                 fit.rank_deficiency)
end

"""
    simulate_dynamic_occupancy(rng, S, T, K, ψ1, γ, ε, p) -> NamedTuple
    simulate_dynamic_occupancy(S, T, K, ψ1, γ, ε, p; seed=1) -> NamedTuple

Simulate multi-season dynamic occupancy data over `S` sites, `T` seasons, and `K` visits
per season. `γ`, `ε` may be scalars or length-`(T - 1)` vectors; `p` may be a scalar or
length-`T` vector. Returns `(; data::DynamicOccupancyData, z, detections)`.
"""
function simulate_dynamic_occupancy(rng::AbstractRNG, S::Integer, T::Integer, K::Integer,
                                    ψ1::Real, γ, ε, p)
    (S >= 1 && T >= 2 && K >= 1) ||
        throw(MonitoringDomainError(:dimensions, (S, T, K), "need S>=1, T>=2, K>=1"))
    (0 <= ψ1 <= 1) || throw(MonitoringDomainError(:psi1, ψ1, "ψ1 must lie in [0, 1]"))
    γv = γ isa Real ? fill(Float64(γ), T - 1) : collect(Float64, γ)
    εv = ε isa Real ? fill(Float64(ε), T - 1) : collect(Float64, ε)
    pv = p isa Real ? fill(Float64(p), T) : collect(Float64, p)
    z = Matrix{Int}(undef, S, T)
    Y = Array{Union{Missing,Int},3}(undef, S, T, K)
    for i in 1:S
        z[i, 1] = rand(rng) < ψ1 ? 1 : 0
        for t in 2:T
            prob = z[i, t - 1] == 1 ? (1.0 - εv[t - 1]) : γv[t - 1]
            z[i, t] = rand(rng) < prob ? 1 : 0
        end
        for t in 1:T, j in 1:K
            Y[i, t, j] = (z[i, t] == 1 && rand(rng) < pv[t]) ? 1 : 0
        end
    end
    return (; data=DynamicOccupancyData(Y), z, detections=Y)
end

function simulate_dynamic_occupancy(S::Integer, T::Integer, K::Integer, ψ1::Real, γ, ε, p;
                                    seed::Integer=1)
    return simulate_dynamic_occupancy(Xoshiro(seed), S, T, K, ψ1, γ, ε, p)
end

# ==============================================================================
# 4. Multiscale 3-level eDNA occupancy (Nichols et al. 2008; Dorazio & Erickson 2018)
# ==============================================================================

"""
    MultiscaleOccupancyData(detections)

Three-level hierarchical occupancy / eDNA detection array (Nichols et al. 2008, *J Appl
Ecol* 45:1321–1329; Dorazio & Erickson 2018, *Mol Ecol Resour* 18:368–380).

`detections` is an `S × J × K` array of `0`, `1`, or `missing`:
- Level 1 (`S` sites): site occupancy `Z_i ~ Bernoulli(ψ)`.
- Level 2 (`J` water samples per site): sample availability `A_{ij} | Z_i=1 ~ Bernoulli(θ)`.
- Level 3 (`K` qPCR replicates per sample): replicate detection `Y_{ijk} | A_{ij}=1 ~ Bernoulli(p)`
  (and optional false-positive rate `q` when `A_{ij} = 0`).
"""
struct MultiscaleOccupancyData
    detections::Array{Union{Missing,Int},3}
end

function MultiscaleOccupancyData(detections::AbstractArray{<:Any,3})
    S, J, K = size(detections)
    (S >= 1 && J >= 1 && K >= 1) ||
        throw(MonitoringDomainError(:detections, size(detections),
                                    "need S >= 1 sites, J >= 1 samples, K >= 1 replicates"))
    out = Array{Union{Missing,Int},3}(undef, S, J, K)
    for j in 1:J
        out[:, j, :] .= _validate_binary_matrix(view(detections, :, j, :), false)
    end
    return MultiscaleOccupancyData(out)
end

"""
    MultiscaleOccupancyModel <: AbstractMonitoringFit

Fitted 3-level multiscale / eDNA occupancy model (Nichols et al. 2008; Dorazio & Erickson
2018). Estimates site occupancy `psi`, sample availability `theta`, qPCR detection `p`,
optional PCR false-positive rate `q` (when `false_positive = true`), per-sample detection
probability `p_sample`, cumulative site detection probability `p_site`, and site-level
empirical Bayes conditional occupancy `conditional_occupancy`.
"""
struct MultiscaleOccupancyModel <: AbstractMonitoringFit
    data::MultiscaleOccupancyData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    psi::Float64
    psi_se::Float64
    theta::Float64
    theta_se::Float64
    p::Float64
    p_se::Float64
    q::Union{Nothing,Float64}
    q_se::Union{Nothing,Float64}
    p_sample::Float64
    p_site::Float64
    conditional_occupancy::Vector{Float64}
    naive_occupancy::Float64
    loglik::Float64
    n_params::Int
    n_obs::Int
    aic::Float64
    aicc::Float64
    converged::Bool
    iterations::Int
    gradient_norm::Float64
    rank_deficiency::Int
end

function _ms_edna_loglik(data::MultiscaleOccupancyData, θ::AbstractVector{U},
                         fp::Bool) where {U<:Real}
    Y = data.detections
    S, J, K = size(Y)
    R = promote_type(U, Float64)
    log_ψ = _log_logistic(θ[1])
    log_1mψ = _log1m_logistic(θ[1])
    log_θ = _log_logistic(θ[2])
    log_1mθ = _log1m_logistic(θ[2])
    log_p = _log_logistic(θ[3])
    log_1mp = _log1m_logistic(θ[3])
    p_val = logistic(θ[3])
    q_val = fp ? p_val * logistic(θ[4]) : zero(R)
    log_q = fp ? log_p + _log_logistic(θ[4]) : R(-Inf)
    log_1mq = fp ? log1p(-q_val) : zero(R)
    ll = zero(R)
    for i in 1:S
        log_L1 = zero(R)
        log_L0 = zero(R)
        site_has_det = false
        any_site_obs = false
        for j in 1:J
            n1 = 0
            n0 = 0
            for k in 1:K
                v = Y[i, j, k]
                v === missing && continue
                if v == 1
                    n1 += 1
                else
                    n0 += 1
                end
            end
            (n1 + n0 == 0) && continue
            any_site_obs = true
            n1 > 0 && (site_has_det = true)
            lp_avail = n1 * log_p + n0 * log_1mp
            if fp
                lp_unavail = n1 * log_q + n0 * log_1mq
                log_L1 += logaddexp(log_θ + lp_avail, log_1mθ + lp_unavail)
                log_L0 += lp_unavail
            else
                if n1 > 0
                    log_L1 += log_θ + lp_avail
                else
                    log_L1 += logaddexp(log_θ + lp_avail, log_1mθ)
                end
            end
        end
        any_site_obs || continue
        if !fp && site_has_det
            ll += log_ψ + log_L1
        else
            ll += logaddexp(log_ψ + log_L1, log_1mψ + log_L0)
        end
    end
    return ll
end

struct _MSEdnaNLL
    data::MultiscaleOccupancyData
    fp::Bool
end
(f::_MSEdnaNLL)(θ::AbstractVector) = -_ms_edna_loglik(f.data, θ, f.fp)

struct _MSEdnaNatTransform
    fp::Bool
end
function (f::_MSEdnaNatTransform)(θ::AbstractVector)
    ψ = logistic(θ[1])
    θa = logistic(θ[2])
    p = logistic(θ[3])
    if f.fp
        q = p * logistic(θ[4])
        return [ψ, θa, p, q]
    end
    return [ψ, θa, p]
end

"""
    fit_multiscale_occupancy(data::MultiscaleOccupancyData; false_positive=false,
                             maxiter=1000, g_tol=1e-8) -> MultiscaleOccupancyModel

Fit the 3-level multiscale eDNA occupancy model (Nichols et al. 2008; Dorazio & Erickson
2018) by maximum likelihood using `ForwardDiff` gradients and observed Fisher information.
Set `false_positive = true` to estimate a PCR replicate false-positive probability `q < p`.
"""
function fit_multiscale_occupancy(data::MultiscaleOccupancyData;
                                  false_positive::Bool=false,
                                  maxiter::Integer=1000,
                                  g_tol::Real=1e-8)
    Y = data.detections
    S, J, K = size(Y)
    naive = count(i -> any(==(1), skipmissing(view(Y, i, :, :))), 1:S) / S
    starts = if false_positive
        [[logit(_clamp_prob(naive, 0.1)), logit(0.6), logit(0.7), logit(0.05)],
         [0.0, 0.0, logit(0.8), logit(0.02)]]
    else
        [[logit(_clamp_prob(naive * 1.15, 0.1)), logit(0.6), logit(0.7)],
         [0.0, 0.0, 0.5]]
    end
    fit = _optimize_mle(_MSEdnaNLL(data, false_positive), starts[1];
                        model=:MultiscaleOccupancyModel, restarts=starts[2:end],
                        maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _MSEdnaNatTransform(false_positive)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    ψ, θa, p = vals[1], vals[2], vals[3]
    q = false_positive ? vals[4] : nothing
    q_se = false_positive ? ses[4] : nothing
    p_sample = θa * (1.0 - (1.0 - p)^K)
    p_site = 1.0 - (1.0 - p_sample)^J
    # Empirical Bayes site conditional occupancy Pr(Z_i = 1 | y_i)
    cond = Vector{Float64}(undef, S)
    qv = false_positive ? vals[4] : 0.0
    for i in 1:S
        log_L1 = 0.0
        log_L0 = 0.0
        site_det = false
        for j in 1:J
            n1 = 0
            n0 = 0
            for k in 1:K
                v = Y[i, j, k]
                v === missing && continue
                v == 1 ? (n1 += 1) : (n0 += 1)
            end
            (n1 + n0 == 0) && continue
            n1 > 0 && (site_det = true)
            lp_a = _xlogy(n1, p) + _xlogy(n0, 1.0 - p)
            if false_positive
                lp_u = _xlogy(n1, qv) + _xlogy(n0, 1.0 - qv)
                log_L1 += logaddexp(log(θa) + lp_a, log1p(-θa) + lp_u)
                log_L0 += lp_u
            else
                if n1 > 0
                    log_L1 += log(θa) + lp_a
                else
                    log_L1 += logaddexp(log(θa) + lp_a, log1p(-θa))
                end
            end
        end
        if !false_positive && site_det
            cond[i] = 1.0
        else
            a1 = log(ψ) + log_L1
            a0 = log1p(-ψ) + log_L0
            cond[i] = exp(a1 - logaddexp(a1, a0))
        end
    end
    d = length(θ)
    k_est = max(1, d - fit.rank_deficiency)
    pnames = false_positive ? [:logit_psi, :logit_theta, :logit_p, :logit_q_ratio] :
             [:logit_psi, :logit_theta, :logit_p]
    return MultiscaleOccupancyModel(data, θ, V, fit.se, pnames, ψ, ses[1], θa, ses[2],
                                    p, ses[3], q, q_se, p_sample, p_site, cond, naive,
                                    fit.loglik, k_est, S, _aic(fit.loglik, k_est),
                                    _aicc(fit.loglik, k_est, S), fit.converged,
                                    fit.iterations, fit.gradient_norm, fit.rank_deficiency)
end

function fit_multiscale_occupancy(detections::AbstractArray{<:Any,3}; kwargs...)
    return fit_multiscale_occupancy(MultiscaleOccupancyData(detections); kwargs...)
end

"""
    simulate_multiscale_occupancy(rng, S, J, K, ψ, θ, p; q=0.0) -> NamedTuple
    simulate_multiscale_occupancy(S, J, K, ψ, θ, p; seed=1, q=0.0) -> NamedTuple

Simulate 3-level eDNA occupancy data across `S` sites, `J` water samples per site, and `K`
qPCR replicates per sample. Returns `(; data::MultiscaleOccupancyData, z, a, detections)`.
"""
function simulate_multiscale_occupancy(rng::AbstractRNG, S::Integer, J::Integer, K::Integer,
                                       ψ::Real, θ::Real, p::Real; q::Real=0.0)
    (S >= 1 && J >= 1 && K >= 1) ||
        throw(MonitoringDomainError(:dimensions, (S, J, K), "need S>=1, J>=1, K>=1"))
    (0 <= ψ <= 1) || throw(MonitoringDomainError(:psi, ψ, "ψ must lie in [0, 1]"))
    (0 <= θ <= 1) || throw(MonitoringDomainError(:theta, θ, "θ must lie in [0, 1]"))
    (0 <= p <= 1) || throw(MonitoringDomainError(:p, p, "p must lie in [0, 1]"))
    (0 <= q <= 1) || throw(MonitoringDomainError(:q, q, "q must lie in [0, 1]"))
    z = [rand(rng) < ψ ? 1 : 0 for _ in 1:S]
    a = Matrix{Int}(undef, S, J)
    Y = Array{Union{Missing,Int},3}(undef, S, J, K)
    for i in 1:S, j in 1:J
        aij = (z[i] == 1 && rand(rng) < θ) ? 1 : 0
        a[i, j] = aij
        prob = aij == 1 ? p : q
        for k in 1:K
            Y[i, j, k] = rand(rng) < prob ? 1 : 0
        end
    end
    return (; data=MultiscaleOccupancyData(Y), z, a, detections=Y)
end

function simulate_multiscale_occupancy(S::Integer, J::Integer, K::Integer, ψ::Real, θ::Real,
                                       p::Real; seed::Integer=1, q::Real=0.0)
    return simulate_multiscale_occupancy(Xoshiro(seed), S, J, K, ψ, θ, p; q)
end
