# Abundance estimation models:
#   1. N-mixture models (Royle 2004): :poisson, :negbin, :zip with truncation diagnostics
#   2. Distance sampling (Buckland et al. 2001): line & point transects, exact/binned
#   3. Removal / depletion sampling (Zippin 1956; Farnsworth et al. 2002)

# ==============================================================================
# 1. N-mixture models (Royle 2004)
# ==============================================================================

"""
    NMixtureData(counts; lambda_covariates=nothing, p_covariates=nothing,
                 lambda_cov_names=nothing, p_cov_names=nothing, intercept=true)

Immutable container for repeated-count N-mixture abundance data (Royle 2004, *Biometrics*
60:108–115).

- `counts`: `S × J` matrix of nonnegative integer counts or `missing`.
- `lambda_covariates`: optional `S × p_λ` matrix (or length-`S` vector) of site-level
  abundance covariates on the log link.
- `p_covariates`: optional `S × J × p_p` array (or `S × J` matrix) of detection covariates
  on the logit link.
"""
struct NMixtureData
    counts::Matrix{Union{Missing,Int}}
    lambda_covariates::Matrix{Float64}
    p_covariates::Array{Float64,3}
    lambda_cov_names::Vector{Symbol}
    p_cov_names::Vector{Symbol}
end

function _validate_count_matrix(Y::AbstractMatrix)
    S, J = size(Y)
    (S >= 1 && J >= 1) ||
        throw(MonitoringDomainError(:counts, size(Y),
                                    "count matrix must have at least 1 site and 1 visit"))
    out = Matrix{Union{Missing,Int}}(undef, S, J)
    for j in 1:J, i in 1:S
        v = Y[i, j]
        if v === missing
            out[i, j] = missing
        elseif v isa Integer && v >= 0
            out[i, j] = Int(v)
        else
            throw(MonitoringDomainError(:counts, v,
                                        "counts must be nonnegative integers or missing"))
        end
    end
    return out
end

function NMixtureData(counts::AbstractMatrix;
                      lambda_covariates=nothing,
                      p_covariates=nothing,
                      lambda_cov_names=nothing,
                      p_cov_names=nothing,
                      intercept::Bool=true)
    Y = _validate_count_matrix(counts)
    S, J = size(Y)
    Xλ, nλ = _prep_site_covariates(S, lambda_covariates, lambda_cov_names, intercept,
                                   :lambda)
    Xp, np = _prep_obs_covariates(S, J, p_covariates, p_cov_names, intercept, :p)
    return NMixtureData(Y, Xλ, Xp, nλ, np)
end

"""
    NMixtureModel <: AbstractMonitoringFit

Fitted Royle (2004) N-mixture abundance model (`mixture ∈ (:poisson, :negbin, :zip)`).
Key fields include site abundance rates `lambda_hat`, detection probabilities `p_hat`,
empirical Bayes site abundances `eb_abundance` and posterior standard deviations `eb_sd`,
truncation upper bound `K`, explicit worst-case prior truncation tail probability
`tail_mass = max_i Pr(N_i > K | θ̂)`, `dispersion` (for `:negbin`), `zero_inflation`
(for `:zip`), and `ForwardDiff` observed-information standard errors.
"""
struct NMixtureModel <: AbstractMonitoringFit
    data::NMixtureData
    mixture::Symbol
    K::Int
    tail_mass::Float64
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    lambda_hat::Vector{Float64}
    lambda_se::Vector{Float64}
    p_hat::Matrix{Float64}
    p_se::Matrix{Float64}
    mean_lambda::Float64
    mean_lambda_se::Float64
    mean_p::Float64
    mean_p_se::Float64
    dispersion::Union{Nothing,Float64}
    dispersion_se::Union{Nothing,Float64}
    zero_inflation::Union{Nothing,Float64}
    zero_inflation_se::Union{Nothing,Float64}
    eb_abundance::Vector{Float64}
    eb_sd::Vector{Float64}
    total_abundance::Float64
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

@inline function _nmix_prior_logpmf(N::Int, λ::T, mixture::Symbol, extra::T) where {T<:Real}
    if mixture === :poisson
        return -λ + _xlogy(N, λ) - loggamma(N + one(T))
    elseif mixture === :negbin
        α = extra
        return loggamma(N + α) - loggamma(α) - loggamma(N + one(T)) +
               α * log(α / (α + λ)) + _xlogy(N, λ / (α + λ))
    else # :zip
        ω = extra
        lp_pois = -λ + _xlogy(N, λ) - loggamma(N + one(T))
        return N == 0 ? logaddexp(log(ω), log1p(-ω) + lp_pois) : log1p(-ω) + lp_pois
    end
end

function _nmix_loglik(data::NMixtureData, θ::AbstractVector{U}, mixture::Symbol,
                      K::Int) where {U<:Real}
    Y = data.counts
    Xλ = data.lambda_covariates
    Xp = data.p_covariates
    S, J = size(Y)
    nλ = size(Xλ, 2)
    np = size(Xp, 3)
    R = promote_type(U, Float64)
    extra = if mixture === :negbin
        exp(θ[nλ + np + 1])
    elseif mixture === :zip
        logistic(θ[nλ + np + 1])
    else
        zero(R)
    end
    ll = zero(R)
    terms = Vector{R}(undef, K + 1)
    for i in 1:S
        ηλ = zero(R)
        for c in 1:nλ
            ηλ += Xλ[i, c] * θ[c]
        end
        λi = exp(ηλ)
        max_y = 0
        any_obs = false
        for j in 1:J
            v = Y[i, j]
            v === missing && continue
            any_obs = true
            v > max_y && (max_y = v)
        end
        any_obs || continue
        # Precompute per-visit log p and log(1-p) for site i
        logp_i = Vector{R}(undef, J)
        log1mp_i = Vector{R}(undef, J)
        for j in 1:J
            Y[i, j] === missing && continue
            ηp = zero(R)
            for c in 1:np
                ηp += Xp[i, j, c] * θ[nλ + c]
            end
            logp_i[j] = _log_logistic(ηp)
            log1mp_i[j] = _log1m_logistic(ηp)
        end
        n_terms = K - max_y + 1
        for idx in 1:n_terms
            N = max_y + idx - 1
            lp = _nmix_prior_logpmf(N, λi, mixture, extra)
            for j in 1:J
                v = Y[i, j]
                v === missing && continue
                lp += loggamma(N + 1.0) - loggamma(v + 1.0) - loggamma(N - v + 1.0) +
                      v * logp_i[j] + (N - v) * log1mp_i[j]
            end
            terms[idx] = lp
        end
        ll += logsumexp(view(terms, 1:n_terms))
    end
    return ll
end

struct _NMixNLL
    data::NMixtureData
    mixture::Symbol
    K::Int
end
(f::_NMixNLL)(θ::AbstractVector) = -_nmix_loglik(f.data, θ, f.mixture, f.K)

struct _NMixLambdaVec
    Xλ::Matrix{Float64}
    nλ::Int
end
(f::_NMixLambdaVec)(θ::AbstractVector) = exp.(f.Xλ * θ[1:f.nλ])

struct _NMixMeanLambda
    Xλ::Matrix{Float64}
    nλ::Int
end
(f::_NMixMeanLambda)(θ::AbstractVector) = mean(exp.(f.Xλ * θ[1:f.nλ]))

struct _NMixExtra
    idx::Int
    mixture::Symbol
end
function (f::_NMixExtra)(θ::AbstractVector)
    return f.mixture === :negbin ? exp(θ[f.idx]) : logistic(θ[f.idx])
end

function _nmix_tail_mass(λ_hat::Vector{Float64}, mixture::Symbol, extra, K::Int)
    worst = 0.0
    for λi in λ_hat
        tm = if mixture === :poisson
            ccdf(Poisson(λi), K)
        elseif mixture === :negbin
            α = Float64(extra)
            p_nb = α / (α + λi)
            ccdf(NegativeBinomial(α, p_nb), K)
        else # :zip
            ω = Float64(extra)
            (1.0 - ω) * ccdf(Poisson(λi), K)
        end
        tm = clamp(tm, 0.0, 1.0)
        tm > worst && (worst = tm)
    end
    return worst
end

"""
    fit_nmixture(data::NMixtureData; mixture=:poisson, K=nothing, init=nothing,
                 maxiter=1000, g_tol=1e-8) -> NMixtureModel
    fit_nmixture(counts::AbstractMatrix; kwargs...) -> NMixtureModel

Fit a Royle (2004) N-mixture abundance model by maximum likelihood with exact `ForwardDiff`
gradients and observed Fisher information.

- `mixture`: abundance prior family, one of `:poisson`, `:negbin` (Negative Binomial), or
  `:zip` (zero-inflated Poisson).
- `K`: upper summation bound on latent site abundance `N_i`; defaults to
  `max(max_count + 50, 5 * max_count + 20, 100)`. Logs a warning if the fitted prior tail
  mass `max_i Pr(N_i > K | θ̂)` exceeds `1e-4`.
"""
function fit_nmixture(data::NMixtureData;
                      mixture::Symbol=:poisson,
                      K::Union{Nothing,Integer}=nothing,
                      init::Union{Nothing,AbstractVector{<:Real}}=nothing,
                      maxiter::Integer=1000,
                      g_tol::Real=1e-8)
    mixture in (:poisson, :negbin, :zip) ||
        throw(ArgumentError("mixture must be :poisson, :negbin, or :zip, got :$mixture"))
    Y = data.counts
    S, J = size(Y)
    nλ = size(data.lambda_covariates, 2)
    np = size(data.p_covariates, 3)
    has_extra = mixture !== :poisson
    d = nλ + np + (has_extra ? 1 : 0)
    obs_vals = Int[v for v in Y if v !== missing]
    isempty(obs_vals) &&
        throw(MonitoringDomainError(:counts, Y, "count matrix has no non-missing entries"))
    max_y = maximum(obs_vals)
    K_val = K === nothing ? max(max_y + 50, 5 * max_y + 20, 100) : Int(K)
    K_val >= max_y ||
        throw(MonitoringDomainError(:K, K_val,
                                    "truncation bound K ($K_val) must be >= maximum observed count ($max_y)"))
    mean_c = max(mean(obs_vals), 0.2)
    x0 = if init === nothing
        v = zeros(Float64, d)
        v[1] = log(mean_c / 0.5)
        v[nλ + 1] = 0.0
        if mixture === :negbin
            v[d] = log(2.0)
        elseif mixture === :zip
            v[d] = logit(0.2)
        end
        v
    else
        length(init) == d ||
            throw(DimensionMismatch("init must have length $d, got $(length(init))"))
        collect(Float64, init)
    end
    alt = copy(x0)
    alt[1] = log(mean_c / 0.3)
    alt[nλ + 1] = logit(0.3)
    fit = _optimize_mle(_NMixNLL(data, mixture, K_val), x0; model=:NMixtureModel,
                        restarts=[alt], maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    λ_fn = _NMixLambdaVec(data.lambda_covariates, nλ)
    λ_hat = λ_fn(θ)
    λ_se = _delta_se_vec(λ_fn, θ, V)
    p_fn = _OccPVec(data.p_covariates, nλ, np)
    p_hat = reshape(p_fn(θ), S, J)
    p_se = reshape(_delta_se_vec(p_fn, θ, V), S, J)
    mean_λ = mean(λ_hat)
    mean_λ_se = _delta_se(_NMixMeanLambda(data.lambda_covariates, nλ), θ, V)
    mean_p = mean(p_hat)
    mean_p_se = _delta_se(_OccMeanP(data.p_covariates, nλ, np), θ, V)
    disp = mixture === :negbin ? exp(θ[d]) : nothing
    disp_se = mixture === :negbin ? _delta_se(_NMixExtra(d, :negbin), θ, V) : nothing
    zip_w = mixture === :zip ? logistic(θ[d]) : nothing
    zip_se = mixture === :zip ? _delta_se(_NMixExtra(d, :zip), θ, V) : nothing
    extra_val = mixture === :negbin ? Float64(disp) :
                (mixture === :zip ? Float64(zip_w) : 0.0)
    tail_mass = _nmix_tail_mass(λ_hat, mixture, extra_val, K_val)
    if tail_mass > 1e-4
        @warn "N-mixture truncation tail mass exceeds 1e-4; consider increasing K" K=K_val tail_mass
    end
    # Empirical Bayes posterior site abundances E[N_i | y_i] and SD
    eb_N = Vector{Float64}(undef, S)
    eb_sd = Vector{Float64}(undef, S)
    for i in 1:S
        max_yi = 0
        for j in 1:J
            v = Y[i, j]
            v === missing && continue
            v > max_yi && (max_yi = v)
        end
        n_terms = K_val - max_yi + 1
        lps = Vector{Float64}(undef, n_terms)
        for idx in 1:n_terms
            N = max_yi + idx - 1
            lp = _nmix_prior_logpmf(N, λ_hat[i], mixture, extra_val)
            for j in 1:J
                v = Y[i, j]
                v === missing && continue
                pij = p_hat[i, j]
                lp += loggamma(N + 1.0) - loggamma(v + 1.0) - loggamma(N - v + 1.0) +
                      _xlogy(v, pij) + _xlogy(N - v, 1.0 - pij)
            end
            lps[idx] = lp
        end
        lse = logsumexp(lps)
        m1 = 0.0
        m2 = 0.0
        for idx in 1:n_terms
            N = Float64(max_yi + idx - 1)
            w = exp(lps[idx] - lse)
            m1 += w * N
            m2 += w * N * N
        end
        eb_N[i] = m1
        eb_sd[i] = sqrt(max(m2 - m1 * m1, 0.0))
    end
    pnames = vcat(data.lambda_cov_names, data.p_cov_names)
    mixture === :negbin && push!(pnames, :log_dispersion)
    mixture === :zip && push!(pnames, :logit_zero_inflation)
    k_est = max(1, d - fit.rank_deficiency)
    return NMixtureModel(data, mixture, K_val, tail_mass, θ, V, fit.se, pnames,
                         λ_hat, λ_se, p_hat, p_se, mean_λ, mean_λ_se, mean_p, mean_p_se,
                         disp, disp_se, zip_w, zip_se, eb_N, eb_sd, sum(eb_N),
                         fit.loglik, k_est, S, _aic(fit.loglik, k_est),
                         _aicc(fit.loglik, k_est, S), fit.converged, fit.iterations,
                         fit.gradient_norm, fit.rank_deficiency)
end

function fit_nmixture(counts::AbstractMatrix;
                      lambda_covariates=nothing,
                      p_covariates=nothing,
                      lambda_cov_names=nothing,
                      p_cov_names=nothing,
                      intercept::Bool=true,
                      mixture::Symbol=:poisson,
                      K::Union{Nothing,Integer}=nothing,
                      init=nothing,
                      maxiter::Integer=1000,
                      g_tol::Real=1e-8)
    data = NMixtureData(counts; lambda_covariates, p_covariates, lambda_cov_names,
                        p_cov_names, intercept)
    return fit_nmixture(data; mixture, K, init, maxiter, g_tol)
end

"""
    simulate_nmixture(rng, S, J, λ, p; mixture=:poisson, dispersion=2.0,
                      zero_inflation=0.0) -> NamedTuple
    simulate_nmixture(S, J, λ, p; seed=1, kwargs...) -> NamedTuple

Simulate N-mixture repeated-count data over `S` sites and `J` visits. Returns
`(; data::NMixtureData, N, counts)`.
"""
function simulate_nmixture(rng::AbstractRNG, S::Integer, J::Integer, λ, p;
                           mixture::Symbol=:poisson,
                           dispersion::Real=2.0,
                           zero_inflation::Real=0.0)
    (S >= 1 && J >= 1) ||
        throw(MonitoringDomainError(:dimensions, (S, J), "need S >= 1 and J >= 1"))
    mixture in (:poisson, :negbin, :zip) ||
        throw(ArgumentError("mixture must be :poisson, :negbin, or :zip"))
    N = Vector{Int}(undef, S)
    Y = Matrix{Union{Missing,Int}}(undef, S, J)
    for i in 1:S
        λi = Float64(λ isa Real ? λ : λ[i])
        λi > 0 || throw(MonitoringDomainError(:lambda, λi, "λ must be positive"))
        Ni = if mixture === :poisson
            rand(rng, Poisson(λi))
        elseif mixture === :negbin
            dispersion > 0 ||
                throw(MonitoringDomainError(:dispersion, dispersion,
                                            "dispersion must be positive"))
            rand(rng,
                 NegativeBinomial(Float64(dispersion),
                                  Float64(dispersion) / (Float64(dispersion) + λi)))
        else
            (0 <= zero_inflation < 1) ||
                throw(MonitoringDomainError(:zero_inflation, zero_inflation,
                                            "zero_inflation must lie in [0, 1)"))
            rand(rng) < zero_inflation ? 0 : rand(rng, Poisson(λi))
        end
        N[i] = Ni
        for j in 1:J
            pij = Float64(p isa Real ? p : (p isa AbstractMatrix ? p[i, j] : p[i]))
            (0 <= pij <= 1) ||
                throw(MonitoringDomainError(:p, pij, "p must lie in [0, 1]"))
            Y[i, j] = Ni == 0 ? 0 : rand(rng, Binomial(Ni, pij))
        end
    end
    return (; data=NMixtureData(Y), N, counts=Y)
end

function simulate_nmixture(S::Integer, J::Integer, λ, p; seed::Integer=1, kwargs...)
    return simulate_nmixture(Xoshiro(seed), S, J, λ, p; kwargs...)
end

# ==============================================================================
# 2. Distance sampling (Buckland et al. 2001)
# ==============================================================================

"""
    DistanceData(distances; survey_type=:line, truncation=maximum(distances),
                 effort=1.0, transect_ids=nothing, area=1.0)
    DistanceData(cutpoints, bin_counts; survey_type=:line, effort=1.0,
                 transect_counts=nothing, area=1.0)

Immutable container for conventional distance-sampling data (Buckland et al. 2001,
*Introduction to Distance Sampling*), supporting both exact ungrouped distances and
interval-binned distance histograms for `:line` and `:point` transects.

- `survey_type`: `:line` (perpendicular distances from transect line) or `:point` (radial
  distances from point centre).
- `truncation`: right truncation distance `w > 0`. Exact distances `> w` are dropped during
  construction.
- `effort`: scalar total effort (`L` for line transects, `K` visits for point transects) or
  vector of per-transect lengths / per-point visit counts.
- `area`: study-region area `A` used to scale density `D̂` to total abundance `N̂ = A D̂`.
"""
struct DistanceData
    survey_type::Symbol
    binned::Bool
    distances::Vector{Float64}
    transect_ids::Vector{Int}
    cutpoints::Vector{Float64}
    bin_counts::Vector{Int}
    transect_counts::Vector{Int}
    effort::Vector{Float64}
    truncation::Float64
    area::Float64
end

function DistanceData(distances::AbstractVector{<:Real};
                      survey_type::Symbol=:line,
                      truncation::Union{Nothing,Real}=nothing,
                      effort=1.0,
                      transect_ids::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                      area::Real=1.0)
    survey_type in (:line, :point) ||
        throw(ArgumentError("survey_type must be :line or :point, got :$survey_type"))
    isempty(distances) &&
        throw(MonitoringDomainError(:distances, distances, "need at least one distance"))
    d_raw = Float64.(distances)
    all(x -> isfinite(x) && x >= 0.0, d_raw) ||
        throw(MonitoringDomainError(:distances, d_raw,
                                    "distances must be finite and nonnegative"))
    w = truncation === nothing ? maximum(d_raw) : Float64(truncation)
    (isfinite(w) && w > 0.0) ||
        throw(MonitoringDomainError(:truncation, w, "truncation w must be positive"))
    (isfinite(area) && area > 0.0) ||
        throw(MonitoringDomainError(:area, area, "area must be positive"))
    eff = effort isa Real ? Float64[Float64(effort)] : collect(Float64, effort)
    (all(x -> isfinite(x) && x > 0.0, eff) && !isempty(eff)) ||
        throw(MonitoringDomainError(:effort, effort, "effort entries must be positive"))
    n_tr = length(eff)
    tids_raw = if transect_ids === nothing
        ones(Int, length(d_raw))
    else
        length(transect_ids) == length(d_raw) ||
            throw(DimensionMismatch("transect_ids must match length of distances"))
        collect(Int, transect_ids)
    end
    all(t -> 1 <= t <= n_tr, tids_raw) ||
        throw(MonitoringDomainError(:transect_ids, tids_raw,
                                    "transect_ids must lie in 1:$n_tr"))
    keep = d_raw .<= w
    d_kept = d_raw[keep]
    tids = tids_raw[keep]
    isempty(d_kept) &&
        throw(MonitoringDomainError(:truncation, w,
                                    "no observations remain within truncation distance $w"))
    tr_counts = zeros(Int, n_tr)
    for t in tids
        tr_counts[t] += 1
    end
    return DistanceData(survey_type, false, d_kept, tids, Float64[], Int[], tr_counts, eff,
                        w, Float64(area))
end

function DistanceData(cutpoints::AbstractVector{<:Real},
                      bin_counts::AbstractVector{<:Integer};
                      survey_type::Symbol=:line,
                      effort=1.0,
                      transect_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                      area::Real=1.0)
    survey_type in (:line, :point) ||
        throw(ArgumentError("survey_type must be :line or :point, got :$survey_type"))
    cuts = collect(Float64, cutpoints)
    counts = collect(Int, bin_counts)
    (length(cuts) == length(counts) + 1 && length(counts) >= 2) ||
        throw(DimensionMismatch("cutpoints must have length(bin_counts) + 1 (>= 3)"))
    (cuts[1] == 0.0 && all(diff(cuts) .> 0.0)) ||
        throw(MonitoringDomainError(:cutpoints, cuts,
                                    "cutpoints must start at 0 and be strictly increasing"))
    (all(>=(0), counts) && sum(counts) > 0) ||
        throw(MonitoringDomainError(:bin_counts, counts,
                                    "bin_counts must be nonnegative with positive total"))
    eff = effort isa Real ? Float64[Float64(effort)] : collect(Float64, effort)
    (all(x -> isfinite(x) && x > 0.0, eff) && !isempty(eff)) ||
        throw(MonitoringDomainError(:effort, effort, "effort entries must be positive"))
    (isfinite(area) && area > 0.0) ||
        throw(MonitoringDomainError(:area, area, "area must be positive"))
    tr_counts = if transect_counts === nothing
        length(eff) == 1 ? Int[sum(counts)] :
        fill(round(Int, sum(counts) / length(eff)), length(eff))
    else
        length(transect_counts) == length(eff) ||
            throw(DimensionMismatch("transect_counts must match length(effort)"))
        collect(Int, transect_counts)
    end
    return DistanceData(survey_type, true, Float64[], Int[], cuts, counts, tr_counts, eff,
                        cuts[end], Float64(area))
end

# Detection key functions g(x; θ, key, w) with g(0) = 1.
function _dist_g(x::Real, θ::AbstractVector{T}, key::Symbol, w::Float64) where {T<:Real}
    R = promote_type(typeof(x), T, Float64)
    if key === :half_normal
        σ = exp(θ[1])
        return exp(-R(x)^2 / (2.0 * σ^2))
    elseif key === :hazard_rate
        x <= 0 && return one(R)
        σ = exp(θ[1])
        b = 1.0 + exp(θ[2])
        log_u = -b * log(R(x) / σ)
        # For log_u > 6.5 (u > 665), exp(-u) < 1e-288 and all derivatives vanish cleanly;
        # clamping avoids `0.0 * Inf = NaN` in ForwardDiff near x -> 0.
        log_u > 6.5 && return one(R)
        return -expm1(-exp(log_u))
    else # :uniform_cosine
        a1 = logistic(θ[1])
        return (one(R) + a1 * cos(pi * R(x) / w)) / (one(R) + a1)
    end
end

const _GL_NODES_64, _GL_WEIGHTS_64 = _gauss_legendre(64)
const _GL_NODES_24, _GL_WEIGHTS_24 = _gauss_legendre(24)

# Gauss-Legendre integral of g(x) (line) or 2*r*g(r) (point) over [a, b].
function _dist_integral(a::Float64, b::Float64, θ::AbstractVector{T}, key::Symbol,
                        survey_type::Symbol, w::Float64, nodes::Vector{Float64},
                        weights::Vector{Float64}) where {T<:Real}
    R = promote_type(T, Float64)
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    acc = zero(R)
    if survey_type === :line
        for i in eachindex(nodes)
            x = mid + half * nodes[i]
            acc += weights[i] * _dist_g(x, θ, key, w)
        end
    else
        for i in eachindex(nodes)
            r = mid + half * nodes[i]
            acc += weights[i] * (2.0 * r * _dist_g(r, θ, key, w))
        end
    end
    return half * acc
end

function _dist_pa(θ::AbstractVector, key::Symbol, survey_type::Symbol, w::Float64)
    I_tot = _dist_integral(0.0, w, θ, key, survey_type, w, _GL_NODES_64, _GL_WEIGHTS_64)
    return survey_type === :line ? I_tot / w : I_tot / (w * w)
end

function _dist_loglik(data::DistanceData, θ::AbstractVector{T}, key::Symbol) where {T<:Real}
    R = promote_type(T, Float64)
    w = data.truncation
    st = data.survey_type
    I_tot = _dist_integral(0.0, w, θ, key, st, w, _GL_NODES_64, _GL_WEIGHTS_64)
    I_tot <= zero(R) && return R(-Inf)
    ll = zero(R)
    if !data.binned
        for x in data.distances
            gx = _dist_g(x, θ, key, w)
            if st === :line
                ll += log(max(gx, R(1e-300))) - log(I_tot)
            else
                # pdf(r) = 2 r g(r) / I_tot (note 2 r cancels across models, keep exact pdf)
                rx = max(x, 1e-12)
                ll += log(2.0 * rx) + log(max(gx, R(1e-300))) - log(I_tot)
            end
        end
    else
        cuts = data.cutpoints
        counts = data.bin_counts
        for m in eachindex(counts)
            cm = counts[m]
            cm == 0 && continue
            Im = _dist_integral(cuts[m], cuts[m + 1], θ, key, st, w, _GL_NODES_24,
                                _GL_WEIGHTS_24)
            πm = Im / I_tot
            ll += cm * log(max(πm, R(1e-300)))
        end
    end
    return ll
end

struct _DistNLL
    data::DistanceData
    key::Symbol
end
(f::_DistNLL)(θ::AbstractVector) = -_dist_loglik(f.data, θ, f.key)

struct _DistPaFn
    key::Symbol
    survey_type::Symbol
    w::Float64
end
(f::_DistPaFn)(θ::AbstractVector) = _dist_pa(θ, f.key, f.survey_type, f.w)

struct _DistEffWidthFn
    key::Symbol
    survey_type::Symbol
    w::Float64
end
function (f::_DistEffWidthFn)(θ::AbstractVector)
    pa = _dist_pa(θ, f.key, f.survey_type, f.w)
    return f.survey_type === :line ? f.w * pa : f.w * sqrt(pa)
end

struct _DistKeyParams
    key::Symbol
end
function (f::_DistKeyParams)(θ::AbstractVector)
    if f.key === :half_normal
        return [exp(θ[1])]
    elseif f.key === :hazard_rate
        return [exp(θ[1]), 1.0 + exp(θ[2])]
    else
        return [logistic(θ[1])]
    end
end

"""
    DistanceModel <: AbstractMonitoringFit

Fitted Buckland et al. (2001) distance-sampling model (`key ∈ (:half_normal, :hazard_rate,
:uniform_cosine)`). Stores:

- `p_a`, `p_a_se`: average detection probability over `[0, w]` and its delta-method SE.
- `esw`, `esw_se`: effective strip half-width `μ = w P_a` (line transect) or `nothing`.
- `edr`, `edr_se`: effective detection radius `ρ = w √P_a` (point transect) or `nothing`.
- `f0`: `1 / μ` for line transects (or `2 / ρ²` for point transects).
- `density`, `density_se`, `density_ci`: Horvitz–Thompson density estimate `D̂`, combined
  encounter-rate + detection-function delta-method SE, and log-normal 95% confidence interval.
- `abundance`, `abundance_se`: `N̂ = A D̂` and its SE.
- `encounter_rate`, `encounter_rate_cv`, `detection_cv`: variance-decomposition components.
"""
struct DistanceModel <: AbstractMonitoringFit
    data::DistanceData
    key::Symbol
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    key_params::NamedTuple
    p_a::Float64
    p_a_se::Float64
    esw::Union{Nothing,Float64}
    esw_se::Union{Nothing,Float64}
    edr::Union{Nothing,Float64}
    edr_se::Union{Nothing,Float64}
    f0::Float64
    density::Float64
    density_se::Float64
    density_ci::Tuple{Float64,Float64}
    abundance::Float64
    abundance_se::Float64
    encounter_rate::Float64
    encounter_rate_cv::Float64
    detection_cv::Float64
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
    detection_probability(fit::DistanceModel, x::Real) -> Float64

Evaluate the fitted detection function `ĝ(x)` at distance `x ∈ [0, w]`.
"""
function detection_probability(fit::DistanceModel, x::Real)
    (0 <= x <= fit.data.truncation) ||
        throw(MonitoringDomainError(:x, x,
                                    "distance x must lie in [0, $(fit.data.truncation)]"))
    return Float64(_dist_g(Float64(x), fit.coef, fit.key, fit.data.truncation))
end

"""
    fit_distance(data::DistanceData; key=:half_normal, maxiter=1000, g_tol=1e-8) -> DistanceModel

Fit a line- or point-transect distance-sampling detection function (`key ∈ (:half_normal,
:hazard_rate, :uniform_cosine)`) using 64-point Gauss–Legendre quadrature and `ForwardDiff`
exact gradients/Hessians, and compute the Horvitz–Thompson density and abundance estimators
with combined encounter-rate and detection-function variance (Buckland et al. 2001).
"""
function fit_distance(data::DistanceData;
                      key::Symbol=:half_normal,
                      maxiter::Integer=1000,
                      g_tol::Real=1e-8)
    key in (:half_normal, :hazard_rate, :uniform_cosine) ||
        throw(ArgumentError("key must be :half_normal, :hazard_rate, or :uniform_cosine, got :$key"))
    w = data.truncation
    st = data.survey_type
    starts = if key === :half_normal
        [[log(0.5 * w)], [log(0.25 * w)], [log(0.9 * w)]]
    elseif key === :hazard_rate
        [[log(0.5 * w), log(1.5)], [log(0.35 * w), log(0.5)],
         [log(0.75 * w), log(2.0)], [log(0.95 * w), log(1.5)],
         [log(1.15 * w), log(2.5)]]
    else
        [[0.0], [logit(0.8)], [logit(0.2)]]
    end
    fit = _optimize_mle(_DistNLL(data, key), starts[1]; model=:DistanceModel,
                        restarts=starts[2:end], maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    pa_fn = _DistPaFn(key, st, w)
    p_a = Float64(pa_fn(θ))
    p_a_se = _delta_se(pa_fn, θ, V)
    eff_fn = _DistEffWidthFn(key, st, w)
    eff_val = Float64(eff_fn(θ))
    eff_se = _delta_se(eff_fn, θ, V)
    esw = st === :line ? eff_val : nothing
    esw_se = st === :line ? eff_se : nothing
    edr = st === :point ? eff_val : nothing
    edr_se = st === :point ? eff_se : nothing
    f0 = st === :line ? 1.0 / eff_val : 2.0 / (eff_val^2)
    n_det = data.binned ? sum(data.bin_counts) : length(data.distances)
    L_tot = sum(data.effort)
    covered_area = st === :line ? (2.0 * w * L_tot) : (L_tot * pi * w * w)
    D_hat = n_det / (covered_area * p_a)
    # Encounter-rate variance (Fewster et al. 2009 R2 if >= 2 transects, else Poisson)
    er = n_det / L_tot
    k_tr = length(data.effort)
    cv_er_sq = if k_tr >= 2 && sum(data.transect_counts) == n_det
        var_er = (k_tr / (L_tot^2 * (k_tr - 1))) *
                 sum(data.effort[i]^2 * (data.transect_counts[i] / data.effort[i] - er)^2
                     for i in 1:k_tr)
        var_er / max(er^2, 1e-30)
    else
        1.0 / max(n_det, 1)
    end
    cv_det_sq = isfinite(p_a_se) ? (p_a_se / max(p_a, 1e-30))^2 : NaN
    cv_D = sqrt(cv_er_sq + cv_det_sq)
    D_se = D_hat * cv_D
    # Log-normal 95% confidence interval (Buckland et al. 2001, Eq. 3.72)
    z95 = quantile(Normal(), 0.975)
    C_ln = isfinite(cv_D) ? exp(z95 * sqrt(log1p(cv_D^2))) : NaN
    D_ci = (D_hat / C_ln, D_hat * C_ln)
    N_hat = data.area * D_hat
    N_se = data.area * D_se
    kp = if key === :half_normal
        (; sigma=exp(θ[1]))
    elseif key === :hazard_rate
        (; sigma=exp(θ[1]), shape=1.0 + exp(θ[2]))
    else
        (; a1=logistic(θ[1]))
    end
    pnames = if key === :half_normal
        [:log_sigma]
    elseif key === :hazard_rate
        [:log_sigma, :log_shape_m1]
    else
        [:logit_a1]
    end
    d = length(θ)
    k_est = max(1, d - fit.rank_deficiency)
    return DistanceModel(data, key, θ, V, fit.se, pnames, kp, p_a, p_a_se, esw, esw_se,
                         edr, edr_se, f0, D_hat, D_se, D_ci, N_hat, N_se, er,
                         sqrt(cv_er_sq), sqrt(cv_det_sq), fit.loglik, k_est, n_det,
                         _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, n_det),
                         fit.converged, fit.iterations, fit.gradient_norm,
                         fit.rank_deficiency)
end

"""
    simulate_distance(rng, D, effort, truncation; survey_type=:line, key=:half_normal,
                      sigma=nothing, shape=2.5, a1=0.8, area=1.0) -> NamedTuple
    simulate_distance(D, effort, truncation; seed=1, kwargs...) -> NamedTuple

Simulate line- or point-transect distance-sampling observations by exact rejection sampling
from the specified detection function at true density `D`. Returns
`(; data::DistanceData, true_D, true_pa, true_esw_or_edr, n_detected)`.
"""
function simulate_distance(rng::AbstractRNG, D::Real, effort, truncation::Real;
                           survey_type::Symbol=:line,
                           key::Symbol=:half_normal,
                           sigma::Union{Nothing,Real}=nothing,
                           shape::Real=2.5,
                           a1::Real=0.8,
                           area::Real=1.0)
    (D > 0 && truncation > 0) ||
        throw(MonitoringDomainError(:D, D, "D and truncation must be positive"))
    survey_type in (:line, :point) ||
        throw(ArgumentError("survey_type must be :line or :point"))
    key in (:half_normal, :hazard_rate, :uniform_cosine) ||
        throw(ArgumentError("key must be :half_normal, :hazard_rate, or :uniform_cosine"))
    w = Float64(truncation)
    σ = sigma === nothing ? 0.5 * w : Float64(sigma)
    θ = if key === :half_normal
        [log(σ)]
    elseif key === :hazard_rate
        shape > 1.0 || throw(MonitoringDomainError(:shape, shape, "shape must exceed 1"))
        [log(σ), log(shape - 1.0)]
    else
        (0 < a1 < 1) || throw(MonitoringDomainError(:a1, a1, "a1 must lie in (0, 1)"))
        [logit(a1)]
    end
    eff = effort isa Real ? Float64[Float64(effort)] : collect(Float64, effort)
    dists = Float64[]
    tids = Int[]
    for (k, Lk) in enumerate(eff)
        cov_k = survey_type === :line ? (2.0 * w * Lk) : (Lk * pi * w * w)
        N_k = rand(rng, Poisson(Float64(D) * cov_k))
        for _ in 1:N_k
            x = survey_type === :line ? w * rand(rng) : w * sqrt(rand(rng))
            gx = Float64(_dist_g(x, θ, key, w))
            if rand(rng) < gx
                push!(dists, x)
                push!(tids, k)
            end
        end
    end
    true_pa = Float64(_dist_pa(θ, key, survey_type, w))
    true_eff = survey_type === :line ? w * true_pa : w * sqrt(true_pa)
    data = DistanceData(dists; survey_type, truncation=w, effort=eff, transect_ids=tids,
                        area)
    return (; data, true_D=Float64(D), true_pa, true_esw_or_edr=true_eff,
            n_detected=length(dists))
end

function simulate_distance(D::Real, effort, truncation::Real; seed::Integer=1, kwargs...)
    return simulate_distance(Xoshiro(seed), D, effort, truncation; kwargs...)
end

# ==============================================================================
# 3. Removal / depletion sampling (Zippin 1956; Farnsworth et al. 2002)
# ==============================================================================

"""
    RemovalModel <: AbstractMonitoringFit

Fitted Zippin / Farnsworth multinomial removal-sampling estimator. Stores estimated
abundance `N` (`N_hat`), per-pass capture probability `p`, exact delta-method SEs, total
individuals removed `total_removed`, and `loglik` / `aic` / `aicc`.
"""
struct RemovalModel <: AbstractMonitoringFit
    counts::Vector{Int}
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    N::Float64
    N_se::Float64
    p::Float64
    p_se::Float64
    total_removed::Int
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

function _removal_loglik(counts::Vector{Int}, T_rem::Int,
                         θ::AbstractVector{U}) where {U<:Real}
    R = promote_type(U, Float64)
    K = length(counts)
    N = R(T_rem) + exp(θ[1])
    log_p = _log_logistic(θ[2])
    log_1mp = _log1m_logistic(θ[2])
    ll = loggamma(N + one(R)) - loggamma(N - R(T_rem) + one(R))
    for j in 1:K
        yj = counts[j]
        ll -= loggamma(yj + 1.0)
        ll += yj * ((j - 1) * log_1mp + log_p)
    end
    ll += (N - R(T_rem)) * K * log_1mp
    return ll
end

struct _RemovalNLL
    counts::Vector{Int}
    T_rem::Int
end
(f::_RemovalNLL)(θ::AbstractVector) = -_removal_loglik(f.counts, f.T_rem, θ)

struct _RemovalNatTransform
    T_rem::Int
end
(f::_RemovalNatTransform)(θ::AbstractVector) = [f.T_rem + exp(θ[1]), logistic(θ[2])]

"""
    fit_removal(counts::AbstractVector{<:Integer}; maxiter=1000, g_tol=1e-8) -> RemovalModel

Fit the Zippin (1956) / Farnsworth et al. (2002) multinomial depletion-removal estimator
to a sequence of `K ≥ 2` pass counts `[y_1, ..., y_K]`. Returns [`RemovalModel`](@ref)
with maximum-likelihood abundance `N`, per-pass capture probability `p`, and exact
`ForwardDiff` delta-method standard errors.
"""
function fit_removal(counts::AbstractVector{<:Integer};
                     maxiter::Integer=1000,
                     g_tol::Real=1e-8)
    y = collect(Int, counts)
    length(y) >= 2 ||
        throw(MonitoringDomainError(:counts, y, "removal sampling needs at least 2 passes"))
    all(>=(0), y) ||
        throw(MonitoringDomainError(:counts, y, "removal counts must be nonnegative"))
    T_rem = sum(y)
    T_rem > 0 ||
        throw(MonitoringDomainError(:counts, y, "total removed count must be positive"))
    x0 = [log(max(0.25 * T_rem, 1.0)), logit(0.5)]
    alt = [log(max(0.5 * T_rem, 2.0)), logit(0.3)]
    fit = _optimize_mle(_RemovalNLL(y, T_rem), x0; model=:RemovalModel, restarts=[alt],
                        maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _RemovalNatTransform(T_rem)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    k_est = max(1, 2 - fit.rank_deficiency)
    return RemovalModel(y, θ, V, fit.se, [:log_N_unseen, :logit_p],
                        vals[1], ses[1], vals[2], ses[2], T_rem, fit.loglik, k_est,
                        length(y), _aic(fit.loglik, k_est),
                        _aicc(fit.loglik, k_est, length(y)), fit.converged, fit.iterations,
                        fit.gradient_norm, fit.rank_deficiency)
end

"""
    simulate_removal(rng, N, p, K) -> NamedTuple
    simulate_removal(N, p, K; seed=1) -> NamedTuple

Simulate `K`-pass removal sampling from a closed population of size `N` with per-pass
capture probability `p`. Returns `(; counts, total_removed, remaining)`.
"""
function simulate_removal(rng::AbstractRNG, N::Integer, p::Real, K::Integer)
    (N >= 1 && K >= 2) ||
        throw(MonitoringDomainError(:N, N, "need N >= 1 and K >= 2"))
    (0 < p <= 1) || throw(MonitoringDomainError(:p, p, "p must lie in (0, 1]"))
    rem = Int(N)
    counts = Vector{Int}(undef, K)
    for j in 1:K
        c = rem == 0 ? 0 : rand(rng, Binomial(rem, Float64(p)))
        counts[j] = c
        rem -= c
    end
    return (; counts, total_removed=Int(N) - rem, remaining=rem)
end

function simulate_removal(N::Integer, p::Real, K::Integer; seed::Integer=1)
    return simulate_removal(Xoshiro(seed), N, p, K)
end
