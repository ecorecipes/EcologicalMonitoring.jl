# Capture–mark–recapture (CMR) models:
#   1. Closed-population capture–recapture (Otis et al. 1978: M0, Mt, Mb)
#   2. Cormack–Jolly–Seber (CJS) m-array & arbitrary covariate designs (Lebreton et al. 1992)
#   3. Pradel (1996) temporal-symmetry recruitment & growth-rate model
#   4. Jolly–Seber POPAN open-population super-population model (Schwarz & Arnason 1996)
#   5. 2D Spatial Capture–Recapture (SCR) on a discrete habitat mask (Efford 2004; Royle et al. 2014)

# ==============================================================================
# 1. Closed-population capture–recapture (Otis et al. 1978)
# ==============================================================================

"""
    ClosedCMRModel <: AbstractMonitoringFit

Fitted closed-population capture–recapture model (Otis et al. 1978, *Wildl Monogr* 62):
`:M0` (constant capture probability `p`), `:Mt` (occasion-specific capture probabilities
`p_1, ..., p_K`), or `:Mb` (behavioural trap response with first-capture `p` and recapture
`c`). Stores estimated abundance `N`, delta-method `N_se`, exact 95% profile-likelihood
confidence interval `N_ci`, capture probabilities `p`, optional recapture probability `c`,
and `n_captured` (`M_{t+1}`).
"""
struct ClosedCMRModel <: AbstractMonitoringFit
    model::Symbol
    n_captured::Int
    n_occasions::Int
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    N::Float64
    N_se::Float64
    N_ci::Tuple{Float64, Float64}
    p::Vector{Float64}
    p_se::Vector{Float64}
    c::Union{Nothing, Float64}
    c_se::Union{Nothing, Float64}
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

function _validate_capture_histories(H::AbstractMatrix)
    n, K = size(H)
    (n >= 1 && K >= 2) ||
        throw(
        MonitoringDomainError(
            :histories, size(H),
            "capture history matrix needs >= 1 individual and >= 2 occasions"
        )
    )
    out = Matrix{Int}(undef, n, K)
    for j in 1:K, i in 1:n
        v = H[i, j]
        if v isa Bool
            out[i, j] = v ? 1 : 0
        elseif v isa Integer && (v == 0 || v == 1)
            out[i, j] = Int(v)
        else
            throw(MonitoringDomainError(:histories, v, "capture histories must be 0 or 1"))
        end
    end
    return out
end

struct _ClosedM0NLL
    M::Int
    K::Int
    n_tot::Int
    hist_const::Float64
end
function (f::_ClosedM0NLL)(θ::AbstractVector{T}) where {T <: Real}
    R = promote_type(T, Float64)
    N = R(f.M) + exp(θ[1])
    lp = _log_logistic(θ[2])
    l1mp = _log1m_logistic(θ[2])
    ll = loggamma(N + one(R)) - loggamma(N - R(f.M) + one(R)) + f.hist_const +
        f.n_tot * lp + (R(f.K) * N - R(f.n_tot)) * l1mp
    return -ll
end

struct _ClosedMtNLL
    M::Int
    K::Int
    nj::Vector{Int}
    hist_const::Float64
end
function (f::_ClosedMtNLL)(θ::AbstractVector{T}) where {T <: Real}
    R = promote_type(T, Float64)
    N = R(f.M) + exp(θ[1])
    ll = loggamma(N + one(R)) - loggamma(N - R(f.M) + one(R)) + f.hist_const
    for j in 1:f.K
        lp = _log_logistic(θ[1 + j])
        l1mp = _log1m_logistic(θ[1 + j])
        ll += f.nj[j] * lp + (N - R(f.nj[j])) * l1mp
    end
    return -ll
end

struct _ClosedMbNLL
    M::Int
    K::Int
    sum_Mj::Int
    sum_mj::Int
    hist_const::Float64
end
function (f::_ClosedMbNLL)(θ::AbstractVector{T}) where {T <: Real}
    R = promote_type(T, Float64)
    N = R(f.M) + exp(θ[1])
    lp = _log_logistic(θ[2])
    l1mp = _log1m_logistic(θ[2])
    lc = _log_logistic(θ[3])
    l1mc = _log1m_logistic(θ[3])
    unmarked_trials = R(f.K) * N - R(f.sum_Mj)
    ll = loggamma(N + one(R)) - loggamma(N - R(f.M) + one(R)) + f.hist_const +
        R(f.M) * lp + (unmarked_trials - R(f.M)) * l1mp +
        R(f.sum_mj) * lc + R(f.sum_Mj - f.sum_mj) * l1mc
    return -ll
end

struct _ClosedNatTransform
    M::Int
    model::Symbol
    K::Int
end
function (f::_ClosedNatTransform)(θ::AbstractVector)
    N = f.M + exp(θ[1])
    if f.model === :M0
        return [N, logistic(θ[2])]
    elseif f.model === :Mt
        return vcat(N, logistic.(θ[2:(f.K + 1)]))
    else
        return [N, logistic(θ[2]), logistic(θ[3])]
    end
end

function _closed_profile_ll(
        N::Float64, model::Symbol, M::Int, K::Int, nj::Vector{Int},
        sum_Mj::Int, sum_mj::Int, hist_const::Float64
    )
    N < M && return -Inf
    base = loggamma(N + 1.0) - loggamma(N - M + 1.0) + hist_const
    if model === :M0
        n_tot = sum(nj)
        p = clamp(n_tot / (K * N), 1.0e-12, 1.0 - 1.0e-12)
        return base + _xlogy(n_tot, p) + _xlogy(K * N - n_tot, 1.0 - p)
    elseif model === :Mt
        ll = base
        for j in 1:K
            pj = clamp(nj[j] / N, 1.0e-12, 1.0 - 1.0e-12)
            ll += _xlogy(nj[j], pj) + _xlogy(N - nj[j], 1.0 - pj)
        end
        return ll
    else # :Mb
        unmarked = K * N - sum_Mj
        unmarked < M && return -Inf
        p = clamp(M / unmarked, 1.0e-12, 1.0 - 1.0e-12)
        c = sum_Mj > 0 ? clamp(sum_mj / sum_Mj, 1.0e-12, 1.0 - 1.0e-12) : 0.5
        return base + _xlogy(M, p) + _xlogy(unmarked - M, 1.0 - p) +
            _xlogy(sum_mj, c) + _xlogy(sum_Mj - sum_mj, 1.0 - c)
    end
end

function _closed_profile_ci(
        N_hat::Float64, max_ll::Float64, model::Symbol, M::Int, K::Int,
        nj::Vector{Int}, sum_Mj::Int, sum_mj::Int,
        hist_const::Float64
    )
    thresh = max_ll - 0.5 * quantile(Chisq(1), 0.95)
    # Lower bound in [M, N_hat]
    ll_M = _closed_profile_ll(Float64(M), model, M, K, nj, sum_Mj, sum_mj, hist_const)
    lo = if ll_M >= thresh
        Float64(M)
    else
        a = Float64(M)
        b = N_hat
        for _ in 1:60
            mid = 0.5 * (a + b)
            ll_mid = _closed_profile_ll(mid, model, M, K, nj, sum_Mj, sum_mj, hist_const)
            ll_mid >= thresh ? (b = mid) : (a = mid)
        end
        b
    end
    # Upper bound in [N_hat, Inf)
    a = N_hat
    b = max(N_hat * 2.0, Float64(M) + 10.0)
    limit = max(N_hat * 1.0e4, 1.0e7)
    while b < limit &&
            _closed_profile_ll(b, model, M, K, nj, sum_Mj, sum_mj, hist_const) >= thresh
        b *= 2.0
    end
    hi = if b >= limit
        Inf
    else
        for _ in 1:60
            mid = 0.5 * (a + b)
            ll_mid = _closed_profile_ll(mid, model, M, K, nj, sum_Mj, sum_mj, hist_const)
            ll_mid >= thresh ? (a = mid) : (b = mid)
        end
        a
    end
    return (lo, hi)
end

"""
    fit_closed_cmr(histories::AbstractMatrix; model=:M0, maxiter=1000, g_tol=1e-8) -> ClosedCMRModel

Fit an Otis et al. (1978) closed-population capture–recapture model (`model ∈ (:M0, :Mt,
:Mb)`) to an `n × K` binary capture-history matrix (rows with all zeros are ignored).
Returns [`ClosedCMRModel`](@ref) with maximum-likelihood abundance `N`, exact `ForwardDiff`
delta-method `N_se`, and exact 95% profile-likelihood confidence interval `N_ci`.
"""
function fit_closed_cmr(
        histories::AbstractMatrix;
        model::Symbol = :M0,
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-8
    )
    model in (:M0, :Mt, :Mb) ||
        throw(ArgumentError("model must be :M0, :Mt, or :Mb, got :$model"))
    H_all = _validate_capture_histories(histories)
    n_all, K = size(H_all)
    seen_rows = [i for i in 1:n_all if any(==(1), view(H_all, i, :))]
    M = length(seen_rows)
    M >= 1 || throw(
        MonitoringDomainError(
            :histories, histories,
            "at least one individual must be captured"
        )
    )
    H = H_all[seen_rows, :]
    # Multinomial combinatorial constant -sum_ω log(n_ω!)
    counts_by_hist = Dict{Vector{Int}, Int}()
    for i in 1:M
        h = vec(H[i, :])
        counts_by_hist[h] = get(counts_by_hist, h, 0) + 1
    end
    hist_const = -sum(loggamma(v + 1.0) for v in values(counts_by_hist))
    nj = [sum(view(H, :, j)) for j in 1:K]
    n_tot = sum(nj)
    # First captures u_j and recaptures m_j for Mb
    uj = zeros(Int, K)
    mj = zeros(Int, K)
    for i in 1:M
        first_j = findfirst(==(1), view(H, i, :))
        first_j === nothing && continue
        uj[first_j] += 1
        for j in (first_j + 1):K
            H[i, j] == 1 && (mj[j] += 1)
        end
    end
    Mj = zeros(Int, K)
    for j in 2:K
        Mj[j] = Mj[j - 1] + uj[j - 1]
    end
    sum_Mj = sum(Mj)
    sum_mj = sum(mj)
    if model === :M0
        nll = _ClosedM0NLL(M, K, n_tot, hist_const)
        x0 = [log(max(0.3 * M, 1.0)), logit(_clamp_prob(n_tot / (K * max(1.3 * M, 1.0))))]
        pnames = [:log_N_unseen, :logit_p]
    elseif model === :Mt
        nll = _ClosedMtNLL(M, K, nj, hist_const)
        N0 = 1.3 * M
        x0 = vcat(
            log(max(0.3 * M, 1.0)),
            [logit(_clamp_prob(nj[j] / N0, 0.02)) for j in 1:K]
        )
        pnames = vcat(:log_N_unseen, [Symbol(:logit_p_, j) for j in 1:K])
    else
        nll = _ClosedMbNLL(M, K, sum_Mj, sum_mj, hist_const)
        c0 = sum_Mj > 0 ? _clamp_prob(sum_mj / sum_Mj, 0.05) : 0.3
        x0 = [log(max(0.3 * M, 1.0)), logit(0.3), logit(c0)]
        pnames = [:log_N_unseen, :logit_p, :logit_c]
    end
    alt = copy(x0)
    alt[1] = log(max(1.0 * M, 2.0))
    fit = _optimize_mle(nll, x0; model = :ClosedCMRModel, restarts = [alt], maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _ClosedNatTransform(M, model, K)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    N_hat = vals[1]
    N_se = ses[1]
    N_ci = _closed_profile_ci(
        N_hat, fit.loglik, model, M, K, nj, sum_Mj, sum_mj,
        hist_const
    )
    p_hat = model === :Mt ? vals[2:(K + 1)] : [vals[2]]
    p_se = model === :Mt ? ses[2:(K + 1)] : [ses[2]]
    c_hat = model === :Mb ? vals[3] : nothing
    c_se = model === :Mb ? ses[3] : nothing
    d = length(θ)
    k_est = max(1, d - fit.rank_deficiency)
    return ClosedCMRModel(
        model, M, K, θ, V, fit.se, pnames, N_hat, N_se, N_ci, p_hat,
        p_se, c_hat, c_se, fit.loglik, k_est, M,
        _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, M),
        fit.converged, fit.iterations, fit.gradient_norm,
        fit.rank_deficiency
    )
end

# ==============================================================================
# 2. Cormack–Jolly–Seber (CJS) & m-array (Lebreton et al. 1992)
# ==============================================================================

"""
    MArray(released, recaptures, never_recaptured, n_occasions)

Reduced m-array sufficient statistic for Cormack–Jolly–Seber (CJS) capture–recapture models
(Lebreton et al. 1992, *Ecological Monographs* 62:67–118).

- `released`: length-`(T - 1)` vector `R_i` of individuals released at occasion `i = 1, ..., T - 1`.
- `recaptures`: upper-triangular `(T - 1) × (T - 1)` matrix where entry `(i, j)` (`j ≥ i`)
  is the count of individuals released at occasion `i` and first recaptured at occasion `j + 1`.
- `never_recaptured`: length-`(T - 1)` vector `r_i = R_i - Σ_{j ≥ i} m_{ij}`.
"""
struct MArray
    released::Vector{Int}
    recaptures::Matrix{Int}
    never_recaptured::Vector{Int}
    n_occasions::Int
    function MArray(
            released::AbstractVector{<:Integer},
            recaptures::AbstractMatrix{<:Integer},
            never_recaptured::AbstractVector{<:Integer},
            n_occasions::Integer
        )
        K = Int(n_occasions) - 1
        K >= 1 || throw(
            MonitoringDomainError(
                :n_occasions, n_occasions,
                "need at least 2 occasions"
            )
        )
        R = collect(Int, released)
        M = Matrix{Int}(recaptures)
        nr = collect(Int, never_recaptured)
        (length(R) == K && size(M) == (K, K) && length(nr) == K) ||
            throw(DimensionMismatch("inconsistent m-array dimensions for T = $n_occasions"))
        all(>=(0), R) && all(>=(0), M) && all(>=(0), nr) ||
            throw(MonitoringDomainError(:m_array, R, "m-array counts must be nonnegative"))
        for i in 1:K
            for j in 1:(i - 1)
                M[i, j] == 0 ||
                    throw(
                    MonitoringDomainError(
                        :recaptures, M[i, j],
                        "m-array must be upper-triangular (entry ($i,$j) != 0)"
                    )
                )
            end
            sum(view(M, i, i:K)) + nr[i] == R[i] ||
                throw(
                MonitoringDomainError(
                    :released, R[i],
                    "row $i sum $(sum(view(M, i, i:K)) + nr[i]) != released $(R[i])"
                )
            )
        end
        return new(R, M, nr, Int(n_occasions))
    end
end

function MArray(released::AbstractVector{<:Integer}, recaptures::AbstractMatrix{<:Integer})
    K = length(released)
    size(recaptures) == (K, K) ||
        throw(DimensionMismatch("recaptures must be $(K)×$(K), got $(size(recaptures))"))
    nr = [Int(released[i]) - sum(Int(recaptures[i, j]) for j in i:K) for i in 1:K]
    return MArray(released, recaptures, nr, K + 1)
end

"""
    m_array(histories::AbstractMatrix) -> MArray
    m_array(data::CaptureHistoryData) -> MArray

Compute the reduced CJS [`MArray`](@ref) sufficient statistic from an `n × T` binary
capture-history matrix (or extract it from a [`CaptureHistoryData`](@ref) container).
"""
function m_array(histories::AbstractMatrix)
    H = _validate_capture_histories(histories)
    n, T = size(H)
    K = T - 1
    R = zeros(Int, K)
    M = zeros(Int, K, K)
    for ind in 1:n
        prev = 0
        for t in 1:T
            if H[ind, t] == 1
                if prev > 0
                    M[prev, t - 1] += 1
                end
                if t <= K
                    R[t] += 1
                end
                prev = t
            end
        end
    end
    return MArray(R, M)
end

"""
    CaptureHistoryData(histories; intervals=ones(T - 1))
    CaptureHistoryData(ma::MArray; intervals=ones(ma.n_occasions - 1))
    CaptureHistoryData(released, recaptures; intervals=ones(length(released)))

Immutable container for open-population capture–mark–recapture data, storing optional raw
capture histories, the sufficient [`MArray`](@ref), and positive inter-occasion time
intervals `intervals` (`τ_1, ..., τ_{T-1}`, so survival over interval `t` is `φ_t^{τ_t}`).
"""
struct CaptureHistoryData
    histories::Union{Nothing, Matrix{Int}}
    m_array::MArray
    intervals::Vector{Float64}
    n_occasions::Int
end

function CaptureHistoryData(
        histories::AbstractMatrix;
        intervals::AbstractVector{<:Real} = ones(size(histories, 2) - 1)
    )
    H = _validate_capture_histories(histories)
    T = size(H, 2)
    length(intervals) == T - 1 ||
        throw(DimensionMismatch("intervals must have length $(T - 1), got $(length(intervals))"))
    iv = collect(Float64, intervals)
    all(x -> isfinite(x) && x > 0.0, iv) ||
        throw(
        MonitoringDomainError(
            :intervals, iv,
            "intervals must be positive and finite"
        )
    )
    return CaptureHistoryData(H, m_array(H), iv, T)
end

function CaptureHistoryData(
        ma::MArray;
        intervals::AbstractVector{<:Real} = ones(ma.n_occasions - 1)
    )
    T = ma.n_occasions
    length(intervals) == T - 1 ||
        throw(DimensionMismatch("intervals must have length $(T - 1), got $(length(intervals))"))
    iv = collect(Float64, intervals)
    all(x -> isfinite(x) && x > 0.0, iv) ||
        throw(
        MonitoringDomainError(
            :intervals, iv,
            "intervals must be positive and finite"
        )
    )
    return CaptureHistoryData(nothing, ma, iv, T)
end

function CaptureHistoryData(
        released::AbstractVector{<:Integer},
        recaptures::AbstractMatrix{<:Integer};
        intervals::AbstractVector{<:Real} = ones(length(released))
    )
    return CaptureHistoryData(MArray(released, recaptures); intervals)
end

m_array(data::CaptureHistoryData) = data.m_array

# Compute exact CJS m-array cell probabilities Q[i, j] (j >= i) and never-recaptured χ[i].
function _cjs_cell_probs(
        φ::AbstractVector{T1}, p::AbstractVector{T2},
        intervals::Vector{Float64}
    ) where {T1 <: Real, T2 <: Real}
    K = length(φ)
    R = promote_type(T1, T2, Float64)
    s = Vector{R}(undef, K)
    for k in 1:K
        s[k] = intervals[k] == 1.0 ? R(φ[k]) : R(φ[k])^intervals[k]
    end
    Q = zeros(R, K, K)
    for i in 1:K
        acc = s[i]
        for j in i:K
            if j > i
                acc *= (one(R) - p[j - 1]) * s[j]
            end
            Q[i, j] = acc * p[j]
        end
    end
    χ = Vector{R}(undef, K)
    χ_next = one(R)
    for i in K:-1:1
        χ_i = (one(R) - s[i]) + s[i] * (one(R) - p[i]) * χ_next
        χ[i] = χ_i
        χ_next = χ_i
    end
    return Q, χ
end

# Two-age-class CJS cell probabilities for juvenile releases (first interval uses φ_j,
# subsequent intervals use φ_a) — used by the Integrated Population Model.
function _cjs_age2_loglik(
        ma::MArray, φ_j::T1, φ_a::T2,
        p::T3
    ) where {T1 <: Real, T2 <: Real, T3 <: Real}
    K = ma.n_occasions - 1
    R = promote_type(T1, T2, T3, Float64)
    # Backward χ for adult state (after surviving first interval)
    χ_ad = ones(R, K + 1)
    for i in K:-1:1
        χ_ad[i] = (one(R) - φ_a) + φ_a * (one(R) - p) * χ_ad[i + 1]
    end
    ll = zero(R)
    for i in 1:K
        Ri = ma.released[i]
        Ri == 0 && continue
        ll += loggamma(Ri + 1.0) - loggamma(ma.never_recaptured[i] + 1.0)
        acc = R(φ_j)
        for j in i:K
            if j > i
                acc *= (one(R) - p) * R(φ_a)
            end
            qij = acc * R(p)
            mij = ma.recaptures[i, j]
            if mij > 0
                ll += mij * log(max(qij, R(1.0e-300))) - loggamma(mij + 1.0)
            end
        end
        χ_juv_i = (one(R) - R(φ_j)) + R(φ_j) * (one(R) - R(p)) * χ_ad[i + 1]
        if ma.never_recaptured[i] > 0
            ll += ma.never_recaptured[i] * log(max(χ_juv_i, R(1.0e-300)))
        end
    end
    return ll
end

"""
    cjs_loglikelihood(ma::MArray, φ, p; intervals=ones(ma.n_occasions - 1),
                      include_constant=true) -> Real

Exact AD-safe multinomial m-array log-likelihood for the Cormack–Jolly–Seber (CJS) model
(Lebreton et al. 1992). `φ` is a scalar or length-`(T - 1)` vector of apparent survival
probabilities per unit interval; `p` is a scalar or length-`(T - 1)` vector of recapture
probabilities for occasions `2, ..., T`.
"""
function cjs_loglikelihood(
        ma::MArray, φ, p;
        intervals::Vector{Float64} = ones(ma.n_occasions - 1),
        include_constant::Bool = true
    )
    K = ma.n_occasions - 1
    φv = φ isa Real ? fill(φ, K) : φ
    pv = p isa Real ? fill(p, K) : p
    (length(φv) == K && length(pv) == K) ||
        throw(DimensionMismatch("φ and p must have length $K"))
    Q, χ = _cjs_cell_probs(φv, pv, intervals)
    R = eltype(Q)
    ll = zero(R)
    for i in 1:K
        Ri = ma.released[i]
        Ri == 0 && continue
        include_constant &&
            (ll += loggamma(Ri + 1.0) - loggamma(ma.never_recaptured[i] + 1.0))
        for j in i:K
            mij = ma.recaptures[i, j]
            if mij > 0
                ll += mij * log(max(Q[i, j], R(1.0e-300)))
                include_constant && (ll -= loggamma(mij + 1.0))
            end
        end
        if ma.never_recaptured[i] > 0
            ll += ma.never_recaptured[i] * log(max(χ[i], R(1.0e-300)))
        end
    end
    return ll
end

function _cjs_saturated_loglik(ma::MArray)
    K = ma.n_occasions - 1
    ll = 0.0
    for i in 1:K
        Ri = ma.released[i]
        Ri == 0 && continue
        ll += loggamma(Ri + 1.0) - loggamma(ma.never_recaptured[i] + 1.0)
        for j in i:K
            mij = ma.recaptures[i, j]
            if mij > 0
                ll += mij * log(mij / Ri) - loggamma(mij + 1.0)
            end
        end
        if ma.never_recaptured[i] > 0
            ll += ma.never_recaptured[i] * log(ma.never_recaptured[i] / Ri)
        end
    end
    return ll
end

"""
    CJSModel <: AbstractMonitoringFit

Fitted Cormack–Jolly–Seber (CJS) open-population survival model (Lebreton et al. 1992).
Stores apparent survival estimates `phi` (length `T - 1`), recapture probabilities `p`
(length `T - 1`, occasions `2, ..., T`), exact `ForwardDiff` delta-method SEs (`phi_se`,
`p_se`), saturated multinomial `deviance`, Pearson goodness-of-fit diagnostics `gof`
(`(; chi2, df, p_value, c_hat)`), effective sample size `n_obs = Σ R_i`, `aic`, `aicc`,
and `rank_deficiency` (automatically detecting confounded terminal parameters such as
`φ_{T-1} p_T` in `phi(:time) p(:time)`).
"""
struct CJSModel <: AbstractMonitoringFit
    data::CaptureHistoryData
    phi_design::Matrix{Float64}
    p_design::Matrix{Float64}
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    phi::Vector{Float64}
    phi_se::Vector{Float64}
    p::Vector{Float64}
    p_se::Vector{Float64}
    expected_m_array::Matrix{Float64}
    expected_never::Vector{Float64}
    deviance::Float64
    gof::NamedTuple{(:chi2, :df, :p_value, :c_hat), Tuple{Float64, Int, Float64, Float64}}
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

struct _CJSNLL
    ma::MArray
    intervals::Vector{Float64}
    Xφ::Matrix{Float64}
    Xp::Matrix{Float64}
end
function (f::_CJSNLL)(θ::AbstractVector)
    nφ = size(f.Xφ, 2)
    φ = logistic.(f.Xφ * θ[1:nφ])
    p = logistic.(f.Xp * θ[(nφ + 1):end])
    return -cjs_loglikelihood(f.ma, φ, p; intervals = f.intervals, include_constant = true)
end

struct _CJSNatTransform
    Xφ::Matrix{Float64}
    Xp::Matrix{Float64}
end
function (f::_CJSNatTransform)(θ::AbstractVector)
    nφ = size(f.Xφ, 2)
    return vcat(logistic.(f.Xφ * θ[1:nφ]), logistic.(f.Xp * θ[(nφ + 1):end]))
end

"""
    fit_cjs(data::CaptureHistoryData; phi=:constant, p=:constant,
            maxiter=1000, g_tol=1e-8) -> CJSModel
    fit_cjs(ma::MArray; kwargs...) -> CJSModel
    fit_cjs(histories::AbstractMatrix; kwargs...) -> CJSModel

Fit a Cormack–Jolly–Seber survival model by maximum likelihood on the m-array sufficient
statistic (Lebreton et al. 1992). Each of `phi` and `p` accepts:

- `:constant` (one parameter across all intervals/occasions),
- `:time` (interval- or occasion-specific parameters),
- an `AbstractVector{<:Real}` of length `T - 1` (environmental covariate with intercept,
  e.g. a flood indicator `[0, 1, 1, 0, 0, 0]`), or
- a custom `(T - 1) × q` design matrix.
"""
function fit_cjs(
        data::CaptureHistoryData;
        phi = :constant,
        p = :constant,
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-8
    )
    ma = data.m_array
    K = ma.n_occasions - 1
    Xφ, nφ_names = _build_design_matrix(phi, K, :phi)
    Xp, np_names = _build_design_matrix(p, K, :p)
    nφ = size(Xφ, 2)
    np = size(Xp, 2)
    d = nφ + np
    x0 = zeros(Float64, d)
    x0[1] = logit(0.6)
    x0[nφ + 1] = logit(0.7)
    nll = _CJSNLL(ma, data.intervals, Xφ, Xp)
    fit = _optimize_mle(nll, x0; model = :CJSModel, maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _CJSNatTransform(Xφ, Xp)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    # Mark confounded parameters (projected onto Fisher null space) as NaN SE
    φ_hat = vals[1:K]
    p_hat = vals[(K + 1):(2K)]
    φ_se = ses[1:K]
    p_se = ses[(K + 1):(2K)]
    if fit.rank_deficiency > 0
        J = ForwardDiff.jacobian(tf, θ)
        H = ForwardDiff.hessian(nll, θ)
        F = eigen(Symmetric(0.5 .* (H .+ H')))
        λmax = maximum(abs, F.values; init = 0.0)
        tol = max(1.0e-9, 1.0e-7 * max(λmax, 1.0))
        null_vecs = F.vectors[:, F.values .<= tol]
        for i in 1:K
            gφ = vec(J[i, :])
            gn = norm(gφ)
            if gn > 0 && norm(null_vecs' * gφ) / gn > 1.0e-2
                φ_se[i] = NaN
            end
            gp = vec(J[K + i, :])
            gpn = norm(gp)
            if gpn > 0 && norm(null_vecs' * gp) / gpn > 1.0e-2
                p_se[i] = NaN
            end
        end
    end
    Q, χ = _cjs_cell_probs(φ_hat, p_hat, data.intervals)
    E_m = zeros(Float64, K, K)
    E_nr = zeros(Float64, K)
    chi2 = 0.0
    n_pooled_df = 0
    for i in 1:K
        Ri = ma.released[i]
        Ri == 0 && continue
        E_nr[i] = Ri * χ[i]
        for j in i:K
            E_m[i, j] = Ri * Q[i, j]
        end
        # Row-wise pooling of sparse cells (E < 2.0) following Burnham et al. (1987)
        obs_row = Float64[ma.recaptures[i, j] for j in i:K]
        exp_row = Float64[E_m[i, j] for j in i:K]
        push!(obs_row, Float64(ma.never_recaptured[i]))
        push!(exp_row, E_nr[i])
        pooled_o = Float64[]
        pooled_e = Float64[]
        acc_o = 0.0
        acc_e = 0.0
        for idx in eachindex(obs_row)
            acc_o += obs_row[idx]
            acc_e += exp_row[idx]
            if acc_e >= 2.0
                push!(pooled_o, acc_o)
                push!(pooled_e, acc_e)
                acc_o = 0.0
                acc_e = 0.0
            end
        end
        if acc_e > 0.0
            if isempty(pooled_e)
                push!(pooled_o, acc_o)
                push!(pooled_e, acc_e)
            else
                pooled_o[end] += acc_o
                pooled_e[end] += acc_e
            end
        end
        for idx in eachindex(pooled_e)
            pooled_e[idx] > 0.0 &&
                (chi2 += (pooled_o[idx] - pooled_e[idx])^2 / pooled_e[idx])
        end
        n_pooled_df += max(length(pooled_e) - 1, 0)
    end
    k_est = max(1, d - fit.rank_deficiency)
    gof_df = max(n_pooled_df - k_est, 1)
    gof_p = ccdf(Chisq(gof_df), chi2)
    c_hat = chi2 / gof_df
    dev = max(0.0, 2.0 * (_cjs_saturated_loglik(ma) - fit.loglik))
    n_eff = sum(ma.released)
    pnames = vcat(nφ_names, np_names)
    return CJSModel(
        data, Xφ, Xp, θ, V, fit.se, pnames, φ_hat, φ_se, p_hat, p_se,
        E_m, E_nr, dev, (; chi2, df = gof_df, p_value = gof_p, c_hat),
        fit.loglik, k_est, n_eff, _aic(fit.loglik, k_est),
        _aicc(fit.loglik, k_est, n_eff), fit.converged, fit.iterations,
        fit.gradient_norm, fit.rank_deficiency
    )
end

fit_cjs(ma::MArray; kwargs...) = fit_cjs(CaptureHistoryData(ma); kwargs...)
function fit_cjs(histories::AbstractMatrix; kwargs...)
    return fit_cjs(CaptureHistoryData(histories); kwargs...)
end

"""
    simulate_cjs(rng, newly_marked, φ, p; intervals=ones(length(newly_marked))) -> NamedTuple
    simulate_cjs(newly_marked, φ, p; seed=1, kwargs...) -> NamedTuple

Simulate Cormack–Jolly–Seber capture histories where `newly_marked[t]` unmarked individuals
are released at occasion `t = 1, ..., T - 1` (with `T = length(newly_marked) + 1`),
surviving interval `t` with probability `φ_t^{τ_t}` and recaptured at occasion `t + 1` with
probability `p_t`. Returns `(; data::CaptureHistoryData, histories, m_array)`.
"""
function simulate_cjs(
        rng::AbstractRNG, newly_marked::AbstractVector{<:Integer}, φ, p;
        intervals::AbstractVector{<:Real} = ones(length(newly_marked))
    )
    K = length(newly_marked)
    T = K + 1
    φv = φ isa Real ? fill(Float64(φ), K) : collect(Float64, φ)
    pv = p isa Real ? fill(Float64(p), K) : collect(Float64, p)
    iv = collect(Float64, intervals)
    (length(φv) == K && length(pv) == K && length(iv) == K) ||
        throw(DimensionMismatch("φ, p, and intervals must have length $K"))
    n_tot = sum(newly_marked)
    H = zeros(Int, n_tot, T)
    row = 0
    for cohort in 1:K
        for _ in 1:newly_marked[cohort]
            row += 1
            H[row, cohort] = 1
            alive = true
            for t in cohort:K
                s_t = φv[t]^iv[t]
                if rand(rng) > s_t
                    alive = false
                    break
                end
                if alive && rand(rng) < pv[t]
                    H[row, t + 1] = 1
                end
            end
        end
    end
    data = CaptureHistoryData(H; intervals = iv)
    return (; data, histories = H, m_array = data.m_array)
end

function simulate_cjs(
        newly_marked::AbstractVector{<:Integer}, φ, p; seed::Integer = 1,
        kwargs...
    )
    return simulate_cjs(Xoshiro(seed), newly_marked, φ, p; kwargs...)
end

# ==============================================================================
# 3. Pradel (1996) temporal-symmetry model
# ==============================================================================

"""
    PradelModel <: AbstractMonitoringFit

Fitted Pradel (1996, *Biometrics* 52:703–709) temporal-symmetry capture–recapture model
jointly estimating apparent survival `phi` (`T - 1`), per-capita recruitment `f` (`T - 1`),
capture probability `p` (`T`), realized population growth rate `lambda = phi + f`, and
seniority probability `gamma = phi / lambda`, all with exact `ForwardDiff` delta-method SEs.
"""
struct PradelModel <: AbstractMonitoringFit
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    phi::Vector{Float64}
    phi_se::Vector{Float64}
    f::Vector{Float64}
    f_se::Vector{Float64}
    p::Vector{Float64}
    p_se::Vector{Float64}
    lambda::Vector{Float64}
    lambda_se::Vector{Float64}
    gamma::Vector{Float64}
    gamma_se::Vector{Float64}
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

struct _PradelCounts
    T::Int
    n::Int
    first::Vector{Int}
    last::Vector{Int}
    caught::Vector{Int}
    missed::Vector{Int}
    alive::Vector{Int}
end

function _pradel_sufficient_counts(H::Matrix{Int})
    n_all, T = size(H)
    fst = zeros(Int, T)
    lst = zeros(Int, T)
    caught = zeros(Int, T)
    missed = zeros(Int, T)
    alive = zeros(Int, T - 1)
    n = 0
    for i in 1:n_all
        e = findfirst(==(1), view(H, i, :))
        e === nothing && continue
        l = findlast(==(1), view(H, i, :))
        l === nothing && continue
        n += 1
        fst[e] += 1
        lst[l] += 1
        for t in e:l
            if H[i, t] == 1
                caught[t] += 1
            else
                missed[t] += 1
            end
            t < l && (alive[t] += 1)
        end
    end
    n >= 1 || throw(MonitoringDomainError(:histories, H, "no captures observed"))
    return _PradelCounts(T, n, fst, lst, caught, missed, alive)
end

function _pradel_loglik(
        pc::_PradelCounts, φ::AbstractVector{T1}, f::AbstractVector{T2},
        p::AbstractVector{T3}
    ) where {T1 <: Real, T2 <: Real, T3 <: Real}
    T = pc.T
    R = promote_type(T1, T2, T3, Float64)
    χ = ones(R, T)
    for t in (T - 1):-1:1
        χ[t] = (one(R) - φ[t]) + φ[t] * (one(R) - p[t + 1]) * χ[t + 1]
    end
    ξ = ones(R, T)
    logN = zeros(R, T)
    for t in 2:T
        λ = φ[t - 1] + f[t - 1]
        γ = φ[t - 1] / λ
        ξ[t] = (one(R) - γ) + γ * (one(R) - p[t - 1]) * ξ[t - 1]
        logN[t] = logN[t - 1] + log(λ)
    end
    m = maximum(logN)
    D = zero(R)
    for t in 1:T
        D += exp(logN[t] - m) * ξ[t] * p[t]
    end
    ll = -pc.n * (m + log(max(D, R(1.0e-300))))
    for t in 1:T
        ll += _xlogy(pc.first[t], ξ[t]) + pc.first[t] * logN[t]
        ll += _xlogy(pc.last[t], χ[t])
        ll += _xlogy(pc.caught[t], p[t]) + _xlogy(pc.missed[t], one(R) - p[t])
        t < T && (ll += _xlogy(pc.alive[t], φ[t]))
    end
    return ll
end

struct _PradelNLL
    pc::_PradelCounts
    Xφ::Matrix{Float64}
    Xf::Matrix{Float64}
    Xp::Matrix{Float64}
end
function (fn::_PradelNLL)(θ::AbstractVector)
    nφ = size(fn.Xφ, 2)
    nf = size(fn.Xf, 2)
    φ = logistic.(fn.Xφ * θ[1:nφ])
    f = exp.(fn.Xf * θ[(nφ + 1):(nφ + nf)])
    p = logistic.(fn.Xp * θ[(nφ + nf + 1):end])
    return -_pradel_loglik(fn.pc, φ, f, p)
end

struct _PradelNatTransform
    Xφ::Matrix{Float64}
    Xf::Matrix{Float64}
    Xp::Matrix{Float64}
end
function (fn::_PradelNatTransform)(θ::AbstractVector)
    nφ = size(fn.Xφ, 2)
    nf = size(fn.Xf, 2)
    φ = logistic.(fn.Xφ * θ[1:nφ])
    f = exp.(fn.Xf * θ[(nφ + 1):(nφ + nf)])
    p = logistic.(fn.Xp * θ[(nφ + nf + 1):end])
    λ = φ .+ f
    γ = φ ./ λ
    return vcat(φ, f, p, λ, γ)
end

"""
    fit_pradel(histories::AbstractMatrix; phi=:constant, f=:constant, p=:constant,
               maxiter=1000, g_tol=1e-8) -> PradelModel

Fit the Pradel (1996) temporal-symmetry model to an `n × T` binary capture-history matrix
using logit links for `phi` and `p`, and a log link for per-capita recruitment `f`.
"""
function fit_pradel(
        histories::AbstractMatrix;
        phi = :constant,
        f = :constant,
        p = :constant,
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-8
    )
    H = _validate_capture_histories(histories)
    T = size(H, 2)
    T >= 3 ||
        throw(
        MonitoringDomainError(
            :histories, T,
            "Pradel model requires T >= 3 occasions"
        )
    )
    pc = _pradel_sufficient_counts(H)
    Xφ, nφ_names = _build_design_matrix(phi, T - 1, :phi)
    Xf, nf_names = _build_design_matrix(f, T - 1, :f)
    Xp, np_names = _build_design_matrix(p, T, :p)
    nφ = size(Xφ, 2)
    nf = size(Xf, 2)
    np = size(Xp, 2)
    d = nφ + nf + np
    x0 = zeros(Float64, d)
    x0[1] = logit(0.6)
    x0[nφ + 1] = log(0.4)
    x0[nφ + nf + 1] = logit(0.6)
    fit = _optimize_mle(_PradelNLL(pc, Xφ, Xf, Xp), x0; model = :PradelModel, maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _PradelNatTransform(Xφ, Xf, Xp)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    K = T - 1
    φ_hat, φ_se = vals[1:K], ses[1:K]
    f_hat, f_se = vals[(K + 1):(2K)], ses[(K + 1):(2K)]
    p_hat, p_se = vals[(2K + 1):(2K + T)], ses[(2K + 1):(2K + T)]
    λ_hat, λ_se = vals[(2K + T + 1):(3K + T)], ses[(2K + T + 1):(3K + T)]
    γ_hat, γ_se = vals[(3K + T + 1):(4K + T)], ses[(3K + T + 1):(4K + T)]
    k_est = max(1, d - fit.rank_deficiency)
    pnames = vcat(nφ_names, nf_names, np_names)
    return PradelModel(
        θ, V, fit.se, pnames, φ_hat, φ_se, f_hat, f_se, p_hat, p_se,
        λ_hat, λ_se, γ_hat, γ_se, fit.loglik, k_est, pc.n,
        _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, pc.n),
        fit.converged, fit.iterations, fit.gradient_norm,
        fit.rank_deficiency
    )
end

# ==============================================================================
# 4. Jolly–Seber POPAN model (Schwarz & Arnason 1996)
# ==============================================================================

"""
    POPANModel <: AbstractMonitoringFit

Fitted Schwarz & Arnason (1996, *Biometrics* 52:860–873) Jolly–Seber POPAN open-population
model. Estimates super-population size `N`, entry probabilities `b` (length `T`, summing to
1), apparent survival `phi` (`T - 1`), capture probabilities `p` (`T`), derived occasion
abundances `N_t` and net entries `B_t = N b_t`, with exact `ForwardDiff` delta-method SEs.
"""
struct POPANModel <: AbstractMonitoringFit
    n_captured::Int
    n_occasions::Int
    intervals::Vector{Float64}
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    N::Float64
    N_se::Float64
    phi::Vector{Float64}
    phi_se::Vector{Float64}
    p::Vector{Float64}
    p_se::Vector{Float64}
    b::Vector{Float64}
    b_se::Vector{Float64}
    N_t::Vector{Float64}
    B_t::Vector{Float64}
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

struct _POPANData
    seen::Matrix{Bool}
    counts::Vector{Int}
    u::Int
    T::Int
    intervals::Vector{Float64}
    hist_const::Float64
end

function _popan_unpack(
        θ::AbstractVector{U}, T::Int, u::Int, Xφ::Matrix{Float64},
        Xp::Matrix{Float64}, entry_time::Bool
    ) where {U <: Real}
    R = promote_type(U, Float64)
    nφ = size(Xφ, 2)
    np = size(Xp, 2)
    nb = entry_time ? T - 1 : 1
    φ = logistic.(Xφ * θ[1:nφ])
    p = logistic.(Xp * θ[(nφ + 1):(nφ + np)])
    ηb = θ[(nφ + np + 1):(nφ + np + nb)]
    logits_b = Vector{R}(undef, T)
    logits_b[1] = zero(R)
    for t in 2:T
        logits_b[t] = entry_time ? R(ηb[t - 1]) : R(ηb[1])
    end
    lse = logsumexp(logits_b)
    b = exp.(logits_b .- lse)
    N = R(u) + exp(θ[nφ + np + nb + 1])
    return φ, p, b, N
end

function _popan_loglik(
        pd::_POPANData, θ::AbstractVector{U}, Xφ::Matrix{Float64},
        Xp::Matrix{Float64}, entry_time::Bool
    ) where {U <: Real}
    R = promote_type(U, Float64)
    T = pd.T
    φ, p, b, N = _popan_unpack(θ, T, pd.u, Xφ, Xp, entry_time)
    s = [pd.intervals[t] == 1.0 ? φ[t] : φ[t]^pd.intervals[t] for t in 1:(T - 1)]
    ψ = Vector{R}(undef, T)
    ψ[1] = b[1]
    for t in 1:(T - 1)
        ψ[t + 1] = ψ[t] * (one(R) - p[t]) * s[t] + b[t + 1]
    end
    χ = ones(R, T)
    for t in (T - 1):-1:1
        χ[t] = (one(R) - s[t]) + s[t] * (one(R) - p[t + 1]) * χ[t + 1]
    end
    p_ever = zero(R)
    for t in 1:T
        p_ever += ψ[t] * p[t]
    end
    p0 = one(R) - p_ever
    p0 <= zero(R) && return R(-Inf)
    ll = loggamma(N + one(R)) - loggamma(N - R(pd.u) + one(R)) + pd.hist_const +
        (N - R(pd.u)) * log(p0)
    S = pd.seen
    for r in eachindex(pd.counts)
        f = findfirst(view(S, r, :))
        l = findlast(view(S, r, :))
        (f === nothing || l === nothing) && continue
        lp = log(max(ψ[f], R(1.0e-300))) + log(max(p[f], R(1.0e-300))) +
            log(max(χ[l], R(1.0e-300)))
        for t in f:(l - 1)
            lp += log(max(s[t], R(1.0e-300)))
            lp += S[r, t + 1] ? log(max(p[t + 1], R(1.0e-300))) :
                log(max(one(R) - p[t + 1], R(1.0e-300)))
        end
        ll += pd.counts[r] * lp
    end
    return ll
end

struct _POPANNLL
    pd::_POPANData
    Xφ::Matrix{Float64}
    Xp::Matrix{Float64}
    entry_time::Bool
end
(f::_POPANNLL)(θ::AbstractVector) = -_popan_loglik(f.pd, θ, f.Xφ, f.Xp, f.entry_time)

struct _POPANNatTransform
    T::Int
    u::Int
    Xφ::Matrix{Float64}
    Xp::Matrix{Float64}
    entry_time::Bool
end
function (f::_POPANNatTransform)(θ::AbstractVector)
    φ, p, b, N = _popan_unpack(θ, f.T, f.u, f.Xφ, f.Xp, f.entry_time)
    return vcat(N, φ, p, b)
end

"""
    fit_popan(histories::AbstractMatrix; phi=:constant, p=:constant, entry=:time,
              intervals=ones(size(histories, 2) - 1), maxiter=1000, g_tol=1e-8) -> POPANModel

Fit the Schwarz & Arnason (1996) Jolly–Seber POPAN model to an `n × T` (`T ≥ 3`) binary
capture-history matrix. `entry` may be `:time` (separate entry probabilities `b_t`) or
`:constant` (`b_2 = ... = b_T`).
"""
function fit_popan(
        histories::AbstractMatrix;
        phi = :constant,
        p = :constant,
        entry::Symbol = :time,
        intervals::AbstractVector{<:Real} = ones(size(histories, 2) - 1),
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-8
    )
    entry in (:constant, :time) ||
        throw(ArgumentError("entry must be :constant or :time, got :$entry"))
    H = _validate_capture_histories(histories)
    n_all, T = size(H)
    T >= 3 || throw(MonitoringDomainError(:histories, T, "POPAN requires T >= 3 occasions"))
    length(intervals) == T - 1 ||
        throw(DimensionMismatch("intervals must have length $(T - 1)"))
    iv = collect(Float64, intervals)
    pooled = Dict{Vector{Bool}, Int}()
    order = Vector{Vector{Bool}}()
    for i in 1:n_all
        h = Bool[H[i, t] == 1 for t in 1:T]
        any(h) || continue
        haskey(pooled, h) || push!(order, h)
        pooled[h] = get(pooled, h, 0) + 1
    end
    isempty(order) &&
        throw(MonitoringDomainError(:histories, H, "no captured individuals"))
    S = Matrix{Bool}(undef, length(order), T)
    for (r, h) in enumerate(order)
        S[r, :] .= h
    end
    counts = [pooled[h] for h in order]
    u = sum(counts)
    hist_const = -sum(loggamma(c + 1.0) for c in counts)
    pd = _POPANData(S, counts, u, T, iv, hist_const)
    Xφ, nφ_names = _build_design_matrix(phi, T - 1, :phi)
    Xp, np_names = _build_design_matrix(p, T, :p)
    entry_time = entry === :time
    nφ = size(Xφ, 2)
    np = size(Xp, 2)
    nb = entry_time ? T - 1 : 1
    d = nφ + np + nb + 1
    x0 = zeros(Float64, d)
    x0[1] = logit(0.65)
    x0[nφ + 1] = logit(0.5)
    x0[d] = log(max(0.35 * u, 2.0))
    fit = _optimize_mle(
        _POPANNLL(pd, Xφ, Xp, entry_time), x0; model = :POPANModel,
        maxiter, g_tol
    )
    θ = fit.coef
    V = fit.vcov
    tf = _POPANNatTransform(T, u, Xφ, Xp, entry_time)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    K = T - 1
    N_hat, N_se = vals[1], ses[1]
    φ_hat, φ_se = vals[2:(1 + K)], ses[2:(1 + K)]
    p_hat, p_se = vals[(2 + K):(1 + K + T)], ses[(2 + K):(1 + K + T)]
    b_hat, b_se = vals[(2 + K + T):(1 + K + 2T)], ses[(2 + K + T):(1 + K + 2T)]
    B_t = N_hat .* b_hat
    N_t = Vector{Float64}(undef, T)
    N_t[1] = B_t[1]
    for t in 1:(T - 1)
        N_t[t + 1] = N_t[t] * (φ_hat[t]^iv[t]) + B_t[t + 1]
    end
    b_names = entry_time ? [Symbol(:mlogit_b_, t) for t in 2:T] : [:mlogit_b]
    pnames = vcat(nφ_names, np_names, b_names, :log_N_unseen)
    k_est = max(1, d - fit.rank_deficiency)
    return POPANModel(
        u, T, iv, θ, V, fit.se, pnames, N_hat, N_se, φ_hat, φ_se, p_hat,
        p_se, b_hat, b_se, N_t, B_t, fit.loglik, k_est, u,
        _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, u), fit.converged,
        fit.iterations, fit.gradient_norm, fit.rank_deficiency
    )
end

# ==============================================================================
# 5. 2D Spatial Capture–Recapture (SCR) (Efford 2004; Royle et al. 2014)
# ==============================================================================

"""
    make_scr_mask(traps::AbstractMatrix; buffer::Real, spacing::Real) -> NamedTuple

Construct a regular 2D habitat state-space mask covering the bounding box of `traps`
(`J × 2`) expanded by `buffer` in all directions with grid cell width `spacing`. Returns
`(; mask, pixel_area, n_pixels, total_area)`.
"""
function make_scr_mask(traps::AbstractMatrix{<:Real}; buffer::Real, spacing::Real)
    size(traps, 2) == 2 ||
        throw(DimensionMismatch("traps must be J × 2, got $(size(traps))"))
    (buffer >= 0 && spacing > 0) ||
        throw(
        MonitoringDomainError(
            :spacing, spacing,
            "buffer must be >= 0 and spacing must be > 0"
        )
    )
    xmin, xmax = extrema(view(traps, :, 1))
    ymin, ymax = extrema(view(traps, :, 2))
    xs = collect((xmin - buffer + 0.5 * spacing):spacing:(xmax + buffer))
    ys = collect((ymin - buffer + 0.5 * spacing):spacing:(ymax + buffer))
    M = length(xs) * length(ys)
    mask = Matrix{Float64}(undef, M, 2)
    idx = 0
    for y in ys, x in xs
        idx += 1
        mask[idx, 1] = x
        mask[idx, 2] = y
    end
    pa = Float64(spacing)^2
    return (; mask, pixel_area = pa, n_pixels = M, total_area = M * pa)
end

"""
    SCRData(captures, traps, mask, pixel_area; n_occasions=nothing)

Immutable container for 2D Spatial Capture–Recapture (SCR) proximity-detector data
(Efford 2004, *Oikos* 106:598–610; Borchers & Efford 2008, *Biometrics* 64:377–385; Royle
et al. 2014).

- `captures`: either an `n × J × K` binary 0/1 array (individuals × traps × occasions) or
  an `n × J` matrix of binomial capture counts across `n_occasions` occasions.
- `traps`: `J × 2` matrix of trap coordinates `(x_j, y_j)`.
- `mask`: `M × 2` matrix of discrete habitat state-space pixel centroids `s_m`.
- `pixel_area`: area `ΔA` of each habitat pixel (in the squared units of `traps`/`mask`).
"""
struct SCRData
    capture_counts::Matrix{Int}
    traps::Matrix{Float64}
    mask::Matrix{Float64}
    pixel_area::Float64
    n_occasions::Int
    dist2::Matrix{Float64} # M × J squared distances
end

function _scr_dist2(mask::Matrix{Float64}, traps::Matrix{Float64})
    M = size(mask, 1)
    J = size(traps, 1)
    D2 = Matrix{Float64}(undef, M, J)
    for j in 1:J, m in 1:M
        dx = mask[m, 1] - traps[j, 1]
        dy = mask[m, 2] - traps[j, 2]
        D2[m, j] = dx * dx + dy * dy
    end
    return D2
end

function SCRData(
        captures::AbstractArray{<:Integer, 3}, traps::AbstractMatrix{<:Real},
        mask::AbstractMatrix{<:Real}, pixel_area::Real
    )
    n, J, K = size(captures)
    (J >= 1 && K >= 1) ||
        throw(
        MonitoringDomainError(
            :captures, size(captures),
            "need >= 1 trap and >= 1 occasion"
        )
    )
    all(x -> x == 0 || x == 1, captures) ||
        throw(
        MonitoringDomainError(
            :captures, captures,
            "3D captures array entries must be 0 or 1"
        )
    )
    counts = dropdims(sum(captures; dims = 3); dims = 3)
    return SCRData(counts, traps, mask, pixel_area; n_occasions = K)
end

function SCRData(
        capture_counts::AbstractMatrix{<:Integer}, traps::AbstractMatrix{<:Real},
        mask::AbstractMatrix{<:Real}, pixel_area::Real;
        n_occasions::Integer
    )
    n_raw, J = size(capture_counts)
    (size(traps) == (J, 2)) ||
        throw(DimensionMismatch("traps must be $(J)×2, got $(size(traps))"))
    (size(mask, 2) == 2 && size(mask, 1) >= 1) ||
        throw(DimensionMismatch("mask must be M×2 with M >= 1, got $(size(mask))"))
    (pixel_area > 0 && isfinite(pixel_area)) ||
        throw(MonitoringDomainError(:pixel_area, pixel_area, "pixel_area must be positive"))
    n_occasions >= 1 ||
        throw(MonitoringDomainError(:n_occasions, n_occasions, "n_occasions must be >= 1"))
    all(x -> 0 <= x <= n_occasions, capture_counts) ||
        throw(
        MonitoringDomainError(
            :capture_counts, capture_counts,
            "capture counts must lie in 0:$n_occasions"
        )
    )
    # Keep only detected individuals (at least one capture)
    kept = [i for i in 1:n_raw if sum(view(capture_counts, i, :)) > 0]
    isempty(kept) &&
        throw(
        MonitoringDomainError(
            :capture_counts, capture_counts,
            "at least one individual must be detected"
        )
    )
    Y = Matrix{Int}(capture_counts[kept, :])
    T_mat = Matrix{Float64}(traps)
    M_mat = Matrix{Float64}(mask)
    return SCRData(
        Y, T_mat, M_mat, Float64(pixel_area), Int(n_occasions),
        _scr_dist2(M_mat, T_mat)
    )
end

"""
    SCRModel <: AbstractMonitoringFit

Fitted 2D Spatial Capture–Recapture (SCR) model with half-normal encounter probability
`p_{ij}(s) = 1 - exp(-g_0 exp(-d(s, x_j)^2 / (2 σ^2)))` integrated over the discrete state
space mask (Efford 2004; Borchers & Efford 2008; Royle et al. 2014). Estimates spatial
density `density` (`D̂`), baseline encounter hazard `g0`, spatial scale `sigma`, effective
sampling area `esa`, expected abundance over the mask `N_mask`, and `ForwardDiff`
observed-information standard errors.
"""
struct SCRModel <: AbstractMonitoringFit
    data::SCRData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    density::Float64
    density_se::Float64
    g0::Float64
    g0_se::Float64
    sigma::Float64
    sigma_se::Float64
    esa::Float64
    esa_se::Float64
    N_mask::Float64
    n_detected::Int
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

function _scr_esa(
        D2::Matrix{Float64}, pixel_area::Float64, K::Int, g0::T,
        σ::T
    ) where {T <: Real}
    M, J = size(D2)
    inv2s2 = inv(2.0 * σ * σ)
    esa = zero(T)
    for m in 1:M
        h_sum = zero(T)
        for j in 1:J
            h_sum += g0 * exp(-D2[m, j] * inv2s2)
        end
        p_det = -expm1(-K * h_sum)
        esa += pixel_area * p_det
    end
    return esa
end

function _scr_loglik(
        data::SCRData, θ::AbstractVector{U},
        comb_const::Float64
    ) where {U <: Real}
    R = promote_type(U, Float64)
    D = exp(θ[1])
    g0 = exp(θ[2])
    σ = exp(θ[3])
    Y = data.capture_counts
    D2 = data.dist2
    n, J = size(Y)
    M = size(D2, 1)
    K = data.n_occasions
    inv2s2 = inv(2.0 * σ * σ)
    log_p = Matrix{R}(undef, M, J)
    h_mat = Matrix{R}(undef, M, J)
    esa = zero(R)
    for m in 1:M
        h_sum = zero(R)
        for j in 1:J
            h = g0 * exp(-D2[m, j] * inv2s2)
            h_mat[m, j] = h
            h_sum += h
            # log(1 - exp(-h)) using numerically exact log1mexp(-h)
            log_p[m, j] = h > R(1.0e-300) ? log1mexp(-h) : R(-700.0)
        end
        esa += data.pixel_area * (-expm1(-K * h_sum))
    end
    esa <= zero(R) && return R(-Inf)
    # Borchers & Efford (2008, Eq. 5): Poisson 1/n! cancels multinomial n!,
    # leaving -sum_h log(n_h!) + sum_{i,j} log binomial(K, y_ij) in comb_const.
    ll = n * log(D) - D * esa + comb_const
    log_dA = log(data.pixel_area)
    buf = Vector{R}(undef, M)
    for i in 1:n
        for m in 1:M
            lp = log_dA
            for j in 1:J
                yij = Y[i, j]
                if yij > 0
                    lp += yij * log_p[m, j]
                end
                if K > yij
                    lp -= (K - yij) * h_mat[m, j]
                end
            end
            buf[m] = lp
        end
        ll += logsumexp(buf)
    end
    return ll
end

struct _SCRNLL
    data::SCRData
    comb_const::Float64
end
(f::_SCRNLL)(θ::AbstractVector) = -_scr_loglik(f.data, θ, f.comb_const)

struct _SCRNatTransform
    D2::Matrix{Float64}
    pixel_area::Float64
    K::Int
end
function (f::_SCRNatTransform)(θ::AbstractVector)
    D = exp(θ[1])
    g0 = exp(θ[2])
    σ = exp(θ[3])
    esa = _scr_esa(f.D2, f.pixel_area, f.K, g0, σ)
    return [D, g0, σ, esa]
end

"""
    fit_scr(data::SCRData; init=nothing, maxiter=1000, g_tol=1e-7) -> SCRModel

Fit the 2D half-normal Spatial Capture–Recapture model (Efford 2004; Borchers & Efford 2008)
by full Poisson-process maximum likelihood over the discrete state-space habitat mask using
exact `ForwardDiff` gradients and observed Fisher information.
"""
function fit_scr(
        data::SCRData;
        init::Union{Nothing, AbstractVector{<:Real}} = nothing,
        maxiter::Integer = 1000,
        g_tol::Real = 1.0e-7
    )
    Y = data.capture_counts
    n, J = size(Y)
    K = data.n_occasions
    binom_const = 0.0
    for j in 1:J, i in 1:n
        yij = Y[i, j]
        binom_const += loggamma(K + 1.0) - loggamma(yij + 1.0) - loggamma(K - yij + 1.0)
    end
    hist_counts = Dict{Vector{Int}, Int}()
    for i in 1:n
        row = vec(Y[i, :])
        hist_counts[row] = get(hist_counts, row, 0) + 1
    end
    multinom_denom = 0.0
    for c in values(hist_counts)
        c > 1 && (multinom_denom += loggamma(c + 1.0))
    end
    comb_const = binom_const - multinom_denom
    # Data-driven starting scale from trap spacing / recap movement
    trap_span = max(
        maximum(data.traps[:, 1]) - minimum(data.traps[:, 1]),
        maximum(data.traps[:, 2]) - minimum(data.traps[:, 2]), 1.0
    )
    σ0 = 0.25 * trap_span
    total_area = size(data.mask, 1) * data.pixel_area
    D0 = max(n / (0.5 * total_area), 1.0e-4)
    x0 = init === nothing ? [log(D0), log(0.25), log(σ0)] : collect(Float64, init)
    alt = [log(D0 * 1.5), log(0.15), log(0.15 * trap_span)]
    fit = _optimize_mle(
        _SCRNLL(data, comb_const), x0; model = :SCRModel, restarts = [alt],
        maxiter, g_tol
    )
    θ = fit.coef
    V = fit.vcov
    tf = _SCRNatTransform(data.dist2, data.pixel_area, K)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    k_est = max(1, 3 - fit.rank_deficiency)
    return SCRModel(
        data, θ, V, fit.se, [:log_D, :log_g0, :log_sigma],
        vals[1], ses[1], vals[2], ses[2], vals[3], ses[3], vals[4], ses[4],
        vals[1] * total_area, n, fit.loglik, k_est, n,
        _aic(fit.loglik, k_est), _aicc(fit.loglik, k_est, n),
        fit.converged, fit.iterations, fit.gradient_norm, fit.rank_deficiency
    )
end

"""
    simulate_scr(rng, traps, mask, pixel_area, K, D, g0, sigma) -> NamedTuple
    simulate_scr(traps, mask, pixel_area, K, D, g0, sigma; seed=1) -> NamedTuple

Simulate a 2D Spatial Capture–Recapture proximity-detector survey over `K` occasions on a
habitat state-space `mask` (`M × 2`, each pixel of area `pixel_area`) at true density `D`,
baseline encounter hazard `g0`, and spatial scale `sigma`. Returns
`(; data::SCRData, activity_centers, N_true, n_detected, captures)`.
"""
function simulate_scr(
        rng::AbstractRNG, traps::AbstractMatrix{<:Real},
        mask::AbstractMatrix{<:Real}, pixel_area::Real, K::Integer,
        D::Real, g0::Real, sigma::Real
    )
    (D > 0 && g0 > 0 && sigma > 0 && pixel_area > 0 && K >= 1) ||
        throw(
        MonitoringDomainError(
            :scr_params, (D, g0, sigma),
            "D, g0, sigma, pixel_area must be positive and K >= 1"
        )
    )
    M = size(mask, 1)
    J = size(traps, 1)
    total_area = M * Float64(pixel_area)
    N_true = max(1, rand(rng, Poisson(Float64(D) * total_area)))
    pix = rand(rng, 1:M, N_true)
    centers = Matrix{Float64}(mask[pix, :])
    inv2s2 = 1.0 / (2.0 * Float64(sigma)^2)
    caps = zeros(Int, N_true, J, K)
    for i in 1:N_true
        sx, sy = centers[i, 1], centers[i, 2]
        for j in 1:J
            d2 = (sx - traps[j, 1])^2 + (sy - traps[j, 2])^2
            pij = -expm1(-Float64(g0) * exp(-d2 * inv2s2))
            for k in 1:K
                caps[i, j, k] = rand(rng) < pij ? 1 : 0
            end
        end
    end
    detected = [i for i in 1:N_true if sum(view(caps, i, :, :)) > 0]
    isempty(detected) &&
        throw(
        DesignError(
            :simulate_scr,
            "no individuals were detected in simulated SCR survey"
        )
    )
    data = SCRData(caps[detected, :, :], traps, mask, pixel_area)
    return (;
        data, activity_centers = centers, detected_indices = detected, N_true,
        n_detected = length(detected), captures = caps[detected, :, :],
    )
end

function simulate_scr(
        traps::AbstractMatrix{<:Real}, mask::AbstractMatrix{<:Real},
        pixel_area::Real, K::Integer, D::Real, g0::Real, sigma::Real;
        seed::Integer = 1
    )
    return simulate_scr(Xoshiro(seed), traps, mask, pixel_area, K, D, g0, sigma)
end
