# Integrated Population Models (IPM) fusing count time series, capture–recapture
# (adult and optional juvenile m-arrays), and productivity / brood counts
# (Besbeas et al. 2002, Biometrics 58:540–547; Schaub & Kéry 2021).

"""
    IntegratedPopulationData(; counts, adult_cmr=nothing, juvenile_cmr=nothing,
                             broods=nothing, offspring=nothing,
                             fecundity_scale=0.5, count_model=:poisson,
                             breeding_stages=:all)

Immutable container fusing three ecological monitoring data streams over `T ≥ 3` years into
an Integrated Population Model (Besbeas et al. 2002; Schaub & Kéry 2021):

1. `counts`: length-`T` vector of population counts (`missing` allowed), modelled around
   stage-structured latent abundance `N_t = N_{1,t} + N_{2,t}` under `count_model`
   (`:poisson`, `:normal`, or `:lognormal`).
2. `adult_cmr`: optional [`MArray`](@ref) (or `CaptureHistoryData` / binary capture-history
   matrix) of adult releases over `T` occasions, informing adult survival `φ_a` and
   recapture probability `p_cmr`.
3. `juvenile_cmr`: optional [`MArray`](@ref) (or `CaptureHistoryData` / binary matrix) of
   juvenile releases over `T` occasions (first-year survival `φ_j`, subsequent adult
   survival `φ_a`). If omitted, `φ_j` is still identifiable via joint fusion with counts
   and productivity.
4. `broods` & `offspring`: optional length-`T` integer vectors giving surveyed broods `R_t`
   and total young `J_t ~ Poisson(R_t f)` informing per-capita fecundity `f`.

Stage transition matrix `n_{t+1} = A(θ) n_t` (`n_t = [N_{1,t}, N_{2,t}]ᵀ`):
- `breeding_stages = :all` (age-1 maturity): `A = [r f φ_j  r f φ_j; φ_a  φ_a]` with
  dominant growth rate `λ = φ_a + r f φ_j`.
- `breeding_stages = :adults` (age-2 maturity): `A = [0  r f φ_j; φ_a  φ_a]` with
  dominant growth rate `λ = (φ_a + √(φ_a² + 4 r f φ_j φ_a)) / 2`.
"""
struct IntegratedPopulationData
    counts::Vector{Union{Missing,Float64}}
    adult_cmr::Union{Nothing,MArray}
    juvenile_cmr::Union{Nothing,MArray}
    broods::Union{Nothing,Vector{Int}}
    offspring::Union{Nothing,Vector{Int}}
    fecundity_scale::Float64
    count_model::Symbol
    breeding_stages::Symbol
    n_years::Int
end

_as_marray(::Nothing) = nothing
_as_marray(ma::MArray) = ma
_as_marray(ch::CaptureHistoryData) = ch.m_array
_as_marray(H::AbstractMatrix) = m_array(H)

function IntegratedPopulationData(;
                                  counts::AbstractVector,
                                  adult_cmr=nothing,
                                  juvenile_cmr=nothing,
                                  broods::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                  offspring::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                  fecundity_scale::Real=0.5,
                                  count_model::Symbol=:poisson,
                                  breeding_stages::Symbol=:all)
    T = length(counts)
    T >= 3 || throw(MonitoringDomainError(:counts, T, "IPM needs at least T = 3 years"))
    count_model in (:poisson, :normal, :lognormal) ||
        throw(ArgumentError("count_model must be :poisson, :normal, or :lognormal, got :$count_model"))
    breeding_stages in (:all, :adults) ||
        throw(ArgumentError("breeding_stages must be :all or :adults, got :$breeding_stages"))
    (isfinite(fecundity_scale) && fecundity_scale > 0) ||
        throw(MonitoringDomainError(:fecundity_scale, fecundity_scale,
                                    "fecundity_scale must be positive"))
    cvec = Vector{Union{Missing,Float64}}(undef, T)
    n_valid = 0
    for t in 1:T
        v = counts[t]
        if v === missing
            cvec[t] = missing
        else
            fv = Float64(v)
            (isfinite(fv) && fv >= 0.0) ||
                throw(MonitoringDomainError(:counts, v, "counts must be finite and >= 0"))
            count_model === :lognormal && fv <= 0.0 &&
                throw(MonitoringDomainError(:counts, v,
                                            "lognormal counts must be strictly positive"))
            cvec[t] = fv
            n_valid += 1
        end
    end
    n_valid >= 2 ||
        throw(MonitoringDomainError(:counts, n_valid, "need at least 2 non-missing counts"))
    ad_ma = _as_marray(adult_cmr)
    juv_ma = _as_marray(juvenile_cmr)
    if ad_ma !== nothing && ad_ma.n_occasions != T
        throw(DimensionMismatch("adult_cmr has $(ad_ma.n_occasions) occasions, expected $T"))
    end
    if juv_ma !== nothing && juv_ma.n_occasions != T
        throw(DimensionMismatch("juvenile_cmr has $(juv_ma.n_occasions) occasions, expected $T"))
    end
    br_vec = nothing
    off_vec = nothing
    if broods !== nothing || offspring !== nothing
        (broods !== nothing && offspring !== nothing) ||
            throw(ArgumentError("provide both `broods` and `offspring`, or neither"))
        (length(broods) == T && length(offspring) == T) ||
            throw(DimensionMismatch("broods and offspring must have length $T"))
        br_vec = collect(Int, broods)
        off_vec = collect(Int, offspring)
        (all(>=(0), br_vec) && all(>=(0), off_vec)) ||
            throw(MonitoringDomainError(:broods, br_vec,
                                        "broods and offspring must be nonnegative"))
    end
    return IntegratedPopulationData(cvec, ad_ma, juv_ma, br_vec, off_vec,
                                    Float64(fecundity_scale), count_model, breeding_stages,
                                    T)
end

function _ipm_lambda(φ_j::T1, φ_a::T2, f::T3, r::Float64,
                     breeding_stages::Symbol) where {T1<:Real,T2<:Real,T3<:Real}
    if breeding_stages === :all
        return φ_a + r * f * φ_j
    else
        return 0.5 * (φ_a + sqrt(φ_a * φ_a + 4.0 * r * f * φ_j * φ_a))
    end
end

function _ipm_project(N1::T1, φ_j::T2, φ_a::T3, f::T4, r::Float64, T::Int,
                      breeding_stages::Symbol) where {T1<:Real,T2<:Real,T3<:Real,T4<:Real}
    R = promote_type(T1, T2, T3, T4, Float64)
    λ = _ipm_lambda(φ_j, φ_a, f, r, breeding_stages)
    stages = Matrix{R}(undef, 2, T)
    totals = Vector{R}(undef, T)
    # Initialise at stable stage proportions
    rfφj = r * f * φ_j
    if breeding_stages === :all
        frac1 = rfφj / λ
    else
        # Stable right eigenvector of [0 rfφj; φa φa] satisfies w1 / w2 = rfφj / λ
        frac1 = rfφj / (λ + rfφj)
    end
    stages[1, 1] = N1 * frac1
    stages[2, 1] = N1 * (one(R) - frac1)
    totals[1] = N1
    for t in 1:(T - 1)
        breeders = breeding_stages === :all ? (stages[1, t] + stages[2, t]) : stages[2, t]
        stages[1, t + 1] = rfφj * breeders
        stages[2, t + 1] = φ_a * (stages[1, t] + stages[2, t])
        totals[t + 1] = stages[1, t + 1] + stages[2, t + 1]
    end
    return stages, totals, λ
end

"""
    IntegratedPopulationModel <: AbstractMonitoringFit

Fitted Integrated Population Model (Besbeas et al. 2002; Schaub & Kéry 2021). Stores joint
MLEs and exact `ForwardDiff` observed-information standard errors for juvenile survival
`phi_j`, adult survival `phi_a`, fecundity `f`, recapture probability `p_cmr`, asymptotic
population growth rate `lambda`, initial abundance `N_init`, optional count observation SD
`sigma_obs`, latent stage and total trajectories (`stage_abundances`, `N_hat`), stream
log-likelihoods (`loglik_counts`, `loglik_cmr`, `loglik_productivity`), and joint AIC/AICc.
"""
struct IntegratedPopulationModel <: AbstractMonitoringFit
    data::IntegratedPopulationData
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    se::Vector{Float64}
    param_names::Vector{Symbol}
    phi_j::Float64
    phi_j_se::Float64
    phi_a::Float64
    phi_a_se::Float64
    f::Float64
    f_se::Float64
    p_cmr::Union{Nothing,Float64}
    p_cmr_se::Union{Nothing,Float64}
    N_init::Float64
    N_init_se::Float64
    sigma_obs::Union{Nothing,Float64}
    sigma_obs_se::Union{Nothing,Float64}
    lambda::Float64
    lambda_se::Float64
    stage_abundances::Matrix{Float64}
    N_hat::Vector{Float64}
    loglik_counts::Float64
    loglik_cmr::Float64
    loglik_productivity::Float64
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

function _ipm_has_cmr(data::IntegratedPopulationData)
    return data.adult_cmr !== nothing || data.juvenile_cmr !== nothing
end

function _ipm_has_sigma(data::IntegratedPopulationData)
    return data.count_model !== :poisson
end

function _ipm_unpack(θ::AbstractVector{U}, has_cmr::Bool,
                     has_sigma::Bool) where {U<:Real}
    R = promote_type(U, Float64)
    φ_j = logistic(θ[1])
    φ_a = logistic(θ[2])
    f = exp(θ[3])
    idx = 4
    p_cmr = has_cmr ? logistic(θ[idx]) : R(0.5)
    has_cmr && (idx += 1)
    N1 = exp(θ[idx])
    idx += 1
    σ_obs = has_sigma ? exp(θ[idx]) : zero(R)
    return φ_j, φ_a, f, p_cmr, N1, σ_obs
end

function _ipm_loglik_parts(data::IntegratedPopulationData,
                           θ::AbstractVector{U}) where {U<:Real}
    R = promote_type(U, Float64)
    has_cmr = _ipm_has_cmr(data)
    has_sigma = _ipm_has_sigma(data)
    φ_j, φ_a, f, p_cmr, N1, σ_obs = _ipm_unpack(θ, has_cmr, has_sigma)
    _, N_hat, _ = _ipm_project(N1, φ_j, φ_a, f, data.fecundity_scale, data.n_years,
                               data.breeding_stages)
    # 1. Population counts log-likelihood
    ll_counts = zero(R)
    for t in 1:data.n_years
        yt = data.counts[t]
        yt === missing && continue
        Nt = max(N_hat[t], R(1e-12))
        if data.count_model === :poisson
            ll_counts += yt * log(Nt) - Nt - loggamma(yt + 1.0)
        elseif data.count_model === :normal
            ll_counts += -0.5 * log(2.0 * pi) - log(σ_obs) - 0.5 * ((yt - Nt) / σ_obs)^2
        else # :lognormal
            ll_counts += -0.5 * log(2.0 * pi) - log(σ_obs) - log(yt) -
                         0.5 * ((log(yt) - log(Nt)) / σ_obs)^2
        end
    end
    # 2. Capture–recapture m-array log-likelihood
    ll_cmr = zero(R)
    if data.adult_cmr !== nothing
        ll_cmr += cjs_loglikelihood(data.adult_cmr, φ_a, p_cmr; include_constant=true)
    end
    if data.juvenile_cmr !== nothing
        ll_cmr += _cjs_age2_loglik(data.juvenile_cmr, φ_j, φ_a, p_cmr)
    end
    # 3. Productivity / brood-count log-likelihood
    ll_prod = zero(R)
    if data.broods !== nothing && data.offspring !== nothing
        for t in 1:data.n_years
            Rt = data.broods[t]
            Jt = data.offspring[t]
            Rt == 0 && continue
            μt = R(Rt) * f
            ll_prod += _xlogy(Jt, μt) - μt - loggamma(Jt + 1.0)
        end
    end
    return ll_counts, ll_cmr, ll_prod
end

struct _IPMNLL
    data::IntegratedPopulationData
end
function (fn::_IPMNLL)(θ::AbstractVector)
    lc, lm, lp = _ipm_loglik_parts(fn.data, θ)
    return -(lc + lm + lp)
end

struct _IPMNatTransform
    has_cmr::Bool
    has_sigma::Bool
    r::Float64
    breeding_stages::Symbol
end
function (fn::_IPMNatTransform)(θ::AbstractVector)
    φ_j, φ_a, f, p_cmr, N1, σ_obs = _ipm_unpack(θ, fn.has_cmr, fn.has_sigma)
    λ = _ipm_lambda(φ_j, φ_a, f, fn.r, fn.breeding_stages)
    out = [φ_j, φ_a, f, N1, λ]
    fn.has_cmr && push!(out, p_cmr)
    fn.has_sigma && push!(out, σ_obs)
    return out
end

"""
    fit_ipm(data::IntegratedPopulationData; init=nothing, maxiter=1500, g_tol=1e-8) -> IntegratedPopulationModel

Fit an Integrated Population Model (Besbeas et al. 2002; Schaub & Kéry 2021) by joint
maximum likelihood over counts, capture–recapture m-arrays, and productivity counts with
exact `ForwardDiff` gradients and observed Fisher information covariance.
"""
function fit_ipm(data::IntegratedPopulationData;
                 init::Union{Nothing,AbstractVector{<:Real}}=nothing,
                 maxiter::Integer=1500,
                 g_tol::Real=1e-8)
    has_cmr = _ipm_has_cmr(data)
    has_sigma = _ipm_has_sigma(data)
    valid_counts = Float64[c for c in data.counts if c !== missing]
    N1_0 = max(valid_counts[1], 1.0)
    f0 = if data.broods !== nothing && sum(data.broods) > 0
        max(sum(data.offspring) / sum(data.broods), 0.1)
    else
        1.5
    end
    x0_auto = Float64[logit(0.4), logit(0.65), log(f0)]
    has_cmr && push!(x0_auto, logit(0.6))
    push!(x0_auto, log(N1_0))
    if has_sigma
        σ0 = data.count_model === :lognormal ? 0.15 : max(0.1 * mean(valid_counts), 1.0)
        push!(x0_auto, log(σ0))
    end
    x0 = init === nothing ? x0_auto : collect(Float64, init)
    length(x0) == length(x0_auto) ||
        throw(DimensionMismatch("init must have length $(length(x0_auto)), got $(length(x0))"))
    alt = copy(x0_auto)
    alt[1] = logit(0.3)
    alt[2] = logit(0.75)
    fit = _optimize_mle(_IPMNLL(data), x0; model=:IntegratedPopulationModel,
                        restarts=[alt], maxiter, g_tol)
    θ = fit.coef
    V = fit.vcov
    tf = _IPMNatTransform(has_cmr, has_sigma, data.fecundity_scale, data.breeding_stages)
    vals = tf(θ)
    ses = _delta_se_vec(tf, θ, V)
    φ_j, φ_j_se = vals[1], ses[1]
    φ_a, φ_a_se = vals[2], ses[2]
    f_hat, f_se = vals[3], ses[3]
    N1_hat, N1_se = vals[4], ses[4]
    λ_hat, λ_se = vals[5], ses[5]
    idx = 6
    p_hat = has_cmr ? vals[idx] : nothing
    p_se = has_cmr ? ses[idx] : nothing
    has_cmr && (idx += 1)
    σ_hat = has_sigma ? vals[idx] : nothing
    σ_se = has_sigma ? ses[idx] : nothing
    stages, N_hat, _ = _ipm_project(N1_hat, φ_j, φ_a, f_hat, data.fecundity_scale,
                                    data.n_years, data.breeding_stages)
    lc, lm, lp = _ipm_loglik_parts(data, θ)
    pnames = Symbol[:logit_phi_j, :logit_phi_a, :log_f]
    has_cmr && push!(pnames, :logit_p_cmr)
    push!(pnames, :log_N_init)
    has_sigma && push!(pnames, :log_sigma_obs)
    # Effective observation count across fused streams
    n_obs = count(!ismissing, data.counts)
    data.adult_cmr !== nothing && (n_obs += sum(data.adult_cmr.released))
    data.juvenile_cmr !== nothing && (n_obs += sum(data.juvenile_cmr.released))
    data.broods !== nothing && (n_obs += sum(data.broods))
    d = length(θ)
    k_est = max(1, d - fit.rank_deficiency)
    return IntegratedPopulationModel(data, θ, V, fit.se, pnames, φ_j, φ_j_se, φ_a, φ_a_se,
                                     f_hat, f_se, p_hat, p_se, N1_hat, N1_se, σ_hat, σ_se,
                                     λ_hat, λ_se, stages, N_hat, Float64(lc), Float64(lm),
                                     Float64(lp), fit.loglik, k_est, n_obs,
                                     _aic(fit.loglik, k_est),
                                     _aicc(fit.loglik, k_est, n_obs),
                                     fit.converged, fit.iterations, fit.gradient_norm,
                                     fit.rank_deficiency)
end

struct _SepAge2CMRNLL
    ad::MArray
    juv::MArray
end
function (fn::_SepAge2CMRNLL)(θ::AbstractVector)
    φ_j = logistic(θ[1])
    φ_a = logistic(θ[2])
    p = logistic(θ[3])
    return -(cjs_loglikelihood(fn.ad, φ_a, p; include_constant=true) +
             _cjs_age2_loglik(fn.juv, φ_j, φ_a, p))
end

struct _SepAge2Nat
end
(:: _SepAge2Nat)(θ::AbstractVector) = logistic.(θ)

"""
    compare_ipm_separate(ipm::IntegratedPopulationModel) -> Vector{NamedTuple}

Compare parameter estimates and standard errors from a joint
[`IntegratedPopulationModel`](@ref) against standalone single-stream analyses (CJS alone
for survival `φ_j`, `φ_a`, `p_cmr`; Poisson brood-count MLE alone for fecundity `f`; and
delta-method `λ` when both juvenile/adult CMR and productivity are present). Returns one
row per parameter with `(; parameter, ipm_est, ipm_se, separate_est, separate_se,
variance_reduction_pct)`.
"""
function compare_ipm_separate(ipm::IntegratedPopulationModel)
    data = ipm.data
    sep_φj = (NaN, NaN)
    sep_φa = (NaN, NaN)
    sep_p = (NaN, NaN)
    sep_cov_φj_φa = 0.0
    if data.adult_cmr !== nothing && data.juvenile_cmr !== nothing
        fit_cmr = _optimize_mle(_SepAge2CMRNLL(data.adult_cmr, data.juvenile_cmr),
                                [logit(0.4), logit(0.65), logit(0.6)]; model=:SeparateCMR)
        tf = _SepAge2Nat()
        vals = tf(fit_cmr.coef)
        ses = _delta_se_vec(tf, fit_cmr.coef, fit_cmr.vcov)
        sep_φj = (vals[1], ses[1])
        sep_φa = (vals[2], ses[2])
        sep_p = (vals[3], ses[3])
        J = ForwardDiff.jacobian(tf, fit_cmr.coef)
        Vnat = J * fit_cmr.vcov * J'
        sep_cov_φj_φa = Vnat[1, 2]
    elseif data.adult_cmr !== nothing
        cjs = fit_cjs(data.adult_cmr; phi=:constant, p=:constant)
        sep_φa = (cjs.phi[1], cjs.phi_se[1])
        sep_p = (cjs.p[1], cjs.p_se[1])
    end
    sep_f = if data.broods !== nothing && sum(data.broods) > 0
        Rtot = Float64(sum(data.broods))
        Jtot = Float64(sum(data.offspring))
        f_hat = Jtot / Rtot
        (f_hat, sqrt(f_hat / Rtot))
    else
        (NaN, NaN)
    end
    # Standalone λ from independent CMR + productivity estimates (if all 3 available)
    sep_λ = if isfinite(sep_φj[1]) && isfinite(sep_φa[1]) && isfinite(sep_f[1])
        r = data.fecundity_scale
        λ0 = _ipm_lambda(sep_φj[1], sep_φa[1], sep_f[1], r, data.breeding_stages)
        v_lam = if data.breeding_stages === :all
            # λ = φ_a + r f φ_j
            (sep_φa[2])^2 + (r * sep_f[1] * sep_φj[2])^2 + (r * sep_φj[1] * sep_f[2])^2 +
            2.0 * r * sep_f[1] * sep_cov_φj_φa
        else
            g = ForwardDiff.gradient(x -> _ipm_lambda(x[1], x[2], x[3], r, :adults),
                                     [sep_φj[1], sep_φa[1], sep_f[1]])
            V3 = [sep_φj[2]^2 sep_cov_φj_φa 0.0;
                  sep_cov_φj_φa sep_φa[2]^2 0.0;
                  0.0 0.0 sep_f[2]^2]
            dot(g, V3 * g)
        end
        (λ0, sqrt(max(v_lam, 0.0)))
    else
        (NaN, NaN)
    end
    vr(se_ipm, se_sep) = (isfinite(se_ipm) && isfinite(se_sep) && se_sep > 0) ?
                         100.0 * (1.0 - (se_ipm / se_sep)^2) : NaN
    rows = NamedTuple[(; parameter=:phi_j, ipm_est=ipm.phi_j, ipm_se=ipm.phi_j_se,
                       separate_est=sep_φj[1], separate_se=sep_φj[2],
                       variance_reduction_pct=vr(ipm.phi_j_se, sep_φj[2])),
                      (; parameter=:phi_a, ipm_est=ipm.phi_a, ipm_se=ipm.phi_a_se,
                       separate_est=sep_φa[1], separate_se=sep_φa[2],
                       variance_reduction_pct=vr(ipm.phi_a_se, sep_φa[2])),
                      (; parameter=:f, ipm_est=ipm.f, ipm_se=ipm.f_se,
                       separate_est=sep_f[1], separate_se=sep_f[2],
                       variance_reduction_pct=vr(ipm.f_se, sep_f[2])),
                      (; parameter=:lambda, ipm_est=ipm.lambda, ipm_se=ipm.lambda_se,
                       separate_est=sep_λ[1], separate_se=sep_λ[2],
                       variance_reduction_pct=vr(ipm.lambda_se, sep_λ[2]))]
    if ipm.p_cmr !== nothing
        push!(rows,
              (; parameter=:p_cmr, ipm_est=ipm.p_cmr, ipm_se=ipm.p_cmr_se,
               separate_est=sep_p[1], separate_se=sep_p[2],
               variance_reduction_pct=vr(ipm.p_cmr_se, sep_p[2])))
    end
    return rows
end

"""
    simulate_ipm(rng, T; N0=120.0, phi_j=0.35, phi_a=0.68, f=2.2, p_cmr=0.65,
                 fecundity_scale=0.5, count_model=:poisson, sigma_obs=8.0,
                 breeding_stages=:all, n_adults_marked=30, n_juveniles_marked=25,
                 n_broods=20) -> NamedTuple
    simulate_ipm(T; seed=1, kwargs...) -> NamedTuple

Simulate a synthetic three-stream Integrated Population Model dataset over `T` years
(counts, adult and optional juvenile CMR m-arrays, and brood productivity counts). Returns
`(; data::IntegratedPopulationData, true_N, stage_N, lambda)`.
"""
function simulate_ipm(rng::AbstractRNG, T::Integer;
                      N0::Real=120.0,
                      phi_j::Real=0.35,
                      phi_a::Real=0.68,
                      f::Real=2.2,
                      p_cmr::Real=0.65,
                      fecundity_scale::Real=0.5,
                      count_model::Symbol=:poisson,
                      sigma_obs::Real=8.0,
                      breeding_stages::Symbol=:all,
                      n_adults_marked::Integer=30,
                      n_juveniles_marked::Integer=25,
                      n_broods::Integer=20)
    T >= 3 || throw(MonitoringDomainError(:T, T, "T must be >= 3"))
    stages, true_N, λ = _ipm_project(Float64(N0), Float64(phi_j), Float64(phi_a),
                                     Float64(f), Float64(fecundity_scale), Int(T),
                                     breeding_stages)
    counts = Vector{Float64}(undef, T)
    for t in 1:T
        if count_model === :poisson
            counts[t] = Float64(rand(rng, Poisson(true_N[t])))
        elseif count_model === :normal
            counts[t] = max(0.0, true_N[t] + Float64(sigma_obs) * randn(rng))
        else # :lognormal
            counts[t] = exp(log(true_N[t]) + Float64(sigma_obs) * randn(rng))
        end
    end
    K = T - 1
    ad_R = zeros(Int, K)
    ad_M = zeros(Int, K, K)
    if n_adults_marked > 0
        sim_ad = simulate_cjs(rng, fill(Int(n_adults_marked), K), Float64(phi_a),
                              Float64(p_cmr))
        ad_R .+= sim_ad.m_array.released
        ad_M .+= sim_ad.m_array.recaptures
    end
    juv_ma = if n_juveniles_marked > 0
        # Standard two-age-class m-array (Schaub & Kéry 2021, §4.3): each juvenile enters
        # `juvenile_cmr` once at fledging; once recaptured in a later year it is an adult
        # and any subsequent release/recapture transitions enter `adult_cmr`.
        juv_R = zeros(Int, K)
        juv_M = zeros(Int, K, K)
        for cohort in 1:K
            for _ in 1:n_juveniles_marked
                juv_R[cohort] += 1
                alive = true
                seen_as_adult = false
                prev_ad = 0
                for t in cohort:K
                    s = t == cohort ? Float64(phi_j) : Float64(phi_a)
                    if rand(rng) > s
                        alive = false
                        break
                    end
                    if alive && rand(rng) < Float64(p_cmr)
                        occ = t + 1
                        if !seen_as_adult
                            juv_M[cohort, occ - 1] += 1
                            seen_as_adult = true
                        else
                            ad_M[prev_ad, occ - 1] += 1
                        end
                        if occ <= K
                            ad_R[occ] += 1
                            prev_ad = occ
                        end
                    end
                end
            end
        end
        MArray(juv_R, juv_M)
    else
        nothing
    end
    ad_ma = (n_adults_marked > 0 || sum(ad_R) > 0) ? MArray(ad_R, ad_M) : nothing
    br = n_broods > 0 ? fill(Int(n_broods), T) : nothing
    off = n_broods > 0 ? [rand(rng, Poisson(Float64(n_broods) * Float64(f))) for _ in 1:T] :
          nothing
    data = IntegratedPopulationData(; counts, adult_cmr=ad_ma, juvenile_cmr=juv_ma,
                                    broods=br, offspring=off, fecundity_scale, count_model,
                                    breeding_stages)
    return (; data, true_N, stage_N=stages, lambda=λ)
end

function simulate_ipm(T::Integer; seed::Integer=1, kwargs...)
    return simulate_ipm(Xoshiro(seed), T; kwargs...)
end
