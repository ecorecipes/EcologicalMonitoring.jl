# Monitoring survey design, power analysis, sequential testing, and exact
# Observation Channel Algebra.

# ==============================================================================
# 1. Optimal survey effort allocation (MacKenzie & Royle 2005; Dorazio & Erickson 2018)
# ==============================================================================

# Asymptotic per-site variance factor v(ψ, p, K) of MacKenzie & Royle (2005, Eq. 1).
function _occ_asymptotic_var_factor(ψ::Float64, p::Float64, K::Int)
    p_star = 1.0 - (1.0 - p)^K
    denom = p_star - K * p * (1.0 - p)^(K - 1)
    denom <= 0.0 && return Inf
    return ψ * ((1.0 - ψ) + (1.0 - p_star) / denom)
end

"""
    optimal_occupancy_design(ψ, p; budget=nothing, site_cost=0.0, visit_cost=1.0,
                             max_visits=20, target_se=nothing) -> NamedTuple

Compute the optimal number of repeat visits `K*` and surveyed sites `S*` minimising the
asymptotic variance of the MacKenzie et al. (2002) occupancy estimator `ψ̂`
(MacKenzie & Royle 2005, *J Appl Ecol* 42:1105–1114):

    Var(ψ̂) = (ψ / S) * [(1 - ψ) + (1 - p*) / (p* - K p (1 - p)^(K - 1))],

where `p* = 1 - (1 - p)^K` and total survey cost is `C = S (c_0 + K c_1)` (`c_0 = site_cost`,
`c_1 = visit_cost`). Supply either `budget` (fixed cost/effort ceiling) or `target_se`
(desired standard error of `ψ̂`, minimising total cost); if neither is given, `budget = 100`
is used. Returns `(; K, S, expected_se, asymptotic_var, p_star, total_cost, profile)`.
"""
function optimal_occupancy_design(ψ::Real, p::Real;
                                  budget::Union{Nothing,Real}=nothing,
                                  site_cost::Real=0.0,
                                  visit_cost::Real=1.0,
                                  max_visits::Integer=20,
                                  target_se::Union{Nothing,Real}=nothing)
    (0 < ψ < 1) || throw(MonitoringDomainError(:psi, ψ, "ψ must lie strictly in (0, 1)"))
    (0 < p < 1) || throw(MonitoringDomainError(:p, p, "p must lie strictly in (0, 1)"))
    (site_cost >= 0 && visit_cost > 0) ||
        throw(DesignError(:optimal_occupancy_design,
                          "site_cost must be >= 0 and visit_cost must be > 0"))
    max_visits >= 2 ||
        throw(DesignError(:optimal_occupancy_design, "max_visits must be >= 2"))
    if budget !== nothing && target_se !== nothing
        throw(DesignError(:optimal_occupancy_design,
                          "specify either `budget` or `target_se`, not both"))
    end
    ψf, pf = Float64(ψ), Float64(p)
    c0, c1 = Float64(site_cost), Float64(visit_cost)
    profile = NamedTuple[]
    best_idx = 0
    best_obj = Inf
    if target_se !== nothing
        (isfinite(target_se) && target_se > 0) ||
            throw(DesignError(:optimal_occupancy_design, "target_se must be positive"))
        target_var = Float64(target_se)^2
        for K in 2:Int(max_visits)
            vf = _occ_asymptotic_var_factor(ψf, pf, K)
            S = max(1, ceil(Int, vf / target_var))
            cost = S * (c0 + K * c1)
            se = sqrt(vf / S)
            p_star = 1.0 - (1.0 - pf)^K
            push!(profile,
                  (; K, S, expected_se=se, asymptotic_var=vf / S, p_star,
                   total_cost=cost))
            if cost < best_obj
                best_obj = cost
                best_idx = length(profile)
            end
        end
    else
        B = budget === nothing ? 100.0 : Float64(budget)
        (isfinite(B) && B > 0) ||
            throw(DesignError(:optimal_occupancy_design, "budget must be positive"))
        for K in 2:Int(max_visits)
            per_site = c0 + K * c1
            S = floor(Int, B / per_site)
            S < 1 && continue
            vf = _occ_asymptotic_var_factor(ψf, pf, K)
            avar = vf / S
            se = sqrt(avar)
            p_star = 1.0 - (1.0 - pf)^K
            cost = S * per_site
            push!(profile,
                  (; K, S, expected_se=se, asymptotic_var=avar, p_star,
                   total_cost=cost))
            if avar < best_obj
                best_obj = avar
                best_idx = length(profile)
            end
        end
        best_idx == 0 &&
            throw(DesignError(:optimal_occupancy_design,
                              "budget $B is too small to survey even 1 site with 2 visits"))
    end
    best = profile[best_idx]
    return (; best.K, best.S, best.expected_se, best.asymptotic_var, best.p_star,
            best.total_cost, profile)
end

# Exact 1-site 3×3 Fisher information matrix for 3-level eDNA occupancy (ψ, θ, p).
# Exact polynomial convolution enumerates the sufficient pair (a = positive samples,
# b = total positive PCRs across those samples) in O(J^2 K^2) with zero Monte Carlo error.
function _zt_binom_sum_counts(J::Int, K::Int)
    # C[a+1, b+1] = number of ways `a` positive-truncated Binomial(K, .) outcomes sum to b
    # weighted by product of binomial(K, r_i).
    max_b = J * K
    C = zeros(Float64, J + 1, max_b + 1)
    C[1, 1] = 1.0
    b_k = [Float64(binomial(K, r)) for r in 1:K]
    for a in 1:J
        for b_prev in (a - 1):((a - 1) * K)
            v = C[a, b_prev + 1]
            v == 0.0 && continue
            for r in 1:K
                C[a + 1, b_prev + r + 1] += v * b_k[r]
            end
        end
    end
    return C
end

struct _EdnaLogPZero
    J::Int
    K::Int
end
function (f::_EdnaLogPZero)(x::AbstractVector)
    ψ, θ, p = x[1], x[2], x[3]
    q0 = (1.0 - θ) + θ * (1.0 - p)^f.K
    return log((1.0 - ψ) + ψ * q0^f.J)
end

struct _EdnaLogPPos
    J::Int
    K::Int
    a::Int
    b::Int
    log_comb::Float64
end
function (f::_EdnaLogPPos)(x::AbstractVector)
    ψ, θ, p = x[1], x[2], x[3]
    q0 = (1.0 - θ) + θ * (1.0 - p)^f.K
    return f.log_comb + log(ψ) + (f.J - f.a) * log(q0) + f.a * log(θ) + f.b * log(p) +
           (f.a * f.K - f.b) * log(1.0 - p)
end

function _edna_single_site_fisher(ψ::Float64, θ::Float64, p::Float64, J::Int, K::Int)
    x = [ψ, θ, p]
    I_mat = zeros(Float64, 3, 3)
    f0 = _EdnaLogPZero(J, K)
    lp0 = f0(x)
    g0 = ForwardDiff.gradient(f0, x)
    I_mat .+= exp(lp0) .* (g0 * g0')
    C = _zt_binom_sum_counts(J, K)
    for a in 1:J
        log_Ja = log(Float64(binomial(J, a)))
        for b in a:(a * K)
            cab = C[a + 1, b + 1]
            cab <= 0.0 && continue
            fab = _EdnaLogPPos(J, K, a, b, log_Ja + log(cab))
            lp = fab(x)
            g = ForwardDiff.gradient(fab, x)
            I_mat .+= exp(lp) .* (g * g')
        end
    end
    return Symmetric(0.5 .* (I_mat .+ I_mat'))
end

"""
    OptimalEDNADesign

Immutable optimal 3-level eDNA monitoring allocation returned by
[`optimal_edna_design`](@ref).

Fields:
- `S::Int`: optimal number of surveyed sites.
- `J::Int`: optimal number of water samples per site (`J ≥ 2`).
- `K::Int`: optimal number of qPCR replicates per sample (`K ≥ 2`).
- `expected_se::Float64`: asymptotic standard error `√Var(ψ̂)` from the exact 3-level
  Fisher information matrix.
- `asymptotic_var::Float64`: asymptotic variance `Var(ψ̂)` of the occupancy estimator.
- `p_sample::Float64`: per-sample detection probability `θ (1 - (1 - p)^K)` at an occupied
  site.
- `p_site::Float64`: per-site cumulative detection probability `1 - (1 - p_sample)^J`.
- `total_cost::Float64`: realised survey expenditure `S (c_site + J (c_sample + K c_pcr))`.
- `candidates::Vector{NamedTuple}`: all evaluated identifiable `(J, K)` candidate designs.
"""
struct OptimalEDNADesign
    S::Int
    J::Int
    K::Int
    expected_se::Float64
    asymptotic_var::Float64
    p_sample::Float64
    p_site::Float64
    total_cost::Float64
    candidates::Vector{NamedTuple}
end

"""
    optimal_edna_design(ψ, θ, p; budget, site_cost=10.0, sample_cost=3.0, pcr_cost=1.0,
                        max_samples=8, max_pcrs=8) -> OptimalEDNADesign

Find the optimal 3-level eDNA monitoring allocation `(S*, J*, K*)` (sites × water samples
per site × qPCR replicates per sample) minimising the exact Fisher-information asymptotic
variance of `ψ̂` subject to total cost `S (c_site + J (c_sample + K c_pcr)) ≤ budget`
(Nichols et al. 2008; Dorazio & Erickson 2018).
"""
function optimal_edna_design(ψ::Real, θ::Real, p::Real;
                             budget::Real,
                             site_cost::Real=10.0,
                             sample_cost::Real=3.0,
                             pcr_cost::Real=1.0,
                             max_samples::Integer=8,
                             max_pcrs::Integer=8)
    (0 < ψ < 1 && 0 < θ < 1 && 0 < p < 1) ||
        throw(MonitoringDomainError(:edna_params, (ψ, θ, p),
                                    "ψ, θ, and p must lie strictly in (0, 1)"))
    (budget > 0 && site_cost >= 0 && sample_cost >= 0 && pcr_cost > 0) ||
        throw(DesignError(:optimal_edna_design, "invalid cost or budget parameters"))
    (max_samples >= 2 && max_pcrs >= 2) ||
        throw(DesignError(:optimal_edna_design,
                          "max_samples and max_pcrs must be >= 2 for identifiability"))
    ψf, θf, pf = Float64(ψ), Float64(θ), Float64(p)
    B = Float64(budget)
    cs, cj, ck = Float64(site_cost), Float64(sample_cost), Float64(pcr_cost)
    designs = NamedTuple[]
    best_var = Inf
    best_idx = 0
    for J in 2:Int(max_samples), K in 2:Int(max_pcrs)
        per_site = cs + J * (cj + K * ck)
        S = floor(Int, B / per_site)
        S < 1 && continue
        I1 = _edna_single_site_fisher(ψf, θf, pf, J, K)
        F = eigen(I1)
        minimum(F.values) <= 1e-12 && continue
        V1 = inv(I1)
        avar = V1[1, 1] / S
        avar > 0 || continue
        p_sample = θf * (1.0 - (1.0 - pf)^K)
        p_site = 1.0 - (1.0 - p_sample)^J
        push!(designs,
              (; S, J, K, expected_se=sqrt(avar), asymptotic_var=avar,
               p_sample, p_site, total_cost=S * per_site))
        if avar < best_var
            best_var = avar
            best_idx = length(designs)
        end
    end
    best_idx == 0 &&
        throw(DesignError(:optimal_edna_design,
                          "budget $B cannot afford any identifiable (J>=2, K>=2) eDNA design"))
    best = designs[best_idx]
    return OptimalEDNADesign(best.S, best.J, best.K, best.expected_se, best.asymptotic_var,
                             best.p_sample, best.p_site, best.total_cost, designs)
end

# ==============================================================================
# 2. BACI and trend power analysis
# ==============================================================================

"""
    baci_power(; effect_size, sigma_obs, sigma_site=0.0, n_control, n_impact,
               n_before, n_after, alpha=0.05, paired=true, model=:gaussian,
               baseline_mean=10.0, n_sim=0, seed=1) -> NamedTuple

Statistical power for a Before–After–Control–Impact (BACI) monitoring design detecting
impact interaction `δ = (μ_IA - μ_IB) - (μ_CA - μ_CB) = effect_size`.

- Analytical power (`n_sim == 0`, `model == :gaussian`): exact noncentral-t power on site
  Before–After differences (`paired = true`, where site random effects `sigma_site` cancel,
  `df = n_control + n_impact - 2`) or unpaired group means (`paired = false`, incorporating
  `sigma_site²`).
- Monte Carlo power (`n_sim > 0`): seeded `Xoshiro(seed)` simulation supporting `:gaussian`
  and `:poisson` counts (with `baseline_mean` and multiplicative/additive shift).
"""
function baci_power(;
                    effect_size::Real,
                    sigma_obs::Real=1.0,
                    sigma_site::Real=0.0,
                    n_control::Integer,
                    n_impact::Integer,
                    n_before::Integer,
                    n_after::Integer,
                    alpha::Real=0.05,
                    paired::Bool=true,
                    model::Symbol=:gaussian,
                    baseline_mean::Real=10.0,
                    n_sim::Integer=0,
                    seed::Integer=1)
    (n_control >= 2 && n_impact >= 2 && n_before >= 1 && n_after >= 1) ||
        throw(DesignError(:baci_power,
                          "need n_control >= 2, n_impact >= 2, n_before >= 1, n_after >= 1"))
    (0 < alpha < 1) ||
        throw(MonitoringDomainError(:alpha, alpha, "alpha must lie in (0, 1)"))
    (sigma_obs > 0 && sigma_site >= 0) ||
        throw(MonitoringDomainError(:sigma_obs, sigma_obs,
                                    "sigma_obs must be > 0 and sigma_site >= 0"))
    model in (:gaussian, :poisson) ||
        throw(ArgumentError("model must be :gaussian or :poisson, got :$model"))
    δ = Float64(effect_size)
    df = Int(n_control + n_impact - 2)
    inv_time = (1.0 / n_before + 1.0 / n_after)
    inv_sites = (1.0 / n_control + 1.0 / n_impact)
    if n_sim == 0
        model === :gaussian ||
            throw(DesignError(:baci_power,
                              "set n_sim > 0 for Monte Carlo power under :$model"))
        var_diff_site = inv_time * Float64(sigma_obs)^2 +
                        (paired ? 0.0 : 2.0 * Float64(sigma_site)^2)
        se_eff = sqrt(var_diff_site * inv_sites)
        ncp = abs(δ) / se_eff
        tcrit = quantile(TDist(df), 1.0 - Float64(alpha) / 2.0)
        d_nt = NoncentralT(df, ncp)
        pwr = ccdf(d_nt, tcrit) + cdf(d_nt, -tcrit)
        return (; power=pwr, noncentrality=ncp, se_effect=se_eff, df, alpha=Float64(alpha),
                effect_size=δ, method=:analytical)
    end
    rng = Xoshiro(seed)
    tcrit = quantile(TDist(df), 1.0 - Float64(alpha) / 2.0)
    rejects = 0
    nc = Int(n_control)
    ni = Int(n_impact)
    nb = Int(n_before)
    na = Int(n_after)
    μ0 = Float64(baseline_mean)
    σo = Float64(sigma_obs)
    σs = Float64(sigma_site)
    diff_c = Vector{Float64}(undef, nc)
    diff_i = Vector{Float64}(undef, ni)
    for _ in 1:Int(n_sim)
        for s in 1:nc
            u_b = σs * randn(rng)
            u_a = paired ? u_b : σs * randn(rng)
            if model === :gaussian
                mb = μ0 + u_b + (σo / sqrt(nb)) * randn(rng)
                ma = μ0 + u_a + (σo / sqrt(na)) * randn(rng)
                diff_c[s] = ma - mb
            else
                λb = max(μ0 * exp(u_b), 1e-6)
                λa = max(μ0 * exp(u_a), 1e-6)
                diff_c[s] = (rand(rng, Poisson(na * λa)) / na) -
                            (rand(rng, Poisson(nb * λb)) / nb)
            end
        end
        for s in 1:ni
            u_b = σs * randn(rng)
            u_a = paired ? u_b : σs * randn(rng)
            if model === :gaussian
                mb = μ0 + u_b + (σo / sqrt(nb)) * randn(rng)
                ma = μ0 + δ + u_a + (σo / sqrt(na)) * randn(rng)
                diff_i[s] = ma - mb
            else
                λb = max(μ0 * exp(u_b), 1e-6)
                λa = max((μ0 + δ) * exp(u_a), 1e-6)
                diff_i[s] = (rand(rng, Poisson(na * λa)) / na) -
                            (rand(rng, Poisson(nb * λb)) / nb)
            end
        end
        d_hat = mean(diff_i) - mean(diff_c)
        sp2 = ((ni - 1) * var(diff_i) + (nc - 1) * var(diff_c)) / df
        se_hat = sqrt(max(sp2, 1e-30) * inv_sites)
        abs(d_hat / se_hat) >= tcrit && (rejects += 1)
    end
    pwr = rejects / Int(n_sim)
    mc_se = sqrt(pwr * (1.0 - pwr) / Int(n_sim))
    return (; power=pwr, mc_se, df, alpha=Float64(alpha), effect_size=δ, n_sim=Int(n_sim),
            method=:monte_carlo)
end

"""
    trend_power(; annual_change, n_years, n_sites=1, sigma_obs, sigma_process=0.0,
                alpha=0.05, two_sided=true, n_sim=0, seed=1) -> NamedTuple

Statistical power to detect a log-linear monitoring trend with proportional annual rate of
change `annual_change` (so log-scale slope `β = log(1 + annual_change)`) over `n_years ≥ 3`
years across `n_sites` sites with log-scale observation noise `sigma_obs` and annual process
variation `sigma_process` (Gerrodette 1987; Sims et al. 2006).
"""
function trend_power(;
                     annual_change::Real,
                     n_years::Integer,
                     n_sites::Integer=1,
                     sigma_obs::Real,
                     sigma_process::Real=0.0,
                     alpha::Real=0.05,
                     two_sided::Bool=true,
                     n_sim::Integer=0,
                     seed::Integer=1)
    n_years >= 3 ||
        throw(DesignError(:trend_power, "need n_years >= 3 for regression slope inference"))
    n_sites >= 1 || throw(DesignError(:trend_power, "need n_sites >= 1"))
    (annual_change > -1.0) ||
        throw(MonitoringDomainError(:annual_change, annual_change,
                                    "annual_change must exceed -1"))
    (sigma_obs >= 0 && sigma_process >= 0 && (sigma_obs > 0 || sigma_process > 0)) ||
        throw(MonitoringDomainError(:sigma_obs, sigma_obs,
                                    "at least one of sigma_obs or sigma_process must be > 0"))
    (0 < alpha < 1) ||
        throw(MonitoringDomainError(:alpha, alpha, "alpha must lie in (0, 1)"))
    T = Int(n_years)
    S = Int(n_sites)
    β = log1p(Float64(annual_change))
    df = T - 2
    S_tt = T * (T^2 - 1.0) / 12.0
    var_β = (Float64(sigma_obs)^2 / S) / S_tt + Float64(sigma_process)^2 / (T - 1)
    se_β = sqrt(var_β)
    if n_sim == 0
        ncp = abs(β) / se_β
        if two_sided
            tcrit = quantile(TDist(df), 1.0 - Float64(alpha) / 2.0)
            d_nt = NoncentralT(df, ncp)
            pwr = ccdf(d_nt, tcrit) + cdf(d_nt, -tcrit)
        else
            tcrit = quantile(TDist(df), 1.0 - Float64(alpha))
            d_nt = NoncentralT(df, ncp)
            pwr = ccdf(d_nt, tcrit)
        end
        return (; power=pwr, slope=β, se_slope=se_β, df, alpha=Float64(alpha), n_years=T,
                n_sites=S, method=:analytical)
    end
    rng = Xoshiro(seed)
    ts = collect(1.0:Float64(T))
    tc = ts .- mean(ts)
    tcrit = two_sided ? quantile(TDist(df), 1.0 - Float64(alpha) / 2.0) :
            quantile(TDist(df), 1.0 - Float64(alpha))
    rejects = 0
    σo_mean = Float64(sigma_obs) / sqrt(S)
    σp = Float64(sigma_process)
    y = Vector{Float64}(undef, T)
    for _ in 1:Int(n_sim)
        state = 0.0
        for t in 1:T
            if t > 1
                state += β + σp * randn(rng)
            end
            y[t] = state + σo_mean * randn(rng)
        end
        b_hat = dot(tc, y) / S_tt
        a_hat = mean(y)
        rss = sum((y[t] - (a_hat + b_hat * tc[t]))^2 for t in 1:T)
        se_hat = sqrt(max(rss / df, 1e-30) / S_tt)
        tstat = b_hat / se_hat
        hit = two_sided ? (abs(tstat) >= tcrit) : ((β >= 0 ? tstat : -tstat) >= tcrit)
        hit && (rejects += 1)
    end
    pwr = rejects / Int(n_sim)
    mc_se = sqrt(pwr * (1.0 - pwr) / Int(n_sim))
    return (; power=pwr, mc_se, slope=β, se_slope=se_β, df, alpha=Float64(alpha), n_years=T,
            n_sites=S, n_sim=Int(n_sim), method=:monte_carlo)
end

# ==============================================================================
# 3. Sequential Probability Ratio Test (SPRT) (Wald 1945)
# ==============================================================================

"""
    sprt_thresholds(; alpha=0.05, beta=0.10) -> NamedTuple

Wald (1945) log-likelihood-ratio decision boundaries for a Sequential Probability Ratio
Test with Type I error `alpha` and Type II error `beta`:

- `lower = log(β / (1 - α))` (accept `H_0` when cumulative LLR ≤ `lower`),
- `upper = log((1 - β) / α)` (reject `H_0` in favour of `H_1` when cumulative LLR ≥ `upper`).
"""
function sprt_thresholds(; alpha::Real=0.05, beta::Real=0.10)
    (0 < alpha < 0.5 && 0 < beta < 0.5 && alpha + beta < 1) ||
        throw(DesignError(:sprt_thresholds,
                          "alpha and beta must lie in (0, 0.5) with alpha + beta < 1"))
    a, b = Float64(alpha), Float64(beta)
    return (; lower=log(b / (1.0 - a)), upper=log((1.0 - b) / a), alpha=a, beta=b)
end

"""
    sprt_test(observations; h0, h1, distribution=:bernoulli, sigma=1.0,
              alpha=0.05, beta=0.10) -> NamedTuple

Run Wald's Sequential Probability Ratio Test (SPRT) on a stream of monitoring observations
comparing simple hypotheses `H_0: θ = h0` vs `H_1: θ = h1`.

Supported `distribution` families:
- `:bernoulli` (detection/occupancy proportions `0 < h0, h1 < 1`),
- `:poisson` (count rates `h0, h1 > 0`),
- `:normal` (means `h0, h1` with known SD `sigma > 0`).

Returns `(; decision, stopping_n, llr, final_llr, lower, upper, asn_h0, asn_h1)` where
`decision ∈ (:accept_h0, :reject_h0, :continue)` and `asn_h0`, `asn_h1` are Wald's
approximate expected sample numbers under `H_0` and `H_1`.
"""
function sprt_test(observations::AbstractVector{<:Real};
                   h0::Real,
                   h1::Real,
                   distribution::Symbol=:bernoulli,
                   sigma::Real=1.0,
                   alpha::Real=0.05,
                   beta::Real=0.10)
    distribution in (:bernoulli, :poisson, :normal) ||
        throw(ArgumentError("distribution must be :bernoulli, :poisson, or :normal"))
    h0 == h1 && throw(DesignError(:sprt_test, "h0 and h1 must differ"))
    thr = sprt_thresholds(; alpha, beta)
    θ0, θ1 = Float64(h0), Float64(h1)
    n = length(observations)
    llr = Vector{Float64}(undef, n)
    acc = 0.0
    decision = :continue
    stopping_n = nothing
    if distribution === :bernoulli
        (0 < θ0 < 1 && 0 < θ1 < 1) ||
            throw(MonitoringDomainError(:h0, (θ0, θ1),
                                        "Bernoulli h0, h1 must lie in (0, 1)"))
        for (i, y) in enumerate(observations)
            (y == 0 || y == 1) ||
                throw(MonitoringDomainError(:observations, y,
                                            "Bernoulli data must be 0 or 1"))
            acc += y == 1 ? log(θ1 / θ0) : log((1.0 - θ1) / (1.0 - θ0))
            llr[i] = acc
            if stopping_n === nothing
                if acc >= thr.upper
                    decision = :reject_h0
                    stopping_n = i
                elseif acc <= thr.lower
                    decision = :accept_h0
                    stopping_n = i
                end
            end
        end
        kl0 = θ0 * log(θ1 / θ0) + (1.0 - θ0) * log((1.0 - θ1) / (1.0 - θ0))
        kl1 = θ1 * log(θ1 / θ0) + (1.0 - θ1) * log((1.0 - θ1) / (1.0 - θ0))
    elseif distribution === :poisson
        (θ0 > 0 && θ1 > 0) ||
            throw(MonitoringDomainError(:h0, (θ0, θ1), "Poisson h0, h1 must be positive"))
        for (i, y) in enumerate(observations)
            (y >= 0 && y == floor(y)) ||
                throw(MonitoringDomainError(:observations, y,
                                            "Poisson data must be nonnegative integers"))
            acc += y * log(θ1 / θ0) - (θ1 - θ0)
            llr[i] = acc
            if stopping_n === nothing
                if acc >= thr.upper
                    decision = :reject_h0
                    stopping_n = i
                elseif acc <= thr.lower
                    decision = :accept_h0
                    stopping_n = i
                end
            end
        end
        kl0 = θ0 * log(θ1 / θ0) - (θ1 - θ0)
        kl1 = θ1 * log(θ1 / θ0) - (θ1 - θ0)
    else # :normal
        sigma > 0 || throw(MonitoringDomainError(:sigma, sigma, "sigma must be positive"))
        σ2 = Float64(sigma)^2
        for (i, y) in enumerate(observations)
            acc += ((θ1 - θ0) / σ2) * (Float64(y) - 0.5 * (θ0 + θ1))
            llr[i] = acc
            if stopping_n === nothing
                if acc >= thr.upper
                    decision = :reject_h0
                    stopping_n = i
                elseif acc <= thr.lower
                    decision = :accept_h0
                    stopping_n = i
                end
            end
        end
        kl0 = -(θ1 - θ0)^2 / (2.0 * σ2)
        kl1 = (θ1 - θ0)^2 / (2.0 * σ2)
    end
    asn_h0 = (thr.alpha * thr.upper + (1.0 - thr.alpha) * thr.lower) / kl0
    asn_h1 = ((1.0 - thr.beta) * thr.upper + thr.beta * thr.lower) / kl1
    return (; decision, stopping_n, llr, final_llr=isempty(llr) ? 0.0 : llr[end],
            lower=thr.lower, upper=thr.upper, asn_h0, asn_h1)
end

# ==============================================================================
# 4. Exact Observation Channel Algebra
# ==============================================================================

_channel_default_atol(::Type{<:Union{Integer,Rational}}) = 0
_channel_default_atol(::Type{<:Real}) = 1e-8

function _exact_prob_eltype(::Type{S}) where {S<:Real}
    S <: Rational && return S
    S <: Bool && return Rational{Int}
    S <: Integer && return Rational{promote_type(S, Int)}
    return float(S)
end

"""
    ObservationChannel(states, observations, likelihood;
                       state_name=:state, obs_name=:observation, atol=...)

Immutable column-stochastic observation channel `L[y, θ] = P(y | θ)` mapping a finite
ecological state alphabet `states` (`Θ`) to a finite observation alphabet `observations`
(`𝒴`). Every entry is finite and nonnegative, and every column sums to `1` (within exact
`0` tolerance for `Rational` / `Integer` matrices and `1e-8` for floating-point matrices).

Exact `Rational` arithmetic is preserved through [`compose_channels`](@ref),
[`parallel_channels`](@ref), [`joint_observation_channel`](@ref),
[`marginal_observations`](@ref), [`posterior_belief`](@ref), and the domain channel
constructors ([`occupancy_channel`](@ref), [`multiscale_edna_channel`](@ref),
[`nmixture_channel`](@ref), [`cmr_detection_channel`](@ref)).
"""
struct ObservationChannel{T<:Real}
    states::Vector{Symbol}
    observations::Vector{Symbol}
    likelihood::Matrix{T}
    state_name::Symbol
    obs_name::Symbol
    function ObservationChannel{T}(states::AbstractVector,
                                   observations::AbstractVector,
                                   likelihood::AbstractMatrix{<:Real};
                                   state_name::Symbol=:state,
                                   obs_name::Symbol=:observation,
                                   atol::Real=_channel_default_atol(T)) where {T<:Real}
        st = Symbol[Symbol(s) for s in states]
        ob = Symbol[Symbol(o) for o in observations]
        isempty(st) && throw(MonitoringDomainError(:states, st, "states must be non-empty"))
        isempty(ob) &&
            throw(MonitoringDomainError(:observations, ob,
                                        "observations must be non-empty"))
        allunique(st) ||
            throw(MonitoringDomainError(:states, st, "state labels must be unique"))
        allunique(ob) ||
            throw(MonitoringDomainError(:observations, ob,
                                        "observation labels must be unique"))
        size(likelihood) == (length(ob), length(st)) ||
            throw(DimensionMismatch("likelihood must be $(length(ob))×$(length(st)), got $(size(likelihood))"))
        L = Matrix{T}(likelihood)
        for j in axes(L, 2)
            col_sum = zero(T)
            for i in axes(L, 1)
                v = L[i, j]
                (isfinite(v) && v >= -atol) ||
                    throw(MonitoringDomainError(:likelihood, v,
                                                "entries must be finite and nonnegative"))
                col_sum += v
            end
            abs(col_sum - one(T)) <= atol ||
                throw(MonitoringDomainError(:likelihood, col_sum,
                                            "column $j ($(st[j])) sums to $col_sum, expected 1"))
        end
        return new{T}(st, ob, L, state_name, obs_name)
    end
end

function ObservationChannel(states::AbstractVector, observations::AbstractVector,
                            likelihood::AbstractMatrix{T}; kwargs...) where {T<:Real}
    return ObservationChannel{T}(states, observations, likelihood; kwargs...)
end

Base.eltype(::Type{ObservationChannel{T}}) where {T} = T
Base.eltype(::ObservationChannel{T}) where {T} = T
Base.size(ch::ObservationChannel) = size(ch.likelihood)

function Base.:(==)(a::ObservationChannel, b::ObservationChannel)
    return a.states == b.states && a.observations == b.observations &&
           a.likelihood == b.likelihood
end

function Base.hash(ch::ObservationChannel, h::UInt)
    return hash(ch.likelihood,
                hash(ch.observations, hash(ch.states, hash(:ObservationChannel, h))))
end

function Base.isapprox(a::ObservationChannel, b::ObservationChannel; kwargs...)
    return a.states == b.states && a.observations == b.observations &&
           isapprox(a.likelihood, b.likelihood; kwargs...)
end

"""
    identity_channel(states; name=:state, T=Rational{Int}) -> ObservationChannel{T}

Construct the exact identity observation channel `states → states` whose likelihood matrix
is the identity matrix `I`.
"""
function identity_channel(states::AbstractVector; name::Symbol=:state,
                          T::Type{<:Real}=Rational{Int})
    st = Symbol[Symbol(s) for s in states]
    n = length(st)
    L = Matrix{T}(I, n, n)
    return ObservationChannel{T}(st, copy(st), L; state_name=name, obs_name=name)
end

"""
    compose_channels(ch1::ObservationChannel, ch2::ObservationChannel, rest...) -> ObservationChannel

Sequential composition of observation channels: given `ch1 : X → Y` and
`ch2 : Y → Z` with `ch1.observations == ch2.states`, returns the composite channel
`X → Z` with column-stochastic likelihood matrix `ch2.likelihood * ch1.likelihood`.
Preserves exact `Rational` arithmetic when all inputs are exact.
"""
function compose_channels(ch1::ObservationChannel{T1},
                          ch2::ObservationChannel{T2}) where {T1<:Real,T2<:Real}
    ch1.observations == ch2.states ||
        throw(MonitoringDomainError(:states, (ch1.observations, ch2.states),
                                    "cannot compose channels: codomain $(ch1.observations) != domain $(ch2.states)"))
    R = promote_type(T1, T2)
    L = Matrix{R}(ch2.likelihood) * Matrix{R}(ch1.likelihood)
    return ObservationChannel{R}(ch1.states, ch2.observations, L;
                                 state_name=ch1.state_name, obs_name=ch2.obs_name)
end

function compose_channels(ch1::ObservationChannel, ch2::ObservationChannel,
                          ch3::ObservationChannel, rest::ObservationChannel...)
    acc = compose_channels(ch1, ch2)
    acc = compose_channels(acc, ch3)
    for ch in rest
        acc = compose_channels(acc, ch)
    end
    return acc
end

function _pair_labels(a::Vector{Symbol}, b::Vector{Symbol})
    # Column-major order (first axis varies fastest), matching FiniteKernels.joint_states.
    labels = Symbol[Symbol(x, "_", y) for y in b for x in a]
    allunique(labels) && return labels
    return Symbol[Symbol(x, "|", y) for y in b for x in a]
end

"""
    parallel_channels(ch1::ObservationChannel, ch2::ObservationChannel, rest...) -> ObservationChannel

Independent product channel `(X_1 × X_2) → (Y_1 × Y_2)` of two observation channels, laid
out in column-major order (first factor varies fastest) so that
`parallel_channels(ch1, ch2).likelihood == kron(ch2.likelihood, ch1.likelihood)`, matching
`FiniteKernels.tensor_kernel` identically. Preserves exact `Rational` arithmetic.
"""
function parallel_channels(ch1::ObservationChannel{T1},
                           ch2::ObservationChannel{T2}) where {T1<:Real,T2<:Real}
    R = promote_type(T1, T2)
    st = _pair_labels(ch1.states, ch2.states)
    ob = _pair_labels(ch1.observations, ch2.observations)
    L = kron(Matrix{R}(ch2.likelihood), Matrix{R}(ch1.likelihood))
    sname = Symbol(ch1.state_name, "_", ch2.state_name)
    oname = Symbol(ch1.obs_name, "_", ch2.obs_name)
    return ObservationChannel{R}(st, ob, L; state_name=sname, obs_name=oname)
end

function parallel_channels(ch1::ObservationChannel, ch2::ObservationChannel,
                           ch3::ObservationChannel, rest::ObservationChannel...)
    acc = parallel_channels(ch1, ch2)
    acc = parallel_channels(acc, ch3)
    for ch in rest
        acc = parallel_channels(acc, ch)
    end
    return acc
end

"""
    joint_observation_channel(ch1::ObservationChannel, ch2::ObservationChannel) -> ObservationChannel

Combine two conditionally independent survey methods observing the **same** ecological state
space (`ch1.states == ch2.states`), producing the joint channel `X → Y_1 × Y_2` with
product likelihood `P(y_1, y_2 | θ) = P_1(y_1 | θ) P_2(y_2 | θ)`.
For example, combining visual search and eDNA sampling at the same site.
"""
function joint_observation_channel(ch1::ObservationChannel{T1},
                                   ch2::ObservationChannel{T2}) where {T1<:Real,T2<:Real}
    ch1.states == ch2.states ||
        throw(MonitoringDomainError(:states, (ch1.states, ch2.states),
                                    "joint_observation_channel requires identical state alphabets"))
    R = promote_type(T1, T2)
    nx = length(ch1.states)
    ny1 = length(ch1.observations)
    ny2 = length(ch2.observations)
    ob = _pair_labels(ch1.observations, ch2.observations)
    L = Matrix{R}(undef, ny1 * ny2, nx)
    for x in 1:nx
        row = 0
        for y2 in 1:ny2, y1 in 1:ny1
            row += 1
            L[row, x] = R(ch1.likelihood[y1, x]) * R(ch2.likelihood[y2, x])
        end
    end
    oname = Symbol(ch1.obs_name, "_", ch2.obs_name)
    return ObservationChannel{R}(ch1.states, ob, L; state_name=ch1.state_name,
                                 obs_name=oname)
end

function _validate_prior(prior::AbstractVector{<:Real}, n::Int)
    length(prior) == n ||
        throw(DimensionMismatch("prior has length $(length(prior)), expected $n"))
    T = eltype(prior)
    atol = _channel_default_atol(T)
    s = zero(T)
    for p in prior
        (isfinite(p) && p >= -atol) ||
            throw(MonitoringDomainError(:prior, p, "prior entries must be nonnegative"))
        s += p
    end
    abs(s - one(T)) <= atol ||
        throw(MonitoringDomainError(:prior, s, "prior must sum to 1, got $s"))
    return prior
end

"""
    marginal_observations(prior::AbstractVector, ch::ObservationChannel) -> Vector

Push a prior belief vector `π` forward through `ch` to obtain the marginal observation
distribution `p(y) = Σ_θ L[y, θ] π(θ)`. Preserves exact `Rational` arithmetic.
"""
function marginal_observations(prior::AbstractVector{S},
                               ch::ObservationChannel{T}) where {S<:Real,T<:Real}
    _validate_prior(prior, length(ch.states))
    R = promote_type(S, T)
    return Matrix{R}(ch.likelihood) * Vector{R}(prior)
end

"""
    posterior_belief(prior::AbstractVector, ch::ObservationChannel) -> NamedTuple
    posterior_belief(prior::AbstractVector, ch::ObservationChannel, obs) -> Vector

Exact Bayesian inversion of `ch : Θ → 𝒴` against `prior` over `Θ`:

- Two-argument form returns `(; evidence, joint, posteriors, inverse)` where
  `joint[y, θ] = L[y, θ] π(θ)`, `evidence[y] = Σ_θ joint[y, θ]`, `posteriors[y]` is
  `nothing` if `evidence[y] == 0` else the exact posterior vector `P(· | y)`, and `inverse`
  is the `|Θ| × |𝒴|` matrix whose columns are `P(· | y)` (zero for zero-evidence signals).
- Three-argument form returns the exact posterior belief vector given observation `obs`
  (a `Symbol` label or `1`-based index), throwing [`MonitoringDomainError`](@ref) if
  `P(obs) == 0`.

Preserves exact `Rational` arithmetic whenever `prior` and `ch` are exact.
"""
function posterior_belief(prior::AbstractVector{S},
                          ch::ObservationChannel{T}) where {S<:Real,T<:Real}
    _validate_prior(prior, length(ch.states))
    R = _exact_prob_eltype(promote_type(S, T))
    ny, nx = size(ch.likelihood)
    p = R[R(x) for x in prior]
    L = Matrix{R}(ch.likelihood)
    joint = Matrix{R}(undef, ny, nx)
    evidence = Vector{R}(undef, ny)
    for y in 1:ny
        s = zero(R)
        for x in 1:nx
            v = L[y, x] * p[x]
            joint[y, x] = v
            s += v
        end
        evidence[y] = s
    end
    posteriors = Vector{Union{Nothing,Vector{R}}}(undef, ny)
    inverse = zeros(R, nx, ny)
    for y in 1:ny
        ev = evidence[y]
        if ev <= zero(R)
            posteriors[y] = nothing
        else
            post = Vector{R}(undef, nx)
            for x in 1:nx
                v = joint[y, x] / ev
                post[x] = v
                inverse[x, y] = v
            end
            posteriors[y] = post
        end
    end
    return (; evidence, joint, posteriors, inverse)
end

function posterior_belief(prior::AbstractVector, ch::ObservationChannel,
                          obs::Union{Symbol,Integer})
    idx = if obs isa Symbol
        i = findfirst(==(obs), ch.observations)
        i === nothing &&
            throw(MonitoringDomainError(:obs, obs,
                                        "observation :$obs not in $(ch.observations)"))
        i
    else
        i = Int(obs)
        (1 <= i <= length(ch.observations)) ||
            throw(MonitoringDomainError(:obs, obs,
                                        "observation index $i out of 1:$(length(ch.observations))"))
        i
    end
    res = posterior_belief(prior, ch)
    post = res.posteriors[idx]
    post === nothing &&
        throw(MonitoringDomainError(:obs, obs,
                                    "observation $(ch.observations[idx]) has zero marginal probability"))
    return post
end

"""
    shannon_mutual_information(prior::AbstractVector, ch::ObservationChannel;
                               base=2.0) -> Float64

Compute the exact Shannon mutual information `I(Θ; Y)` (in bits when `base = 2.0`, nats
when `base = MathConstants.e`) between ecological state `Θ ~ prior` and observation
`Y | Θ ~ ch`.
"""
function shannon_mutual_information(prior::AbstractVector{<:Real}, ch::ObservationChannel;
                                    base::Real=2.0)
    base > 1 || throw(MonitoringDomainError(:base, base, "logarithm base must exceed 1"))
    res = posterior_belief(prior, ch)
    ny, nx = size(ch.likelihood)
    mi = 0.0
    inv_logb = 1.0 / log(Float64(base))
    for y in 1:ny
        py = Float64(res.evidence[y])
        py <= 0.0 && continue
        for x in 1:nx
            px = Float64(prior[x])
            pxy = Float64(res.joint[y, x])
            if pxy > 0.0 && px > 0.0
                mi += pxy * log(pxy / (px * py)) * inv_logb
            end
        end
    end
    return max(0.0, mi)
end

# ==============================================================================
# 5. Domain-specific ObservationChannel constructors (exact Rational-preserving)
# ==============================================================================

function _poisson_binomial_probs(ps::AbstractVector{T}) where {T<:Real}
    K = length(ps)
    probs = zeros(T, K + 1)
    probs[1] = one(T)
    for p in ps
        (0 <= p <= 1) ||
            throw(MonitoringDomainError(:p_detect, p,
                                        "detection probability must lie in [0, 1]"))
        q = one(T) - p
        next = zeros(T, K + 1)
        for k in 0:K
            v = probs[k + 1]
            iszero(v) && continue
            next[k + 1] += v * q
            k < K && (next[k + 2] += v * p)
        end
        probs = next
    end
    return probs
end

"""
    occupancy_channel(p_detect::Real, n_visits::Integer; fp_rate=0,
                      states=[:unoccupied, :occupied], observations=nothing,
                      state_name=:occupancy, obs_name=:detections) -> ObservationChannel
    occupancy_channel(p_detect::AbstractVector{<:Real}; fp_rate=0, kwargs...) -> ObservationChannel

Construct the exact binomial (or Poisson–binomial for visit-varying `p_detect`) site
occupancy detection-count channel mapping `[:unoccupied, :occupied]` to
`[:d0, :d1, ..., :dK]`. Preserves exact `Rational` arithmetic when given rational rates.
"""
function occupancy_channel(p_detect::Real, n_visits::Integer;
                           fp_rate::Real=0,
                           states::AbstractVector=[:unoccupied, :occupied],
                           observations::Union{Nothing,AbstractVector}=nothing,
                           state_name::Symbol=:occupancy,
                           obs_name::Symbol=:detections)
    n_visits >= 1 ||
        throw(MonitoringDomainError(:n_visits, n_visits, "n_visits must be >= 1"))
    (0 <= p_detect <= 1) ||
        throw(MonitoringDomainError(:p_detect, p_detect, "p_detect must lie in [0, 1]"))
    (0 <= fp_rate <= 1) ||
        throw(MonitoringDomainError(:fp_rate, fp_rate, "fp_rate must lie in [0, 1]"))
    R = _exact_prob_eltype(promote_type(typeof(p_detect), typeof(fp_rate)))
    p1 = R(p_detect)
    p0 = R(fp_rate)
    K = Int(n_visits)
    L = Matrix{R}(undef, K + 1, 2)
    for k in 0:K
        c = binomial(K, k)
        L[k + 1, 1] = c * p0^k * (one(R) - p0)^(K - k)
        L[k + 1, 2] = c * p1^k * (one(R) - p1)^(K - k)
    end
    obs = observations === nothing ? Symbol[Symbol(:d, k) for k in 0:K] : observations
    return ObservationChannel{R}(states, obs, L; state_name, obs_name)
end

function occupancy_channel(p_detect::AbstractVector{<:Real};
                           fp_rate=0,
                           states::AbstractVector=[:unoccupied, :occupied],
                           observations::Union{Nothing,AbstractVector}=nothing,
                           state_name::Symbol=:occupancy,
                           obs_name::Symbol=:detections)
    K = length(p_detect)
    K >= 1 || throw(MonitoringDomainError(:p_detect, p_detect, "need at least 1 visit"))
    fp_vec = fp_rate isa Real ? fill(fp_rate, K) : fp_rate
    length(fp_vec) == K ||
        throw(DimensionMismatch("fp_rate vector must match length of p_detect"))
    R = _exact_prob_eltype(promote_type(eltype(p_detect), eltype(fp_vec)))
    col0 = _poisson_binomial_probs(R[R(x) for x in fp_vec])
    col1 = _poisson_binomial_probs(R[R(x) for x in p_detect])
    L = hcat(col0, col1)
    obs = observations === nothing ? Symbol[Symbol(:d, k) for k in 0:K] : observations
    return ObservationChannel{R}(states, obs, L; state_name, obs_name)
end

"""
    edna_availability_channel(θ_avail::Real, n_samples::Integer;
                              states=[:unoccupied, :occupied],
                              state_name=:occupancy, obs_name=:available_samples) -> ObservationChannel

Stage 1 of a 3-level eDNA protocol: maps site occupancy (`[:unoccupied, :occupied]`) to the
number of water samples containing target eDNA (`[:a0, ..., :aJ]`). Preserves exact
`Rational` arithmetic.
"""
function edna_availability_channel(θ_avail::Real, n_samples::Integer;
                                   states::AbstractVector=[:unoccupied, :occupied],
                                   state_name::Symbol=:occupancy,
                                   obs_name::Symbol=:available_samples)
    n_samples >= 1 ||
        throw(MonitoringDomainError(:n_samples, n_samples, "n_samples must be >= 1"))
    (0 <= θ_avail <= 1) ||
        throw(MonitoringDomainError(:theta_avail, θ_avail, "θ_avail must lie in [0, 1]"))
    R = _exact_prob_eltype(typeof(θ_avail))
    θ = R(θ_avail)
    J = Int(n_samples)
    L = zeros(R, J + 1, 2)
    L[1, 1] = one(R)
    for m in 0:J
        L[m + 1, 2] = binomial(J, m) * θ^m * (one(R) - θ)^(J - m)
    end
    obs = Symbol[Symbol(:a, m) for m in 0:J]
    return ObservationChannel{R}(states, obs, L; state_name, obs_name)
end

"""
    edna_pcr_channel(p_pcr::Real, n_samples::Integer, n_pcrs::Integer; fp_pcr=0,
                     state_name=:available_samples, obs_name=:positive_samples) -> ObservationChannel

Stage 2 of a 3-level eDNA protocol: maps the number of eDNA-positive water samples
(`[:a0, ..., :aJ]`) to the number of samples yielding at least one positive qPCR replicate
out of `n_pcrs` (`[:s0, ..., :sJ]`), with optional PCR false-positive rate `fp_pcr`.
Preserves exact `Rational` arithmetic.
"""
function edna_pcr_channel(p_pcr::Real, n_samples::Integer, n_pcrs::Integer;
                          fp_pcr::Real=0,
                          state_name::Symbol=:available_samples,
                          obs_name::Symbol=:positive_samples)
    (n_samples >= 1 && n_pcrs >= 1) ||
        throw(MonitoringDomainError(:n_samples, (n_samples, n_pcrs),
                                    "n_samples and n_pcrs must be >= 1"))
    (0 <= p_pcr <= 1 && 0 <= fp_pcr <= 1) ||
        throw(MonitoringDomainError(:p_pcr, (p_pcr, fp_pcr),
                                    "p_pcr and fp_pcr must lie in [0, 1]"))
    R = _exact_prob_eltype(promote_type(typeof(p_pcr), typeof(fp_pcr)))
    p1 = one(R) - (one(R) - R(p_pcr))^Int(n_pcrs)
    p0 = one(R) - (one(R) - R(fp_pcr))^Int(n_pcrs)
    J = Int(n_samples)
    L = zeros(R, J + 1, J + 1)
    for m in 0:J
        # Convolution of Binomial(m, p1) and Binomial(J - m, p0)
        for k1 in 0:m
            prob1 = binomial(m, k1) * p1^k1 * (one(R) - p1)^(m - k1)
            iszero(prob1) && continue
            for k0 in 0:(J - m)
                prob0 = binomial(J - m, k0) * p0^k0 * (one(R) - p0)^(J - m - k0)
                iszero(prob0) && continue
                L[k1 + k0 + 1, m + 1] += prob1 * prob0
            end
        end
    end
    st = Symbol[Symbol(:a, m) for m in 0:J]
    ob = Symbol[Symbol(:s, s) for s in 0:J]
    return ObservationChannel{R}(st, ob, L; state_name, obs_name)
end

"""
    multiscale_edna_channel(θ_avail::Real, p_pcr::Real, n_samples::Integer,
                            n_pcrs::Integer; fp_pcr=0,
                            states=[:unoccupied, :occupied],
                            state_name=:occupancy,
                            obs_name=:positive_samples) -> ObservationChannel

Composite 3-level eDNA observation channel constructed by exact sequential composition
`compose_channels(edna_availability_channel(θ_avail, n_samples), edna_pcr_channel(p_pcr,
n_samples, n_pcrs; fp_pcr))`. Preserves exact `Rational` arithmetic when given exact inputs.
"""
function multiscale_edna_channel(θ_avail::Real, p_pcr::Real, n_samples::Integer,
                                 n_pcrs::Integer;
                                 fp_pcr::Real=0,
                                 states::AbstractVector=[:unoccupied, :occupied],
                                 state_name::Symbol=:occupancy,
                                 obs_name::Symbol=:positive_samples)
    c1 = edna_availability_channel(θ_avail, n_samples; states, state_name)
    c2 = edna_pcr_channel(p_pcr, n_samples, n_pcrs; fp_pcr, obs_name)
    return compose_channels(c1, c2)
end

"""
    nmixture_channel(p_detect::Real, max_N::Integer; n_visits=1,
                     states=nothing, observations=nothing,
                     state_name=:abundance, obs_name=:count) -> ObservationChannel

Exact binomial-thinning observation channel for an N-mixture count protocol: maps latent
true abundance `N ∈ {0, ..., max_N}` to the observed count `y ∈ {0, ..., n_visits * max_N}`
(`y ~ Binomial(n_visits * N, p_detect)`). Preserves exact `Rational` arithmetic.
"""
function nmixture_channel(p_detect::Real, max_N::Integer;
                          n_visits::Integer=1,
                          states::Union{Nothing,AbstractVector}=nothing,
                          observations::Union{Nothing,AbstractVector}=nothing,
                          state_name::Symbol=:abundance,
                          obs_name::Symbol=:count)
    (max_N >= 1 && n_visits >= 1) ||
        throw(MonitoringDomainError(:max_N, (max_N, n_visits),
                                    "max_N and n_visits must be >= 1"))
    (0 <= p_detect <= 1) ||
        throw(MonitoringDomainError(:p_detect, p_detect, "p_detect must lie in [0, 1]"))
    R = _exact_prob_eltype(typeof(p_detect))
    p = R(p_detect)
    q = one(R) - p
    K = Int(n_visits)
    M = Int(max_N)
    max_y = K * M
    L = zeros(R, max_y + 1, M + 1)
    for N in 0:M
        trials = K * N
        for y in 0:trials
            L[y + 1, N + 1] = binomial(BigInt(trials), BigInt(y)) * p^y * q^(trials - y)
        end
    end
    st = states === nothing ? Symbol[Symbol(:N, N) for N in 0:M] : states
    ob = observations === nothing ? Symbol[Symbol(:y, y) for y in 0:max_y] : observations
    return ObservationChannel{R}(st, ob, L; state_name, obs_name)
end

"""
    cmr_detection_channel(p_capture::Real, n_occasions::Integer;
                          states=[:not_present, :present],
                          state_name=:presence, obs_name=:captures) -> ObservationChannel
    cmr_detection_channel(φ::AbstractVector{<:Real}, p::AbstractVector{<:Real};
                          state_name=:release_cohort, obs_name=:first_recapture) -> ObservationChannel

Construct a capture–recapture observation channel (preserving exact `Rational` arithmetic):

- Two-argument scalar form `(p_capture, n_occasions)`: binomial capture-count channel
  mapping `[:not_present, :present]` to `[:c0, ..., :cK]`.
- Vector CJS form `(φ, p)` of length `K = T - 1`: exact CJS m-array channel mapping release
  cohort `[:cohort_1, ..., :cohort_K]` to first-recapture outcome
  `[:recap_2, ..., :recap_T, :never]`.
"""
function cmr_detection_channel(p_capture::Real, n_occasions::Integer;
                               states::AbstractVector=[:not_present, :present],
                               state_name::Symbol=:presence,
                               obs_name::Symbol=:captures)
    obs = Symbol[Symbol(:c, k) for k in 0:Int(n_occasions)]
    return occupancy_channel(p_capture, n_occasions; fp_rate=0, states, observations=obs,
                             state_name, obs_name)
end

function cmr_detection_channel(φ::AbstractVector{T1}, p::AbstractVector{T2};
                               state_name::Symbol=:release_cohort,
                               obs_name::Symbol=:first_recapture) where {T1<:Real,T2<:Real}
    K = length(φ)
    (K >= 1 && length(p) == K) ||
        throw(DimensionMismatch("φ and p must have equal length >= 1"))
    R = _exact_prob_eltype(promote_type(T1, T2))
    φv = R[R(x) for x in φ]
    pv = R[R(x) for x in p]
    all(x -> 0 <= x <= 1, φv) && all(x -> 0 <= x <= 1, pv) ||
        throw(MonitoringDomainError(:phi, (φ, p), "φ and p must lie in [0, 1]"))
    L = zeros(R, K + 1, K)
    for i in 1:K
        acc = φv[i]
        row_sum = zero(R)
        for j in i:K
            if j > i
                acc *= (one(R) - pv[j - 1]) * φv[j]
            end
            qij = acc * pv[j]
            L[j, i] = qij
            row_sum += qij
        end
        L[K + 1, i] = one(R) - row_sum
    end
    st = Symbol[Symbol(:cohort_, i) for i in 1:K]
    ob = vcat(Symbol[Symbol(:recap_, j + 1) for j in 1:K], :never)
    return ObservationChannel{R}(st, ob, L; state_name, obs_name)
end
