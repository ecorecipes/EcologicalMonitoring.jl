# EcologicalInterfaces adapters, extension stubs, Tables.jl row access, and Base.show.

# ==============================================================================
# 1. EcologicalInterfaces: parameter_draws & draw_weights
# ==============================================================================

function _draw_rng(seed::Integer, rng::Union{Nothing, AbstractRNG})
    return rng === nothing ? Xoshiro(seed) : rng
end

function EcologicalInterfaces.draw_weights(::AbstractMonitoringFit; n_draws::Integer = 2000)
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / Int(n_draws), Int(n_draws))
end

function EcologicalInterfaces.parameter_draws(
        fit::OccupancyModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    nψ = size(fit.data.site_covariates, 2)
    np = size(fit.data.obs_covariates, 3)
    Xψ = fit.data.site_covariates
    Xp = fit.data.obs_covariates
    ψ_draws = Vector{Float64}(undef, n_draws)
    p_draws = Vector{Float64}(undef, n_draws)
    p_fn = _OccMeanP(Xp, nψ, np)
    for k in 1:n_draws
        θk = view(Z, :, k)
        ψ_draws[k] = mean(logistic.(Xψ * view(θk, 1:nψ)))
        p_draws[k] = p_fn(θk)
    end
    return (; psi = ψ_draws, p = p_draws)
end

function EcologicalInterfaces.parameter_draws(
        fit::FalsePositiveOccupancyModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    ψ = logistic.(vec(Z[1, :]))
    p11 = logistic.(vec(Z[2, :]))
    p10 = p11 .* logistic.(vec(Z[3, :]))
    if fit.b !== nothing
        b = logistic.(vec(Z[4, :]))
        return (; psi = ψ, p11, p10, b)
    end
    return (; psi = ψ, p11, p10)
end

function EcologicalInterfaces.parameter_draws(
        fit::DynamicOccupancyModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    T = size(fit.data.detections, 2)
    ψ1 = Vector{Float64}(undef, n_draws)
    γ = Vector{Float64}(undef, n_draws)
    ε = Vector{Float64}(undef, n_draws)
    p = Vector{Float64}(undef, n_draws)
    for k in 1:n_draws
        a, b, c, d = _dyn_unpack(
            view(Z, :, k), T, fit.time_varying_gamma,
            fit.time_varying_epsilon, fit.time_varying_p
        )
        ψ1[k] = a
        γ[k] = mean(b)
        ε[k] = mean(c)
        p[k] = mean(d)
    end
    return (; psi1 = ψ1, gamma = γ, epsilon = ε, p)
end

function EcologicalInterfaces.parameter_draws(
        fit::MultiscaleOccupancyModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    ψ = logistic.(vec(Z[1, :]))
    θa = logistic.(vec(Z[2, :]))
    p = logistic.(vec(Z[3, :]))
    if fit.q !== nothing
        q = p .* logistic.(vec(Z[4, :]))
        return (; psi = ψ, theta = θa, p, q)
    end
    return (; psi = ψ, theta = θa, p)
end

function EcologicalInterfaces.parameter_draws(
        fit::NMixtureModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    nλ = size(fit.data.lambda_covariates, 2)
    np = size(fit.data.p_covariates, 3)
    Xλ = fit.data.lambda_covariates
    p_fn = _OccMeanP(fit.data.p_covariates, nλ, np)
    λ_draws = Vector{Float64}(undef, n_draws)
    p_draws = Vector{Float64}(undef, n_draws)
    for k in 1:n_draws
        θk = view(Z, :, k)
        λ_draws[k] = mean(exp.(Xλ * view(θk, 1:nλ)))
        p_draws[k] = p_fn(θk)
    end
    if fit.mixture === :negbin
        disp = exp.(vec(Z[end, :]))
        return (; lambda = λ_draws, p = p_draws, dispersion = disp)
    elseif fit.mixture === :zip
        zi = logistic.(vec(Z[end, :]))
        return (; lambda = λ_draws, p = p_draws, zero_inflation = zi)
    end
    return (; lambda = λ_draws, p = p_draws)
end

function EcologicalInterfaces.parameter_draws(
        fit::DistanceModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    r = _draw_rng(seed, rng)
    Z = _mvnormal_draws(r, fit.coef, fit.vcov, n_draws)
    w = fit.data.truncation
    st = fit.data.survey_type
    pa_draws = Vector{Float64}(undef, n_draws)
    eff_draws = Vector{Float64}(undef, n_draws)
    D_draws = Vector{Float64}(undef, n_draws)
    # Include encounter-rate log-normal uncertainty alongside detection-function draws
    σ_er = sqrt(log1p(fit.encounter_rate_cv^2))
    n_det = fit.n_obs
    L_tot = sum(fit.data.effort)
    cov_area = st === :line ? (2.0 * w * L_tot) : (L_tot * pi * w * w)
    for k in 1:n_draws
        pa = Float64(_dist_pa(view(Z, :, k), fit.key, st, w))
        pa_draws[k] = pa
        eff_draws[k] = st === :line ? w * pa : w * sqrt(pa)
        er_mult = exp(σ_er * randn(r) - 0.5 * σ_er^2)
        D_draws[k] = (n_det * er_mult) / (cov_area * pa)
    end
    if fit.key === :half_normal
        sig = exp.(vec(Z[1, :]))
        return st === :line ?
            (; density = D_draws, sigma = sig, esw = eff_draws, p_a = pa_draws) :
            (; density = D_draws, sigma = sig, edr = eff_draws, p_a = pa_draws)
    elseif fit.key === :hazard_rate
        sig = exp.(vec(Z[1, :]))
        shp = 1.0 .+ exp.(vec(Z[2, :]))
        return st === :line ?
            (; density = D_draws, sigma = sig, shape = shp, esw = eff_draws, p_a = pa_draws) :
            (; density = D_draws, sigma = sig, shape = shp, edr = eff_draws, p_a = pa_draws)
    else
        a1 = logistic.(vec(Z[1, :]))
        return st === :line ?
            (; density = D_draws, a1, esw = eff_draws, p_a = pa_draws) :
            (; density = D_draws, a1, edr = eff_draws, p_a = pa_draws)
    end
end

function EcologicalInterfaces.parameter_draws(
        fit::RemovalModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    return (; N = fit.total_removed .+ exp.(vec(Z[1, :])), p = logistic.(vec(Z[2, :])))
end

function EcologicalInterfaces.parameter_draws(
        fit::ClosedCMRModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    N = fit.n_captured .+ exp.(vec(Z[1, :]))
    if fit.model === :M0
        return (; N, p = logistic.(vec(Z[2, :])))
    elseif fit.model === :Mb
        return (; N, p = logistic.(vec(Z[2, :])), c = logistic.(vec(Z[3, :])))
    else
        p_mean = [mean(logistic.(view(Z, 2:(fit.n_occasions + 1), k))) for k in 1:n_draws]
        return (; N, p = p_mean)
    end
end

function EcologicalInterfaces.parameter_draws(
        fit::CJSModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    nφ = size(fit.phi_design, 2)
    φ_draws = [mean(logistic.(fit.phi_design * view(Z, 1:nφ, k))) for k in 1:n_draws]
    p_draws = [
        mean(logistic.(fit.p_design * view(Z, (nφ + 1):size(Z, 1), k)))
            for k in 1:n_draws
    ]
    return (; phi = φ_draws, p = p_draws)
end

function EcologicalInterfaces.parameter_draws(
        fit::PradelModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    K = length(fit.phi)
    # Use intercept/mean on natural scale via constant or per-interval average
    nφ = count(s -> startswith(String(s), "phi"), fit.param_names)
    nf = count(s -> startswith(String(s), "f_"), fit.param_names)
    φ = [mean(logistic.(view(Z, 1:nφ, k))) for k in 1:n_draws]
    f = [mean(exp.(view(Z, (nφ + 1):(nφ + nf), k))) for k in 1:n_draws]
    p = [mean(logistic.(view(Z, (nφ + nf + 1):size(Z, 1), k))) for k in 1:n_draws]
    λ = φ .+ f
    γ = φ ./ λ
    return (; phi = φ, f, p, lambda = λ, gamma = γ)
end

function EcologicalInterfaces.parameter_draws(
        fit::POPANModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    nφ = count(s -> startswith(String(s), "phi"), fit.param_names)
    np = count(s -> startswith(String(s), "p_"), fit.param_names)
    N = fit.n_captured .+ exp.(vec(Z[end, :]))
    φ = [mean(logistic.(view(Z, 1:nφ, k))) for k in 1:n_draws]
    p = [mean(logistic.(view(Z, (nφ + 1):(nφ + np), k))) for k in 1:n_draws]
    return (; N, phi = φ, p)
end

function EcologicalInterfaces.parameter_draws(
        fit::SCRModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    return (; density = exp.(vec(Z[1, :])), g0 = exp.(vec(Z[2, :])), sigma = exp.(vec(Z[3, :])))
end

function EcologicalInterfaces.parameter_draws(
        fit::IntegratedPopulationModel;
        n_draws::Integer = 2000,
        seed::Integer = 1,
        rng::Union{Nothing, AbstractRNG} = nothing
    )
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    Z = _mvnormal_draws(_draw_rng(seed, rng), fit.coef, fit.vcov, n_draws)
    has_cmr = fit.p_cmr !== nothing
    has_sigma = fit.sigma_obs !== nothing
    φ_j = Vector{Float64}(undef, n_draws)
    φ_a = Vector{Float64}(undef, n_draws)
    f = Vector{Float64}(undef, n_draws)
    N_init = Vector{Float64}(undef, n_draws)
    λ = Vector{Float64}(undef, n_draws)
    p_cmr = has_cmr ? Vector{Float64}(undef, n_draws) : nothing
    r = fit.data.fecundity_scale
    bs = fit.data.breeding_stages
    for k in 1:n_draws
        a, b, c, pm, n1, _ = _ipm_unpack(view(Z, :, k), has_cmr, has_sigma)
        φ_j[k] = a
        φ_a[k] = b
        f[k] = c
        N_init[k] = n1
        λ[k] = _ipm_lambda(a, b, c, r, bs)
        if p_cmr !== nothing
            p_cmr[k] = pm
        end
    end
    return p_cmr !== nothing ? (; phi_j = φ_j, phi_a = φ_a, f, p_cmr, lambda = λ, N_init) :
        (; phi_j = φ_j, phi_a = φ_a, f, lambda = λ, N_init)
end

# ==============================================================================
# 2. EcologicalInterfaces: MonitoringDesignProblem (simulation adapter)
# ==============================================================================

"""
    MonitoringDesignProblem(parameters, horizon; action_effect=(θ, action) -> θ,
                            fecundity_scale=0.5, breeding_stages=:all,
                            action=no_intervention, exact=false)

Immutable stochastic population-projection problem parameterised by demographic rates from a
fitted monitoring model (for example, [`IntegratedPopulationModel`](@ref) or
[`CJSModel`](@ref)), implementing the four `EcologicalInterfaces` simulation adapter verbs:
`with_parameters`, `apply_action`, `simulate`, and `outcome`.

`parameters` is a `NamedTuple` containing at least `(:phi_j, :phi_a, :f, :N_init)` (matching
`parameter_draws(::IntegratedPopulationModel)`). `action_effect(θ, action)` returns updated
parameters under management intervention `action` (default: unchanged for
`no_intervention`).

- By default (`exact = false`), `simulate(prob; rng)` projects a single stochastic 2-stage
  Poisson–binomial branching trajectory over `horizon` years and `outcome(prob, sol)` returns
  `(; final_abundance, mean_abundance, persisted)`.
- Pass `exact = true` to opt into zero-variance analytical 2-stage Galton–Watson evaluation
  inside `simulate` and `outcome` (matching [`expected_outcome`](@ref) without Monte Carlo
  sampling, ideal for VOI and decision-analysis loops). Regardless of `exact`, call
  [`expected_outcome`](@ref) directly to obtain exact analytical conditional means, variances,
  and persistence probabilities.
"""
struct MonitoringDesignProblem{P <: NamedTuple, F, A}
    parameters::P
    horizon::Int
    action_effect::F
    fecundity_scale::Float64
    breeding_stages::Symbol
    action::A
    exact::Bool
    function MonitoringDesignProblem(
            parameters::P, horizon::Integer;
            action_effect::F = (θ, _) -> θ,
            fecundity_scale::Real = 0.5,
            breeding_stages::Symbol = :all,
            action::A = no_intervention,
            exact::Bool = false
        ) where {P <: NamedTuple, F, A}
        horizon >= 1 ||
            throw(MonitoringDomainError(:horizon, horizon, "horizon must be >= 1"))
        breeding_stages in (:all, :adults) ||
            throw(ArgumentError("breeding_stages must be :all or :adults"))
        return new{P, F, A}(
            parameters, Int(horizon), action_effect, Float64(fecundity_scale),
            breeding_stages, action, exact
        )
    end
end

function EcologicalInterfaces.with_parameters(prob::MonitoringDesignProblem, θ::NamedTuple)
    merged = merge(prob.parameters, θ)
    return MonitoringDesignProblem(
        merged, prob.horizon; action_effect = prob.action_effect,
        fecundity_scale = prob.fecundity_scale,
        breeding_stages = prob.breeding_stages,
        action = prob.action,
        exact = prob.exact
    )
end

function EcologicalInterfaces.apply_action(
        prob::MonitoringDesignProblem,
        ::NoIntervention
    )
    return prob
end

function EcologicalInterfaces.apply_action(prob::MonitoringDesignProblem, action)
    return MonitoringDesignProblem(
        prob.parameters, prob.horizon;
        action_effect = prob.action_effect,
        fecundity_scale = prob.fecundity_scale,
        breeding_stages = prob.breeding_stages,
        action = action,
        exact = prob.exact
    )
end

function _resolve_design_branching_params(prob::MonitoringDesignProblem)
    θ = prob.action === no_intervention ? prob.parameters :
        prob.action_effect(prob.parameters, prob.action)
    φ_j = clamp(Float64(θ.phi_j), 0.0, 1.0)
    φ_a = clamp(Float64(θ.phi_a), 0.0, 1.0)
    f = max(Float64(θ.f), 0.0)
    N0 = max(round(Int, Float64(get(θ, :N_init, 100.0))), 0)
    r = prob.fecundity_scale
    λ = max(_ipm_lambda(φ_j, φ_a, f, r, prob.breeding_stages), 1.0e-9)
    frac1 = prob.breeding_stages === :all ? clamp(r * f * φ_j / λ, 0.0, 1.0) :
        clamp(r * f * φ_j / (λ + r * f * φ_j), 0.0, 1.0)
    n1 = round(Int, N0 * frac1)
    n2 = N0 - n1
    return φ_j, φ_a, f, r, n1, n2
end

"""
    expected_outcome(prob::MonitoringDesignProblem) -> NamedTuple
    expected_outcome(prob::MonitoringDesignProblem, θ::NamedTuple) -> NamedTuple
    expected_outcome(prob::MonitoringDesignProblem, θ::NamedTuple, action) -> NamedTuple

Analytically evaluate the exact conditional expectation, demographic variance, and
persistence probability of the 2-stage Poisson–binomial branching process defined by
[`MonitoringDesignProblem`](@ref) without Monte Carlo sampling.

Using exact Poisson thinning (``\\mathrm{Binomial}(\\mathrm{Poisson}(B r f), \\phi_j) =
\\mathrm{Poisson}(B r f \\phi_j)``), the stage vector ``(N_{1,t}, N_{2,t})`` forms an exact
2-type Galton–Watson branching process whose mean vector ``\\mu_t``, stage covariance
``\\Sigma_t``, trajectory-mean variance ``\\mathrm{Var}(\\bar{N})``, and finite-horizon
extinction probability ``q_1^{(t)\\,n_{1,0}} q_2^{(t)\\,n_{2,0}}`` (via exact 2-type PGF
iteration) are computed to machine precision in ``O(H)`` operations.

Returns a `NamedTuple` with fields:
- `final_abundance`, `mean_abundance`, `persisted`: exact expectations matching the keys of
  `outcome(prob, sol)`.
- `final_abundance_var`, `mean_abundance_var`, `persisted_var`: exact conditional
  demographic variances (directly usable as Rao–Blackwellised `within_variances` in global
  sensitivity analyses).
- `extinction_probability`: exact ``\\mathbb{P}(N_H = 0)``.
- `mean_trajectory`, `variance_trajectory`, `persistence_trajectory`: length-`horizon + 1`
  exact trajectories from year `0` through `horizon`.
- `action`: the evaluated management action.
"""
function expected_outcome(prob::MonitoringDesignProblem)
    φ_j, φ_a, f, r, n1, n2 = _resolve_design_branching_params(prob)
    H = prob.horizon
    is_all = prob.breeding_stages === :all
    ρ = max(0.0, r * f * φ_j)
    va = φ_a * (1.0 - φ_a)

    # 2x2 mean projection matrix A: [A11 A12; A21 A22]
    A11 = is_all ? ρ : 0.0
    A12 = ρ
    A21 = φ_a
    A22 = φ_a

    mean_traj = Vector{Float64}(undef, H + 1)
    var_traj = Vector{Float64}(undef, H + 1)
    pers_traj = Vector{Float64}(undef, H + 1)
    s11_vec = Vector{Float64}(undef, H + 1)
    s12_vec = Vector{Float64}(undef, H + 1)
    s22_vec = Vector{Float64}(undef, H + 1)

    μ1 = Float64(n1)
    μ2 = Float64(n2)
    s11 = 0.0
    s12 = 0.0
    s22 = 0.0
    q1 = 0.0
    q2 = 0.0

    mean_traj[1] = μ1 + μ2
    var_traj[1] = 0.0
    s11_vec[1] = 0.0
    s12_vec[1] = 0.0
    s22_vec[1] = 0.0
    p_ext = (n1 == 0 && n2 == 0) ? 1.0 : 0.0
    pers_traj[1] = 1.0 - p_ext

    @inbounds for t in 1:H
        # Exact covariance recursion: Σ_t = A * Σ_{t-1} * A' + diag(ρ * E[B], φ_a*(1-φ_a)*E[N])
        m11 = A11 * s11 + A12 * s12
        m12 = A11 * s12 + A12 * s22
        m21 = A21 * s11 + A22 * s12
        m22 = A21 * s12 + A22 * s22

        eb = is_all ? (μ1 + μ2) : μ2
        en = μ1 + μ2
        ns11 = m11 * A11 + m12 * A12 + ρ * eb
        ns12 = m11 * A21 + m12 * A22
        ns22 = m21 * A21 + m22 * A22 + va * en
        s11, s12, s22 = ns11, ns12, ns22

        # Exact mean recursion: μ_t = A * μ_{t-1}
        nμ1 = A11 * μ1 + A12 * μ2
        nμ2 = A21 * μ1 + A22 * μ2
        μ1, μ2 = nμ1, nμ2

        # Exact 2-type PGF extinction probability recursion: q^(t) = g(q^(t-1))
        surv_term = 1.0 - φ_a + φ_a * q2
        rec_term = exp(ρ * (q1 - 1.0))
        nq2 = rec_term * surv_term
        nq1 = is_all ? nq2 : surv_term
        q1 = clamp(nq1, 0.0, 1.0)
        q2 = clamp(nq2, 0.0, 1.0)

        p_pers = if n1 == 0 && n2 == 0
            p_ext = 1.0
            0.0
        elseif (n1 > 0 && q1 <= 0.0) || (n2 > 0 && q2 <= 0.0)
            p_ext = 0.0
            1.0
        else
            log_pe = (n1 > 0 ? Float64(n1) * log(q1) : 0.0) +
                (n2 > 0 ? Float64(n2) * log(q2) : 0.0)
            p_ext = exp(log_pe)
            clamp(-expm1(log_pe), 0.0, 1.0)
        end

        mean_traj[t + 1] = μ1 + μ2
        var_traj[t + 1] = max(0.0, s11 + 2.0 * s12 + s22)
        pers_traj[t + 1] = p_pers
        s11_vec[t + 1] = s11
        s12_vec[t + 1] = s12
        s22_vec[t + 1] = s22
    end

    # Exact O(H) variance of mean_abundance = (1 / (H + 1)) * ∑_{t=0}^H N_t
    # using Cov(N_{t+k}, N_t) = (1' A^k) * (Σ_t * 1)
    W1 = Vector{Float64}(undef, H)
    W2 = Vector{Float64}(undef, H)
    w1, w2 = 1.0, 1.0
    c1, c2 = 0.0, 0.0
    @inbounds for k in 1:H
        nw1 = w1 * A11 + w2 * A21
        nw2 = w1 * A12 + w2 * A22
        w1, w2 = nw1, nw2
        c1 += w1
        c2 += w2
        W1[k] = c1
        W2[k] = c2
    end
    sum_var = 0.0
    @inbounds for idx in 1:(H + 1)
        sum_var += var_traj[idx]
    end
    @inbounds for t in 0:(H - 1)
        idx = t + 1
        rem = H - t
        sig_row1 = s11_vec[idx] + s12_vec[idx]
        sig_row2 = s12_vec[idx] + s22_vec[idx]
        sum_var += 2.0 * (W1[rem] * sig_row1 + W2[rem] * sig_row2)
    end
    mean_ab = mean(mean_traj)
    mean_ab_var = max(0.0, sum_var / Float64((H + 1) * (H + 1)))
    p_pers_end = pers_traj[end]

    return (;
        final_abundance = mean_traj[end],
        mean_abundance = mean_ab,
        persisted = p_pers_end,
        final_abundance_var = var_traj[end],
        mean_abundance_var = mean_ab_var,
        persisted_var = max(0.0, p_pers_end * p_ext),
        extinction_probability = p_ext,
        mean_trajectory = mean_traj,
        variance_trajectory = var_traj,
        persistence_trajectory = pers_traj,
        action = prob.action,
    )
end

function expected_outcome(prob::MonitoringDesignProblem, θ::NamedTuple)
    return expected_outcome(with_parameters(prob, θ))
end

function expected_outcome(prob::MonitoringDesignProblem, θ::NamedTuple, action)
    p = with_parameters(prob, θ)
    p_act = MonitoringDesignProblem(
        p.parameters, p.horizon;
        action_effect = p.action_effect,
        fecundity_scale = p.fecundity_scale,
        breeding_stages = p.breeding_stages,
        action = action,
        exact = p.exact
    )
    return expected_outcome(p_act)
end

function EcologicalInterfaces.simulate(
        prob::MonitoringDesignProblem;
        rng::AbstractRNG = Xoshiro(1)
    )
    if prob.exact
        ex = expected_outcome(prob)
        return (;
            trajectory = ex.mean_trajectory,
            variance_trajectory = ex.variance_trajectory,
            persistence_trajectory = ex.persistence_trajectory,
            action = prob.action,
        )
    end
    φ_j, φ_a, f, r, n1, n2 = _resolve_design_branching_params(prob)
    traj = Vector{Int}(undef, prob.horizon + 1)
    traj[1] = n1 + n2
    for t in 1:(prob.horizon)
        breeders = prob.breeding_stages === :all ? (n1 + n2) : n2
        offspring = breeders > 0 && f > 0 ? rand(rng, Poisson(breeders * r * f)) : 0
        next_n1 = offspring > 0 ? rand(rng, Binomial(offspring, φ_j)) : 0
        next_n2 = (n1 + n2) > 0 ? rand(rng, Binomial(n1 + n2, φ_a)) : 0
        n1, n2 = next_n1, next_n2
        traj[t + 1] = n1 + n2
    end
    return (; trajectory = traj, action = prob.action)
end

function EcologicalInterfaces.outcome(::MonitoringDesignProblem, sol::NamedTuple)
    tr = sol.trajectory
    pers = if haskey(sol, :persistence_trajectory)
        Float64(sol.persistence_trajectory[end])
    else
        tr[end] > 0 ? 1.0 : 0.0
    end
    return (;
        final_abundance = Float64(tr[end]), mean_abundance = mean(Float64.(tr)),
        persisted = pers,
    )
end

# ==============================================================================
# 3. Extension stubs (throw MissingMonitoringExtensionError until loaded)
# ==============================================================================

"""
    to_finite_kernel(ch::ObservationChannel; atol=...) -> FiniteKernel

Convert an [`ObservationChannel`](@ref) to a `FiniteKernels.FiniteKernel` preserving exact
`Rational` entries when present. Requires `using FiniteKernels` (extension
`EcologicalMonitoringFiniteKernelsExt`).
"""
function to_finite_kernel(ch::ObservationChannel; kwargs...)
    ext = Base.get_extension(EcologicalMonitoring, :EcologicalMonitoringFiniteKernelsExt)
    ext === nothing &&
        throw(MissingMonitoringExtensionError(:to_finite_kernel, :FiniteKernels))
    return ext._to_finite_kernel(ch; kwargs...)
end

"""
    from_finite_kernel(k) -> ObservationChannel

Convert a `FiniteKernels.FiniteKernel` to an [`ObservationChannel`](@ref), preserving exact
`Rational` entries and column-major joint-state labels. Requires `using FiniteKernels`
(extension `EcologicalMonitoringFiniteKernelsExt`).
"""
function from_finite_kernel(k; kwargs...)
    ext = Base.get_extension(EcologicalMonitoring, :EcologicalMonitoringFiniteKernelsExt)
    ext === nothing &&
        throw(MissingMonitoringExtensionError(:from_finite_kernel, :FiniteKernels))
    return ext._from_finite_kernel(k; kwargs...)
end

"""
    to_experiment(ch::ObservationChannel; cost=0) -> Experiment

Convert an [`ObservationChannel`](@ref) to a `DecisionAnalysis.Experiment` for exact EVSI,
Blackwell garbling, and `survey_or_act` analysis. Preserves exact `Rational` likelihoods.
Requires `using DecisionAnalysis` (extension `EcologicalMonitoringDecisionAnalysisExt`).
"""
function to_experiment(ch::ObservationChannel; kwargs...)
    ext = Base.get_extension(EcologicalMonitoring, :EcologicalMonitoringDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMonitoringExtensionError(:to_experiment, :DecisionAnalysis))
    return ext._to_experiment(ch; kwargs...)
end

"""
    monitoring_study_design(kind::Symbol; kwargs...) -> MonitoringStudyDesign

Construct a `DecisionAnalysis.AbstractStudyDesign` wrapping an ecological monitoring
protocol (`kind ∈ (:occupancy, :multiscale_edna, :nmixture, :distance)`) so that
`DecisionAnalysis.evsi`, `enbs_curve`, and `optimal_sample_size` work out of the box.
Requires `using DecisionAnalysis` (extension `EcologicalMonitoringDecisionAnalysisExt`).
"""
function monitoring_study_design(kind::Symbol; kwargs...)
    ext = Base.get_extension(EcologicalMonitoring, :EcologicalMonitoringDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMonitoringExtensionError(:monitoring_study_design, :DecisionAnalysis))
    return ext._monitoring_study_design(kind; kwargs...)
end

"""
    compare_channels_mi_evsi(problem, channels; costs=nothing, base=2.0) -> Vector{NamedTuple}

Compare candidate [`ObservationChannel`](@ref)s against a finite single-prior
`DecisionAnalysis.DecisionProblem` on both Shannon mutual information (`mi`, in logarithm
`base`, default `2.0` bits) and decision-theoretic value of sample information (`evsi`,
`enbs = evsi - cost`, and `evpi_fraction = evsi / evpi`).

`channels` may be a `NamedTuple`, `AbstractDict`, vector of `name => channel` pairs, or
vector of `ObservationChannel`s. `costs` may be `nothing` (all zero), a numeric vector
matching `channels`, or a `NamedTuple`/`AbstractDict` keyed by channel name.

Returns a `Vector{NamedTuple}` ranked descending by `enbs` (then `evsi`) with fields
`(; channel, mi, evsi, cost, enbs, evpi_fraction, mi_rank, evsi_rank, rank_reversal)`,
where `rank_reversal = (mi_rank != evsi_rank)` flags channels whose Shannon information
ranking disagrees with their decision-value ranking.

Requires `using DecisionAnalysis` (extension `EcologicalMonitoringDecisionAnalysisExt`).
"""
function compare_channels_mi_evsi(problem, channels; costs = nothing, base::Real = 2.0)
    ext = Base.get_extension(EcologicalMonitoring, :EcologicalMonitoringDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingMonitoringExtensionError(:compare_channels_mi_evsi, :DecisionAnalysis))
    return ext._compare_channels_mi_evsi(problem, channels; costs, base)
end

# ==============================================================================
# 4. Tables.jl row access
# ==============================================================================

Tables.istable(::Type{<:AbstractMonitoringFit}) = true
Tables.rowaccess(::Type{<:AbstractMonitoringFit}) = true

function Tables.rows(fit::AbstractMonitoringFit)
    ci = StatsAPI.confint(fit)
    return [
        (;
            parameter = fit.param_names[i], estimate = fit.coef[i], se = fit.se[i],
            lower_95 = ci[i, 1], upper_95 = ci[i, 2],
        ) for i in eachindex(fit.coef)
    ]
end

Tables.istable(::Type{ModelComparisonTable}) = true
Tables.rowaccess(::Type{ModelComparisonTable}) = true

function Tables.rows(t::ModelComparisonTable)
    return [
        (;
            model = t.names[i], loglik = t.loglik[i], k = t.k[i], n_obs = t.n_obs[i],
            aic = t.aic[i], aicc = t.aicc[i], bic = t.bic[i], delta = t.delta[i],
            weight = t.weight[i],
        ) for i in eachindex(t.names)
    ]
end

Tables.istable(::Type{<:ObservationChannel}) = true
Tables.rowaccess(::Type{<:ObservationChannel}) = true

function Tables.rows(ch::ObservationChannel)
    rows = NamedTuple[]
    for (j, st) in enumerate(ch.states), (i, ob) in enumerate(ch.observations)
        push!(rows, (; state = st, observation = ob, probability = ch.likelihood[i, j]))
    end
    return rows
end

# ==============================================================================
# 5. Plain-text & Markdown Base.show formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
    x isa Rational && return isone(denominator(x)) ? string(numerator(x)) :
        string(numerator(x), "//", denominator(x))
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function _print_aligned_table(
        io::IO, headers::Vector{String},
        rows::Vector{Vector{String}}
    )
    ncol = length(headers)
    widths = [length(h) for h in headers]
    for r in rows, j in 1:ncol
        widths[j] = max(widths[j], length(r[j]))
    end
    print(io, "  ", rpad(headers[1], widths[1]))
    for j in 2:ncol
        print(io, "  ", lpad(headers[j], widths[j]))
    end
    println(io)
    print(io, "  ", repeat("-", widths[1]))
    for j in 2:ncol
        print(io, "  ", repeat("-", widths[j]))
    end
    for r in rows
        println(io)
        print(io, "  ", rpad(r[1], widths[1]))
        for j in 2:ncol
            print(io, "  ", lpad(r[j], widths[j]))
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ma::MArray)
    K = ma.n_occasions - 1
    println(
        io, "MArray: ", ma.n_occasions, " occasions (", sum(ma.released),
        " total releases)"
    )
    headers = vcat("rel", "R", [string("t", j + 1) for j in 1:K], "never")
    rows = Vector{Vector{String}}()
    for i in 1:K
        r = String[string("t", i), string(ma.released[i])]
        for j in 1:K
            push!(r, j < i ? "." : string(ma.recaptures[i, j]))
        end
        push!(r, string(ma.never_recaptured[i]))
        push!(rows, r)
    end
    _print_aligned_table(io, headers, rows)
    return nothing
end

function Base.show(io::IO, d::OptimalEDNADesign)
    return print(
        io, "OptimalEDNADesign(S=", d.S, ", J=", d.J, ", K=", d.K,
        ", expected_se=", _fmt_num(d.expected_se),
        ", total_cost=", _fmt_num(d.total_cost), ")"
    )
end

function Base.show(io::IO, ::MIME"text/plain", d::OptimalEDNADesign)
    println(
        io, "OptimalEDNADesign (S=", d.S, " sites x J=", d.J,
        " samples x K=", d.K, " PCRs; ", length(d.candidates), " candidates)"
    )
    print(
        io, "  expected_se = ", _fmt_num(d.expected_se),
        ", asymptotic_var = ", _fmt_num(d.asymptotic_var),
        ", p_sample = ", _fmt_num(d.p_sample),
        ", p_site = ", _fmt_num(d.p_site),
        ", total_cost = ", _fmt_num(d.total_cost)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ch::ObservationChannel{T}) where {T}
    println(
        io, "ObservationChannel{", T, "}: ", ch.state_name, " (", length(ch.states),
        ") -> ", ch.obs_name, " (", length(ch.observations), ")"
    )
    headers = vcat(String(ch.obs_name), String.(ch.states))
    rows = [
        vcat(
            String(ch.observations[i]),
            [_fmt_num(ch.likelihood[i, j]) for j in axes(ch.likelihood, 2)]
        )
            for i in axes(ch.likelihood, 1)
    ]
    _print_aligned_table(io, headers, rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", tbl::ModelComparisonTable)
    println(io, "ModelComparisonTable (ranked by ", tbl.criterion, "):")
    headers = ["model", "k", "logLik", "AIC", "AICc", "delta", "weight"]
    rows = [
        String[
            String(tbl.names[i]), string(tbl.k[i]),
            _fmt_num(tbl.loglik[i]; digits = 2), _fmt_num(tbl.aic[i]; digits = 2),
            _fmt_num(tbl.aicc[i]; digits = 2), _fmt_num(tbl.delta[i]; digits = 2),
            _fmt_num(tbl.weight[i]; digits = 3),
        ] for i in eachindex(tbl.names)
    ]
    _print_aligned_table(io, headers, rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::OccupancyModel)
    S, K = size(fit.data.detections)
    println(
        io, "OccupancyModel (", S, " sites x ", K, " visits; converged=",
        fit.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", k = ", fit.n_params,
        ", AIC = ", _fmt_num(fit.aic; digits = 2), ", AICc = ",
        _fmt_num(fit.aicc; digits = 2)
    )
    println(
        io, "  naive occupancy = ", _fmt_num(fit.naive_occupancy; digits = 4),
        ", mean psi = ", _fmt_num(fit.mean_psi; digits = 4), " (SE ",
        _fmt_num(fit.mean_psi_se; digits = 4), "), mean p = ",
        _fmt_num(fit.mean_p; digits = 4), " (SE ", _fmt_num(fit.mean_p_se; digits = 4), ")"
    )
    rows = [
        [String(fit.param_names[i]), _fmt_num(fit.coef[i]), _fmt_num(fit.se[i])]
            for i in eachindex(fit.coef)
    ]
    _print_aligned_table(io, ["parameter (logit)", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::CJSModel)
    println(
        io, "CJSModel (", fit.data.n_occasions, " occasions, ", fit.n_obs,
        " releases; converged=", fit.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", k = ", fit.n_params,
        ", AIC = ", _fmt_num(fit.aic; digits = 2), ", AICc = ",
        _fmt_num(fit.aicc; digits = 2), ", c-hat = ",
        _fmt_num(fit.gof.c_hat; digits = 3)
    )
    rows = [
        [String(fit.param_names[i]), _fmt_num(fit.coef[i]), _fmt_num(fit.se[i])]
            for i in eachindex(fit.coef)
    ]
    _print_aligned_table(io, ["parameter (logit)", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::IntegratedPopulationModel)
    println(
        io, "IntegratedPopulationModel (", fit.data.n_years, " years, count_model=:",
        fit.data.count_model, "; converged=", fit.converged, ")"
    )
    println(
        io, "  joint logLik = ", _fmt_num(fit.loglik; digits = 2), " (counts=",
        _fmt_num(fit.loglik_counts; digits = 2), ", cmr=",
        _fmt_num(fit.loglik_cmr; digits = 2), ", prod=",
        _fmt_num(fit.loglik_productivity; digits = 2), "), AICc = ",
        _fmt_num(fit.aicc; digits = 2)
    )
    rows = [
        ["phi_j", _fmt_num(fit.phi_j), _fmt_num(fit.phi_j_se)],
        ["phi_a", _fmt_num(fit.phi_a), _fmt_num(fit.phi_a_se)],
        ["f", _fmt_num(fit.f), _fmt_num(fit.f_se)],
        ["lambda", _fmt_num(fit.lambda), _fmt_num(fit.lambda_se)],
        ["N_init", _fmt_num(fit.N_init; digits = 2), _fmt_num(fit.N_init_se; digits = 2)],
    ]
    p_cmr = fit.p_cmr
    if p_cmr !== nothing
        p_cmr_se = fit.p_cmr_se
        push!(
            rows,
            ["p_cmr", _fmt_num(p_cmr), p_cmr_se === nothing ? "NA" : _fmt_num(p_cmr_se)]
        )
    end
    sigma_obs = fit.sigma_obs
    if sigma_obs !== nothing
        sigma_obs_se = fit.sigma_obs_se
        push!(
            rows,
            [
                "sigma_obs", _fmt_num(sigma_obs),
                sigma_obs_se === nothing ? "NA" : _fmt_num(sigma_obs_se),
            ]
        )
    end
    _print_aligned_table(io, ["vital rate", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::DistanceModel)
    println(
        io, "DistanceModel (:", fit.data.survey_type, ", key=:", fit.key, ", n=",
        fit.n_obs, "; converged=", fit.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", k = ", fit.n_params,
        ", AIC = ", _fmt_num(fit.aic; digits = 2), ", AICc = ",
        _fmt_num(fit.aicc; digits = 2)
    )
    eff_label = fit.data.survey_type === :line ? "ESW" : "EDR"
    eff_val = fit.data.survey_type === :line ? fit.esw : fit.edr
    eff_se = fit.data.survey_type === :line ? fit.esw_se : fit.edr_se
    rows = [
        ["density", _fmt_num(fit.density), _fmt_num(fit.density_se)],
        [
            "abundance", _fmt_num(fit.abundance; digits = 2),
            _fmt_num(fit.abundance_se; digits = 2),
        ],
        ["P_a", _fmt_num(fit.p_a), _fmt_num(fit.p_a_se)],
        [
            eff_label, eff_val === nothing ? "NA" : _fmt_num(eff_val),
            eff_se === nothing ? "NA" : _fmt_num(eff_se),
        ],
    ]
    _print_aligned_table(io, ["quantity", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::NMixtureModel)
    S, J = size(fit.data.counts)
    println(
        io, "NMixtureModel (:", fit.mixture, ", ", S, " sites x ", J, " visits, K=",
        fit.K, ", tail_mass=", _fmt_num(fit.tail_mass; digits = 6), "; converged=",
        fit.converged, ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", k = ", fit.n_params,
        ", AICc = ", _fmt_num(fit.aicc; digits = 2), ", total EB N = ",
        _fmt_num(fit.total_abundance; digits = 2)
    )
    rows = [
        ["mean_lambda", _fmt_num(fit.mean_lambda), _fmt_num(fit.mean_lambda_se)],
        ["mean_p", _fmt_num(fit.mean_p), _fmt_num(fit.mean_p_se)],
    ]
    disp = fit.dispersion
    if disp !== nothing
        disp_se = fit.dispersion_se
        push!(
            rows,
            [
                "dispersion", _fmt_num(disp),
                disp_se === nothing ? "NA" : _fmt_num(disp_se),
            ]
        )
    end
    zip_w = fit.zero_inflation
    if zip_w !== nothing
        zip_se = fit.zero_inflation_se
        push!(
            rows,
            [
                "zero_inflation", _fmt_num(zip_w),
                zip_se === nothing ? "NA" : _fmt_num(zip_se),
            ]
        )
    end
    _print_aligned_table(io, ["quantity", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::SCRModel)
    println(
        io, "SCRModel (n=", fit.n_detected, " detected, ", size(fit.data.traps, 1),
        " traps, ", size(fit.data.mask, 1), " mask pixels; converged=", fit.converged,
        ")"
    )
    println(
        io, "  logLik = ", _fmt_num(fit.loglik; digits = 3), ", AICc = ",
        _fmt_num(fit.aicc; digits = 2), ", N_mask = ", _fmt_num(fit.N_mask; digits = 2)
    )
    rows = [
        ["density", _fmt_num(fit.density), _fmt_num(fit.density_se)],
        ["g0", _fmt_num(fit.g0), _fmt_num(fit.g0_se)],
        ["sigma", _fmt_num(fit.sigma), _fmt_num(fit.sigma_se)],
        ["ESA", _fmt_num(fit.esa; digits = 2), _fmt_num(fit.esa_se; digits = 2)],
    ]
    _print_aligned_table(io, ["quantity", "estimate", "SE"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", fit::AbstractMonitoringFit)
    println(
        io, nameof(typeof(fit)), " (logLik = ", _fmt_num(fit.loglik; digits = 3),
        ", k = ", fit.n_params, ", AICc = ", _fmt_num(fit.aicc; digits = 2),
        ", converged=", fit.converged, ")"
    )
    rows = [
        [String(fit.param_names[i]), _fmt_num(fit.coef[i]), _fmt_num(fit.se[i])]
            for i in eachindex(fit.coef)
    ]
    _print_aligned_table(io, ["parameter", "estimate", "SE"], rows)
    return nothing
end
