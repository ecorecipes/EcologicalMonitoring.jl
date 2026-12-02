"""
    EcologicalMonitoringDecisionAnalysisExt

Bridge from `EcologicalMonitoring` to `DecisionAnalysis`:
- `to_experiment(ch::ObservationChannel; cost=0)` and
  `DecisionAnalysis.Experiment(ch::ObservationChannel; cost=0)` preserving exact `Rational`
  likelihoods;
- `MonitoringStudyDesign <: DecisionAnalysis.AbstractStudyDesign` constructed via
  `monitoring_study_design(kind; kwargs...)` for `:occupancy`, `:multiscale_edna`,
  `:nmixture`, and `:distance` protocols, implementing `simulate_study` and
  `study_loglikelihood` so `DecisionAnalysis.evsi`, `enbs_curve`, `optimal_sample_size`,
  and `survey_or_act` work seamlessly.
"""
module EcologicalMonitoringDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AbstractStudyDesign, DecisionProblem, Experiment,
    FiniteBelief, PointBelief, evpi, evsi, probabilities,
    simulate_study, study_loglikelihood
using Distributions: Binomial, Poisson
using EcologicalMonitoring: EcologicalMonitoring, MonitoringDomainError, ObservationChannel,
    _channel_default_atol, _xlogy, shannon_mutual_information
using Random: AbstractRNG
using SpecialFunctions: erf, loggamma

function DecisionAnalysis.Experiment(
        ch::ObservationChannel{T}; cost::Real = 0,
        atol::Real = _channel_default_atol(T)
    ) where {T <: Real}
    return Experiment(ch.likelihood; signals = ch.observations, states = ch.states, cost, atol)
end

function _to_experiment(
        ch::ObservationChannel{T}; cost::Real = 0,
        atol::Real = _channel_default_atol(T)
    ) where {T <: Real}
    return Experiment(ch; cost, atol)
end

function _normalize_channels(channels)
    if channels isa NamedTuple
        names = Symbol[Symbol(k) for k in keys(channels)]
        chs = ObservationChannel[
            v isa ObservationChannel ? v :
                throw(ArgumentError("channel :$k must be an ObservationChannel, got $(typeof(v))"))
                for (k, v) in pairs(channels)
        ]
        return names, chs
    elseif channels isa AbstractDict
        ks = sort!(Symbol[Symbol(k) for k in keys(channels)])
        lookup = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(channels))
        chs = ObservationChannel[
            lookup[k] isa ObservationChannel ? lookup[k] :
                throw(ArgumentError("channel :$k must be an ObservationChannel, got $(typeof(lookup[k]))"))
                for k in ks
        ]
        return ks, chs
    elseif channels isa AbstractVector{<:Pair}
        names = Symbol[Symbol(first(p)) for p in channels]
        chs = ObservationChannel[
            last(p) isa ObservationChannel ? last(p) :
                throw(ArgumentError("channel :$(first(p)) must be an ObservationChannel, got $(typeof(last(p)))"))
                for p in channels
        ]
        return names, chs
    elseif channels isa AbstractVector{<:ObservationChannel}
        names = Symbol[Symbol(:channel_, i) for i in eachindex(channels)]
        chs = ObservationChannel[c for c in channels]
        return names, chs
    else
        throw(ArgumentError("channels must be a NamedTuple, AbstractDict, Vector{<:Pair}, or Vector{<:ObservationChannel}, got $(typeof(channels))"))
    end
end

function _resolve_channel_costs(names::Vector{Symbol}, costs)
    K = length(names)
    if costs === nothing
        return zeros(Float64, K)
    elseif costs isa AbstractVector{<:Real}
        length(costs) == K ||
            throw(ArgumentError("costs length ($(length(costs))) must match number of channels ($K)"))
        out = Vector{Float64}(undef, K)
        for i in 1:K
            v = Float64(costs[i])
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("costs[$i] must be finite and nonnegative, got $(costs[i])"))
            out[i] = v
        end
        return out
    elseif costs isa NamedTuple
        out = Vector{Float64}(undef, K)
        for (i, nm) in enumerate(names)
            hasproperty(costs, nm) ||
                throw(ArgumentError("costs NamedTuple is missing entry for channel :$nm"))
            v = Float64(getproperty(costs, nm))
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("costs.$nm must be finite and nonnegative, got $v"))
            out[i] = v
        end
        return out
    elseif costs isa AbstractDict
        lookup = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(costs))
        out = Vector{Float64}(undef, K)
        for (i, nm) in enumerate(names)
            haskey(lookup, nm) ||
                throw(ArgumentError("costs Dict is missing entry for channel :$nm"))
            v = Float64(lookup[nm])
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("costs[:$nm] must be finite and nonnegative, got $v"))
            out[i] = v
        end
        return out
    else
        throw(ArgumentError("costs must be nothing, a numeric vector, NamedTuple, or Dict, got $(typeof(costs))"))
    end
end

function _desc_competition_ranks(vals::Vector{Float64}; tol::Float64 = 1.0e-12)
    n = length(vals)
    ranks = Vector{Int}(undef, n)
    for i in 1:n
        vi = vals[i]
        r = 1
        for j in 1:n
            if vals[j] > vi + tol
                r += 1
            end
        end
        ranks[i] = r
    end
    return ranks
end

function _compare_channels_mi_evsi(
        problem::DecisionProblem, channels;
        costs = nothing, base::Real = 2.0
    )
    names, chs = _normalize_channels(channels)
    isempty(names) && throw(ArgumentError("channels must be non-empty"))
    allunique(names) || throw(ArgumentError("channel names must be distinct, got $names"))
    cost_vec = _resolve_channel_costs(names, costs)

    evpi_val = Float64(evpi(problem))
    prob_states = problem.payoff.states
    prior = if problem.belief isa FiniteBelief
        probabilities(problem.belief)
    elseif problem.belief isa PointBelief
        Float64[s === problem.belief.state ? 1.0 : 0.0 for s in prob_states]
    else
        Float64.(probabilities(problem.belief))
    end

    K = length(names)
    mis = Vector{Float64}(undef, K)
    evsis = Vector{Float64}(undef, K)
    enbss = Vector{Float64}(undef, K)
    evpi_fracs = Vector{Float64}(undef, K)

    for i in 1:K
        ch = chs[i]
        exp_i = _to_experiment(ch; cost = cost_vec[i])
        evsi_i = Float64(evsi(problem, exp_i))
        mi_i = shannon_mutual_information(prior, ch; base)
        evsis[i] = evsi_i
        mis[i] = mi_i
        enbss[i] = evsi_i - cost_vec[i]
        evpi_fracs[i] = evpi_val > 0.0 ? evsi_i / evpi_val : 0.0
    end

    mi_ranks = _desc_competition_ranks(mis)
    evsi_ranks = _desc_competition_ranks(evsis)

    rows = NamedTuple[
        (;
            channel = names[i], mi = mis[i], evsi = evsis[i], cost = cost_vec[i],
            enbs = enbss[i], evpi_fraction = evpi_fracs[i], mi_rank = mi_ranks[i],
            evsi_rank = evsi_ranks[i],
            rank_reversal = (mi_ranks[i] != evsi_ranks[i]),
        ) for i in 1:K
    ]
    sort!(rows; by = r -> (-r.enbs, -r.evsi))
    return rows
end

"""
    MonitoringStudyDesign <: DecisionAnalysis.AbstractStudyDesign

Study-design adapter wrapping ecological monitoring protocols (`:occupancy`,
`:multiscale_edna`, `:nmixture`, `:distance`) for sample-based value of information in
`DecisionAnalysis.jl` (`SummaryStatistics`, `ImportanceSampling`, `evsi`, `enbs_curve`,
`optimal_sample_size`). Construct via [`monitoring_study_design`](@ref).
"""
struct MonitoringStudyDesign <: AbstractStudyDesign
    kind::Symbol
    params::NamedTuple
    settings::NamedTuple
end

function _monitoring_study_design(kind::Symbol; kwargs...)
    kw = NamedTuple(kwargs)
    if kind === :occupancy
        sites = Int(get(kw, :sites, 20))
        visits = Int(get(kw, :visits, 3))
        (sites >= 1 && visits >= 1) ||
            throw(
            MonitoringDomainError(
                :sites, (sites, visits),
                "sites and visits must be >= 1"
            )
        )
        occ = Symbol(get(kw, :occupancy, :psi))
        det = Symbol(get(kw, :detection, :p))
        return MonitoringStudyDesign(
            :occupancy, (; occupancy = occ, detection = det),
            (; sites, visits)
        )
    elseif kind === :multiscale_edna
        sites = Int(get(kw, :sites, 20))
        samples = Int(get(kw, :samples, 3))
        pcrs = Int(get(kw, :pcrs, 3))
        (sites >= 1 && samples >= 1 && pcrs >= 1) ||
            throw(
            MonitoringDomainError(
                :sites, (sites, samples, pcrs),
                "sites, samples, and pcrs must be >= 1"
            )
        )
        occ = Symbol(get(kw, :occupancy, :psi))
        avail = Symbol(get(kw, :availability, :theta))
        det = Symbol(get(kw, :detection, :p))
        return MonitoringStudyDesign(
            :multiscale_edna,
            (; occupancy = occ, availability = avail, detection = det),
            (; sites, samples, pcrs)
        )
    elseif kind === :nmixture
        sites = Int(get(kw, :sites, 20))
        visits = Int(get(kw, :visits, 3))
        (sites >= 1 && visits >= 1) ||
            throw(
            MonitoringDomainError(
                :sites, (sites, visits),
                "sites and visits must be >= 1"
            )
        )
        ab = Symbol(get(kw, :abundance, :lambda))
        det = Symbol(get(kw, :detection, :p))
        return MonitoringStudyDesign(
            :nmixture, (; abundance = ab, detection = det),
            (; sites, visits)
        )
    elseif kind === :distance
        effort = Float64(get(kw, :effort, 10.0))
        truncation = Float64(get(kw, :truncation, 20.0))
        survey_type = Symbol(get(kw, :survey_type, :line))
        (effort > 0 && truncation > 0) ||
            throw(
            MonitoringDomainError(
                :effort, (effort, truncation),
                "effort and truncation must be positive"
            )
        )
        survey_type in (:line, :point) ||
            throw(ArgumentError("survey_type must be :line or :point"))
        dens = Symbol(get(kw, :density, :density))
        sig = get(kw, :sigma, :sigma)
        sig_val = sig isa Real ? Float64(sig) : Symbol(sig)
        return MonitoringStudyDesign(
            :distance, (; density = dens, sigma = sig_val),
            (; effort, truncation, survey_type)
        )
    else
        throw(
            ArgumentError(
                "unsupported monitoring study kind :$kind; " *
                    "expected :occupancy, :multiscale_edna, :nmixture, or :distance"
            )
        )
    end
end

function DecisionAnalysis._study_parameters(d::MonitoringStudyDesign)
    if d.kind === :occupancy
        return Symbol[d.params.occupancy, d.params.detection]
    elseif d.kind === :multiscale_edna
        return Symbol[d.params.occupancy, d.params.availability, d.params.detection]
    elseif d.kind === :nmixture
        return Symbol[d.params.abundance, d.params.detection]
    else # :distance
        return d.params.sigma isa Symbol ?
            Symbol[d.params.density, d.params.sigma] :
            Symbol[d.params.density]
    end
end

function _draw_prob(θ, name::Symbol)
    v = Float64(getproperty(θ, name))
    return clamp(v, 0.0, 1.0)
end

function _draw_pos(θ, name::Symbol)
    return max(Float64(getproperty(θ, name)), 1.0e-12)
end

function DecisionAnalysis.simulate_study(rng::AbstractRNG, d::MonitoringStudyDesign, θ)
    if d.kind === :occupancy
        S = d.settings.sites
        K = d.settings.visits
        ψ = _draw_prob(θ, d.params.occupancy)
        p = _draw_prob(θ, d.params.detection)
        s_det = 0
        d_tot = 0
        for _ in 1:S
            if rand(rng) < ψ
                k = rand(rng, Binomial(K, p))
                if k > 0
                    s_det += 1
                    d_tot += k
                end
            end
        end
        return (; sites_detected = s_det, total_detections = d_tot)
    elseif d.kind === :multiscale_edna
        S = d.settings.sites
        J = d.settings.samples
        K = d.settings.pcrs
        ψ = _draw_prob(θ, d.params.occupancy)
        θa = _draw_prob(θ, d.params.availability)
        p = _draw_prob(θ, d.params.detection)
        s_det = 0
        pos_samples = 0
        pos_pcrs = 0
        for _ in 1:S
            if rand(rng) < ψ
                site_a = 0
                site_b = 0
                for _ in 1:J
                    if rand(rng) < θa
                        r = rand(rng, Binomial(K, p))
                        if r > 0
                            site_a += 1
                            site_b += r
                        end
                    end
                end
                if site_a > 0
                    s_det += 1
                    pos_samples += site_a
                    pos_pcrs += site_b
                end
            end
        end
        return (;
            sites_detected = s_det, positive_samples = pos_samples,
            positive_pcrs = pos_pcrs,
        )
    elseif d.kind === :nmixture
        S = d.settings.sites
        J = d.settings.visits
        λ = _draw_pos(θ, d.params.abundance)
        p = _draw_prob(θ, d.params.detection)
        s_det = 0
        total_c = 0
        for _ in 1:S
            Ni = rand(rng, Poisson(λ))
            site_sum = 0
            if Ni > 0
                for _ in 1:J
                    site_sum += rand(rng, Binomial(Ni, p))
                end
            end
            site_sum > 0 && (s_det += 1)
            total_c += site_sum
        end
        return (; sites_detected = s_det, total_count = total_c)
    else # :distance (half-normal exact rejection sampling)
        L = d.settings.effort
        w = d.settings.truncation
        st = d.settings.survey_type
        D = _draw_pos(θ, d.params.density)
        σ = d.params.sigma isa Symbol ? _draw_pos(θ, d.params.sigma) : d.params.sigma
        cov_area = st === :line ? (2.0 * w * L) : (L * pi * w * w)
        N_cov = rand(rng, Poisson(D * cov_area))
        n_det = 0
        s2 = 0.0
        inv2s2 = 1.0 / (2.0 * σ * σ)
        for _ in 1:N_cov
            x = st === :line ? w * rand(rng) : w * sqrt(rand(rng))
            if rand(rng) < exp(-x * x * inv2s2)
                n_det += 1
                s2 += x * x
            end
        end
        return (; n_detected = n_det, sum_dist_sq = s2)
    end
end

function DecisionAnalysis.study_loglikelihood(d::MonitoringStudyDesign, data, θ)
    if d.kind === :occupancy
        S = d.settings.sites
        K = d.settings.visits
        ψ = _draw_prob(θ, d.params.occupancy)
        p = _draw_prob(θ, d.params.detection)
        s1 = Int(data.sites_detected)
        dt = Int(data.total_detections)
        s0 = S - s1
        p0 = (1.0 - ψ) + ψ * (1.0 - p)^K
        return _xlogy(s0, p0) + _xlogy(s1, ψ) + _xlogy(dt, p) +
            _xlogy(K * s1 - dt, 1.0 - p)
    elseif d.kind === :multiscale_edna
        S = d.settings.sites
        J = d.settings.samples
        K = d.settings.pcrs
        ψ = _draw_prob(θ, d.params.occupancy)
        θa = _draw_prob(θ, d.params.availability)
        p = _draw_prob(θ, d.params.detection)
        s1 = Int(data.sites_detected)
        a_tot = Int(data.positive_samples)
        b_tot = Int(data.positive_pcrs)
        s0 = S - s1
        q0 = (1.0 - θa) + θa * (1.0 - p)^K
        p_site0 = (1.0 - ψ) + ψ * q0^J
        return _xlogy(s0, p_site0) + _xlogy(s1, ψ) + _xlogy(J * s1 - a_tot, q0) +
            _xlogy(a_tot, θa) + _xlogy(b_tot, p) + _xlogy(K * a_tot - b_tot, 1.0 - p)
    elseif d.kind === :nmixture
        S = d.settings.sites
        J = d.settings.visits
        λ = _draw_pos(θ, d.params.abundance)
        p = _draw_prob(θ, d.params.detection)
        s1 = Int(data.sites_detected)
        tc = Int(data.total_count)
        if J == 1
            # Exact Poisson(S λ p) sufficient statistic for single-visit thinned counts
            μ = S * λ * p
            return _xlogy(tc, μ) - μ
        end
        # Exact site-detection binomial likelihood + compound-Poisson total count likelihood
        p_star = -expm1(J * log1p(-p))
        p_nz = -expm1(-λ * p_star)
        ll_s = _xlogy(s1, p_nz) + _xlogy(S - s1, 1.0 - p_nz)
        # Conditional on s1 == 0, total_count must be 0
        if s1 == 0
            return tc == 0 ? ll_s : -Inf
        end
        # Normal / Gamma approximation to conditional sum of s1 positive compound-Poisson sites
        μ_pos = (J * λ * p) / max(p_nz, 1.0e-15)
        # Var(Y_i) = λ J p (1 + (J - 1) p); E[Y_i^2 | Y_i > 0] = (Var(Y_i) + (J λ p)^2) / p_nz
        var_uncond = λ * J * p * (1.0 + (J - 1) * p)
        e2_pos = (var_uncond + (J * λ * p)^2) / max(p_nz, 1.0e-15)
        var_pos = max(e2_pos - μ_pos^2, 1.0e-6)
        μ_tot = s1 * μ_pos
        v_tot = s1 * var_pos
        return ll_s - 0.5 * log(v_tot) - 0.5 * (tc - μ_tot)^2 / v_tot
    else # :distance (exact half-normal sufficient-statistic log-likelihood!)
        L = d.settings.effort
        w = d.settings.truncation
        st = d.settings.survey_type
        D = _draw_pos(θ, d.params.density)
        σ = d.params.sigma isa Symbol ? _draw_pos(θ, d.params.sigma) : d.params.sigma
        n = Int(data.n_detected)
        s2 = Float64(data.sum_dist_sq)
        if st === :line
            esw = σ * sqrt(pi / 2.0) * erf(w / (σ * sqrt(2.0)))
            Λ = 2.0 * L * D * esw
            return _xlogy(n, 2.0 * L * D) - Λ - s2 / (2.0 * σ * σ)
        else
            nu = 2.0 * pi * σ * σ * (-expm1(-(w * w) / (2.0 * σ * σ)))
            Λ = L * D * nu
            return _xlogy(n, L * D) - Λ - s2 / (2.0 * σ * σ)
        end
    end
end

end # module EcologicalMonitoringDecisionAnalysisExt
