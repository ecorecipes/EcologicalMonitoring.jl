"""
    EcologicalMonitoringResilienceCoreExt

Compositional provenance (`derivation_events`, `derivation_ledger`) and truncation /
observation-alphabet coarsening fidelity bounds (`CoarseningBound`, `coarsening_bound`)
bridging `EcologicalMonitoring` to `ResilienceCore`.
"""
module EcologicalMonitoringResilienceCoreExt

using EcologicalMonitoring: AbstractMonitoringFit, IntegratedPopulationModel,
                            MonitoringDomainError, NMixtureModel, ObservationChannel
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      coarsening_bound, derivation_events, derivation_ledger

function ResilienceCore.derivation_events(fit::IntegratedPopulationModel;
                                          model_name::Symbol=:ipm)
    evs = DerivationEvent[]
    push!(evs,
          DerivationEvent(:parameterize, :ipm_counts;
                          inputs=Symbol[:counts],
                          witness=Dict{Symbol,Any}(:count_model => fit.data.count_model,
                                                   :n_years => fit.data.n_years,
                                                   :loglik_counts => fit.loglik_counts),
                          verification=:checked_runtime,
                          note="IPM count observation stream (count_model=:$(fit.data.count_model))"))
    if fit.data.adult_cmr !== nothing || fit.data.juvenile_cmr !== nothing
        cmr_inputs = Symbol[]
        fit.data.adult_cmr !== nothing && push!(cmr_inputs, :adult_cmr)
        fit.data.juvenile_cmr !== nothing && push!(cmr_inputs, :juvenile_cmr)
        push!(evs,
              DerivationEvent(:parameterize, :ipm_cmr;
                              inputs=cmr_inputs,
                              witness=Dict{Symbol,Any}(:loglik_cmr => fit.loglik_cmr),
                              verification=:checked_runtime,
                              note="IPM capture-recapture m-array likelihood stream"))
    end
    if fit.data.broods !== nothing
        push!(evs,
              DerivationEvent(:parameterize, :ipm_productivity;
                              inputs=Symbol[:broods, :offspring],
                              witness=Dict{Symbol,Any}(:loglik_productivity =>
                                                           fit.loglik_productivity),
                              verification=:checked_runtime,
                              note="IPM brood-productivity Poisson likelihood stream"))
    end
    stream_targets = Symbol[e.target for e in evs]
    push!(evs,
          DerivationEvent(:compose, model_name;
                          inputs=stream_targets,
                          witness=Dict{Symbol,Any}(:phi_j => fit.phi_j,
                                                   :phi_a => fit.phi_a,
                                                   :f => fit.f,
                                                   :lambda => fit.lambda,
                                                   :loglik => fit.loglik,
                                                   :aicc => fit.aicc,
                                                   :converged => fit.converged),
                          verification=fit.converged ? :checked_runtime : :unverified,
                          note="Joint IPM MLE fusing $(length(stream_targets)) ecological data streams"))
    return evs
end

function ResilienceCore.derivation_events(fit::NMixtureModel;
                                          model_name::Symbol=:nmixture)
    evs = DerivationEvent[DerivationEvent(:approximate, :nmixture_truncation;
                                          inputs=Symbol[:nmixture_exact],
                                          witness=Dict{Symbol,Any}(:K => fit.K,
                                                                   :mixture => fit.mixture,
                                                                   :tail_mass =>
                                                                       fit.tail_mass),
                                          verification=:checked_runtime,
                                          error_bound=fit.tail_mass,
                                          note="N-mixture finite summation truncation at K=$(fit.K) (tail_mass=$(fit.tail_mass))"),
                          DerivationEvent(:parameterize, model_name;
                                          inputs=Symbol[:nmixture_truncation],
                                          witness=Dict{Symbol,Any}(:mean_lambda =>
                                                                       fit.mean_lambda,
                                                                   :mean_p => fit.mean_p,
                                                                   :loglik => fit.loglik,
                                                                   :aicc => fit.aicc,
                                                                   :converged =>
                                                                       fit.converged),
                                          verification=fit.converged ? :checked_runtime :
                                                       :unverified,
                                          note="N-mixture MLE (mixture=:$(fit.mixture))")]
    return evs
end

function ResilienceCore.derivation_events(fit::AbstractMonitoringFit;
                                          model_name::Symbol=nameof(typeof(fit)))
    return DerivationEvent[DerivationEvent(:parameterize, model_name;
                                           inputs=Symbol[:monitoring_data],
                                           witness=Dict{Symbol,Any}(:n_params =>
                                                                        fit.n_params,
                                                                    :n_obs => fit.n_obs,
                                                                    :loglik => fit.loglik,
                                                                    :aicc => fit.aicc,
                                                                    :converged =>
                                                                        fit.converged),
                                           verification=fit.converged ? :checked_runtime :
                                                        :unverified,
                                           note="Maximum-likelihood monitoring fit $(nameof(typeof(fit)))")]
end

function ResilienceCore.derivation_ledger(fit::AbstractMonitoringFit;
                                          model_name::Symbol=nameof(typeof(fit)))
    evs = derivation_events(fit; model_name)
    meta = Dict{Symbol,Any}(:model_type => nameof(typeof(fit)),
                            :n_params => fit.n_params,
                            :n_obs => fit.n_obs,
                            :loglik => fit.loglik,
                            :aicc => fit.aicc,
                            :converged => fit.converged)
    return ModelLedger(model_name, evs, meta)
end

function ResilienceCore.coarsening_bound(fit::NMixtureModel;
                                         fine_model::Symbol=:nmixture_exact,
                                         coarse_model::Symbol=:nmixture_truncated,
                                         note::AbstractString="")
    msg = isempty(note) ?
          "N-mixture truncation at K=$(fit.K) (mixture=:$(fit.mixture)); " *
          "worst-case prior tail probability $(fit.tail_mass)" :
          String(note)
    witness = Dict{Symbol,Any}(:K => fit.K, :mixture => fit.mixture,
                               :tail_mass => fit.tail_mass,
                               :mean_lambda => fit.mean_lambda)
    return coarsening_bound(fine_model, coarse_model, fit.tail_mass;
                            metric=:tv, method=:truncation, witness, note=msg)
end

function ResilienceCore.coarsening_bound(fine::ObservationChannel,
                                         coarse::ObservationChannel;
                                         fine_model::Symbol=:fine_channel,
                                         coarse_model::Symbol=:coarse_channel,
                                         note::AbstractString="")
    fine.states == coarse.states ||
        throw(MonitoringDomainError(:states, (fine.states, coarse.states),
                                    "channels must share the same state alphabet"))
    fine.observations == coarse.observations ||
        throw(MonitoringDomainError(:observations, (fine.observations, coarse.observations),
                                    "channels must share the same observation alphabet"))
    # Worst-case total variation distance across states: max_θ 0.5 * ||L1[:, θ] - L2[:, θ]||_1
    max_tv = 0.0
    for j in axes(fine.likelihood, 2)
        l1 = 0.0
        for i in axes(fine.likelihood, 1)
            l1 += abs(Float64(fine.likelihood[i, j]) - Float64(coarse.likelihood[i, j]))
        end
        tv = 0.5 * l1
        tv > max_tv && (max_tv = tv)
    end
    msg = isempty(note) ?
          "worst-case total variation distance between observation channels ($(max_tv))" :
          String(note)
    witness = Dict{Symbol,Any}(:n_states => length(fine.states),
                               :n_observations => length(fine.observations),
                               :max_tv => max_tv)
    return coarsening_bound(fine_model, coarse_model, max_tv;
                            metric=:tv, method=:aggregation, witness, note=msg)
end

end # module EcologicalMonitoringResilienceCoreExt
