"""
    EcologicalMonitoringFiniteKernelsExt

Bidirectional exact-preserving bridge between `EcologicalMonitoring.ObservationChannel` and
`FiniteKernels.FiniteKernel`. Loaded automatically when both `EcologicalMonitoring` and
`FiniteKernels` are loaded.
"""
module EcologicalMonitoringFiniteKernelsExt

using EcologicalMonitoring: EcologicalMonitoring, ObservationChannel,
                            _channel_default_atol
using FiniteKernels: FiniteKernels, FiniteAxis, FiniteKernel, FiniteSpace, axis_names,
                     factors, joint_states, kernel_matrix

function _space_labels(X::FiniteSpace)
    ndims(X) == 1 && return copy(only(factors(X)).labels)
    labels = Symbol[Symbol(join(s, "_")) for s in joint_states(X)]
    allunique(labels) && return labels
    return Symbol[Symbol(join(s, "|")) for s in joint_states(X)]
end

function FiniteKernels.FiniteKernel(ch::ObservationChannel{T};
                                    atol::Real=_channel_default_atol(T)) where {T<:Real}
    dom = FiniteSpace(FiniteAxis(ch.state_name, ch.states))
    codom = FiniteSpace(FiniteAxis(ch.obs_name, ch.observations))
    return FiniteKernel(dom, codom, ch.likelihood; atol)
end

function _to_finite_kernel(ch::ObservationChannel{T};
                           atol::Real=_channel_default_atol(T)) where {T<:Real}
    return FiniteKernel(ch; atol)
end

function _from_finite_kernel(k::FiniteKernel{T};
                             atol::Real=_channel_default_atol(T)) where {T<:Real}
    (ndims(k.dom) >= 1 && ndims(k.codom) >= 1) ||
        throw(ArgumentError("from_finite_kernel requires non-empty domain and codomain"))
    states = _space_labels(k.dom)
    obs = _space_labels(k.codom)
    sname = ndims(k.dom) == 1 ? only(axis_names(k.dom)) :
            Symbol(join(axis_names(k.dom), "_"))
    oname = ndims(k.codom) == 1 ? only(axis_names(k.codom)) :
            Symbol(join(axis_names(k.codom), "_"))
    return ObservationChannel{T}(states, obs, kernel_matrix(k); state_name=sname,
                                 obs_name=oname, atol)
end

function EcologicalMonitoring.ObservationChannel(k::FiniteKernel; kwargs...)
    return _from_finite_kernel(k; kwargs...)
end

end # module EcologicalMonitoringFiniteKernelsExt
