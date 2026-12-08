# Ecosystem interfaces and exceptions

Base fitted-model abstraction, AICc model comparison, `EcologicalInterfaces` simulation
adapter, weak-dependency extension hooks (`FiniteKernels`, `DecisionAnalysis`,
`ResilienceCore`), and the typed exception hierarchy.

```@docs
EcologicalMonitoring
AbstractMonitoringFit
ModelComparisonTable
compare_models
MonitoringDesignProblem
expected_outcome
to_finite_kernel
from_finite_kernel
to_experiment
monitoring_study_design
compare_channels_mi_evsi
EcologicalMonitoringError
MonitoringDomainError
ConvergenceError
DesignError
MissingMonitoringExtensionError
```
