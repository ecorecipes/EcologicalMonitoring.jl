# Occupancy models

Single-season site occupancy (MacKenzie et al. 2002), false-positive occupancy with
optional confirmed detections (Royle & Link 2006; Miller et al. 2011), dynamic
multi-season occupancy via scaled HMM forward recursion (MacKenzie et al. 2003), and
multiscale 3-level eDNA occupancy (Nichols et al. 2008; Dorazio & Erickson 2018).

```@docs
OccupancyData
OccupancyModel
occupancy_loglikelihood
fit_occupancy
conditional_occupancy
simulate_occupancy
FalsePositiveOccupancyData
FalsePositiveOccupancyModel
fit_false_positive_occupancy
simulate_false_positive_occupancy
DynamicOccupancyData
DynamicOccupancyModel
fit_dynamic_occupancy
simulate_dynamic_occupancy
MultiscaleOccupancyData
MultiscaleOccupancyModel
fit_multiscale_occupancy
simulate_multiscale_occupancy
```
