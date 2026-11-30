# Category-Theoretic Blueprint (`CategoricalEcologicalMonitoring.jl`)

Following `ecorecipes` Architecture Decision Record 0009 (ADR 0009),
`EcologicalMonitoring.jl` keeps its core strictly free of `Catlab`, `GATlab`, and `ACSets`,
and reserves all generic categorical names (`compose`, `otimes`, `id`, `mcopy`, `delete`,
`braid`, `dom`, `codom`). At the same time, its core data structures and algebraic
operations are designed so that a lightweight companion package
`CategoricalEcologicalMonitoring.jl` can lift them functorially without duplicating a
single numerical likelihood.

## 1. Observation protocols as morphisms in `MarkovCategories` / **FinStoch**

An ecological monitoring protocol with discrete state alphabet ``\Theta`` and observation
alphabet ``\mathcal{Y}`` is a column-stochastic matrix
``L[y, \theta] = P(Y = y \mid \Theta = \theta)``, represented here by
[`ObservationChannel`](@ref). In the symmetric monoidal Markov category **FinStoch**
(Fritz 2020; Cho & Jacobs 2019), implemented in `ecorecipes` by `FiniteKernels.jl` and
`MarkovCategories.jl`:

| `EcologicalMonitoring.jl` | `FiniteKernels.jl` | `MarkovCategories.jl` / **FinStoch** | ecological meaning |
|---|---|---|---|
| [`ObservationChannel`](@ref) | `FiniteKernel` via [`to_finite_kernel`](@ref) | morphism ``L : \Theta \to \mathcal{Y}`` | imperfect-detection survey protocol |
| [`identity_channel`](@ref) | `identity_kernel` | ``\mathrm{id}_\Theta`` | perfect census without error |
| [`compose_channels`](@ref)`(L_1, L_2)` | `compose_kernel` | ``L_1 \mathbin{;} L_2 = L_2 \circ L_1`` | multi-stage sensing or post-processing garbling |
| [`parallel_channels`](@ref)`(L_1, L_2)` | `tensor_kernel` | ``L_1 \otimes L_2`` | independent protocols on separate state factors |
| [`joint_observation_channel`](@ref)`(L_1, L_2)` | `copy_kernel ; tensor_kernel` | ``\Delta_\Theta \mathbin{;} (L_1 \otimes L_2)`` | multi-method survey (e.g. visual + eDNA) on one state |
| [`marginal_observations`](@ref)`(\pi, L)` | `apply(L, \pi)` | ``\pi \mathbin{;} L`` | predictive distribution over survey outcomes |
| [`posterior_belief`](@ref)`(\pi, L)` | `invert_kernel(\pi, L)` | Bayes dagger ``L^\dagger_\pi : \mathcal{Y} \to \Theta`` | exact Bayesian disintegration |

Because [`to_finite_kernel`](@ref) preserves exact `Rational` entries and column-major
joint-state ordering, the algebraic laws verified in `test/test_algebraic_laws.jl`
(associativity, unitality, monoidal interchange
``(f_1 \mathbin{;} g_1) \otimes (f_2 \mathbin{;} g_2) = (f_1 \otimes f_2) \mathbin{;} (g_1 \otimes g_2)``,
and exact Bayesian disintegration ``\sum_y P(y) P(\theta \mid y) = \pi(\theta)``) carry
verbatim into `ThMarkovCategory`.

### Blackwell order and decision value

In **FinStoch**, an observation channel ``L' : \Theta \to \mathcal{Z}`` is **Blackwell
dominated** by ``L : \Theta \to \mathcal{Y}`` (`L' ⪯ L`) whenever there exists a stochastic
garbling ``G : \mathcal{Y} \to \mathcal{Z}`` such that
`L' = compose_channels(L, G)`. By Blackwell's theorem:

1. **Information-theoretic monotonicity** (data-processing inequality):
   ``I(\Theta; G \circ L) \le I(\Theta; L)`` under [`shannon_mutual_information`](@ref) for
   every prior ``\pi``.
2. **Decision-theoretic monotonicity**:
   ``\mathrm{EVSI}(P, G \circ L) \le \mathrm{EVSI}(P, L)`` under
   `DecisionAnalysis.evsi(P, to_experiment(...))` for every finite decision problem ``P``.

In `CategoricalEcologicalMonitoring.jl`, [`ObservationChannel`](@ref) simply forwards
`to_finite_kernel` into `CategoricalDecisionAnalysis.jl` for exact Blackwell deficiency
certificates and Lean-checked garbling witnesses.

## 2. Integrated Population Models as undirected wiring diagrams / structured cospans

An Integrated Population Model ([`IntegratedPopulationData`](@ref), [`fit_ipm`](@ref))
combines three structurally distinct observational streams that share latent demographic
parameters:

```
         [counts]          [adult CMR]        [juvenile CMR]       [brood counts]
            |                  |                    |                     |
      (N_1, φ_j, φ_a, f)    (φ_a, p)          (φ_j, φ_a, p)              (f)
            \                  |                    |                     /
             +-----------------+--------------------+--------------------+
                               |
                      shared demographic junctions
                         (φ_j, φ_a, f, p, N_1)
```

Categorically, this fusion is an **undirected wiring diagram** (algebra over the operad of
cospans of finite sets, Spivak 2013 / Baez & Courser 2020):

- **Boxes** are individual statistical likelihood components
  ``\ell_m : \Theta_m \to \mathbb{R}`` (`counts`, `adult_cmr`, `juvenile_cmr`,
  `productivity`).
- **Ports and junctions** are finite sets of named demographic parameters
  ``P_m \hookrightarrow J`` specifying which vital rates each data stream informs.
- **Operadic composition (`oapply`)** pulls back each stream likelihood along its port
  inclusion ``\iota_m : P_m \hookrightarrow J`` and sums log-likelihoods over the shared
  parameter space:
  ```math
  \ell_{\mathrm{IPM}}(\theta)
  = \sum_{m} \ell_m(\iota_m^* \theta).
  ```
- **Additivity of Fisher information**: differentiating twice yields
  ``\mathcal{I}_{\mathrm{IPM}}(\theta) = \sum_m \iota_m^* \mathcal{I}_m(\theta) \succeq \iota_m^* \mathcal{I}_m(\theta)``
  in the Loewner order. Consequently:
  1. **Precision gain**: the asymptotic covariance ``\mathcal{I}_{\mathrm{IPM}}^{-1}`` is
     strictly smaller in the Loewner order than any single-stream covariance
     ([`compare_ipm_separate`](@ref)).
  2. **Identifiability of hidden vital rates**: even when no box observes ``\phi_j``
     directly (`juvenile_cmr = nothing`), the cospan colimit couples ``\phi_j`` through the
     population growth equation ``\lambda = \phi_a + r f \phi_j`` in the count stream once
     ``\phi_a`` and ``f`` are anchored by the CMR and productivity boxes.

`EcologicalMonitoringResilienceCoreExt` already emits one `ResilienceCore.DerivationEvent`
per stream box followed by a `:compose` fusion event in `derivation_ledger(ipm)`, providing
a direct provenance trace for `CategoricalEcologicalMonitoring.jl` to represent as a
`Catlab.Programs.RelationDiagrams.RelationDiagram` or structured cospan.

## 3. Hierarchical multiscale sensing as Kleisli composition and pullback stratification

### Multiscale eDNA as iterated Kleisli composition

A 3-level eDNA monitoring protocol ([`MultiscaleOccupancyData`](@ref),
[`multiscale_edna_channel`](@ref)) factors through three nested biological and laboratory
scales:

1. **Site occupancy**: ``Z \in \{\text{unoccupied}, \text{occupied}\}``
2. **Sample availability**: ``A \in \{0, \dots, J\}`` water samples containing target eDNA
   ([`edna_availability_channel`](@ref))
3. **qPCR detection**: ``S_+ \in \{0, \dots, J\}`` positive samples across ``K`` technical
   replicates ([`edna_pcr_channel`](@ref))

In the Kleisli category ``\mathbf{Kl}(\mathcal{D})`` of the finite distribution monad
``\mathcal{D}``, the composite site-level protocol is exact Kleisli composition
``L_{\mathrm{eDNA}} = L_{\mathrm{qPCR}} \circ_{\mathrm{Kl}} L_{\mathrm{avail}}``,
verified in exact rational arithmetic by
`multiscale_edna_channel(θ, p, J, K; fp_pcr) == compose_channels(edna_availability_channel(θ, J), edna_pcr_channel(p, J, K; fp_pcr))`.
Optimal budget allocation ([`optimal_edna_design`](@ref)) then chooses the fibre
dimensions ``(S, J, K)`` maximising Fisher information on the base parameter ``\psi``
subject to the affine cost functional ``S (c_0 + J (c_1 + K c_2)) \le B``.

### Pullback stratification and coarsening fidelity bounds

Multi-season dynamic occupancy ([`DynamicOccupancyData`](@ref)) and 2D Spatial
Capture–Recapture ([`SCRData`](@ref)) stratify local observation kernels across an indexing
base (sites ``\times`` seasons, or traps ``\times`` discrete habitat-mask pixels) via
pullback:

- In dynamic occupancy, a season-to-season Markov transition endokernel
  ``T : \{\text{unocc}, \text{occ}\} \to \{\text{unocc}, \text{occ}\}`` couples with
  within-season emission kernels ``E_t : \{\text{unocc}, \text{occ}\} \to \{0, 1\}^K`` as
  a state-space / hidden Markov morphism evaluated by the scaled forward recursion.
- In N-mixture abundance estimation ([`NMixtureModel`](@ref)), replacing the infinite
  latent count space ``\mathbb{N}`` with a finite truncation ``\{0, \dots, K\}`` is a
  controlled coarsening whose exact total-variation truncation defect is
  ``\max_i P(N_i > K \mid \hat{\theta})`` (`fit.tail_mass`). Via
  `EcologicalMonitoringResilienceCoreExt`, `ResilienceCore.coarsening_bound(fit)` packages
  this defect as a `ResilienceCore.CoarseningBound`, which composes via
  `ResilienceCore.compose_bounds` with downstream observation-channel coarsening bounds and
  feeds directly into `CategoricalDecisionAnalysis.jl` fidelity certificates.

## 4. Sketch of `CategoricalEcologicalMonitoring.jl`

A future Catlab-backed companion package only needs to depend on `EcologicalMonitoring`,
`MarkovCategories`, `Catlab`, and `ResilienceCore`:

```julia
# Sketch (lives in CategoricalEcologicalMonitoring.jl, not here):
# 1. Functorial lift of ObservationChannel to MarkovCategories / FinStoch:
#    as_markov_morphism(ch::ObservationChannel) = to_finite_kernel(ch)
# 2. Undirected wiring diagram representation of an IPM:
#    ipm_diagram(data::IntegratedPopulationData) -> RelationDiagram
#    oapply_ipm(diagram, stream_logliks) -> joint log-likelihood matching fit_ipm
# 3. Functorial pullback for multiscale eDNA & dynamic occupancy stratification.
```

Keeping all statistical likelihoods, exact AD Hessians, rational channel arithmetic, and
study-design simulators inside `EcologicalMonitoring.jl` ensures zero duplication and keeps
the core fast, light, and strictly ADR 0009 compliant.
