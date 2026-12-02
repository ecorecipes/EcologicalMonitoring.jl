using FiniteKernels: FiniteKernels, FiniteAxis, FiniteKernel, FiniteSpace, compose_kernel,
    invert_kernel, kernel_matrix, state, tensor_kernel
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, Experiment, FiniteBelief,
    PayoffTable, SampleBelief, SummaryStatistics, ImportanceSampling,
    enbs_curve, evsi, garble, optimal_sample_size, survey_or_act
using ResilienceCore: ResilienceCore, CoarseningBound, ModelLedger, coarsening_bound,
    derivation_events, derivation_ledger, total_error_bound

@testset "Algebraic laws and ecosystem extension bridges" begin
    @testset "Exact Rational ObservationChannel laws (associativity, identity, product)" begin
        # Exact rational channels (Catlab-free FinStoch core!)
        c1 = ObservationChannel(
            [:absent, :present], [:low, :med, :high],
            [4 // 5 1 // 10; 1 // 5 3 // 10; 0 // 1 3 // 5]
        )
        c2 = ObservationChannel(
            [:low, :med, :high], [:neg, :pos],
            [9 // 10 1 // 2 1 // 10; 1 // 10 1 // 2 9 // 10]
        )
        c3 = ObservationChannel(
            [:neg, :pos], [:no_action, :alert],
            [1 // 1 1 // 4; 0 // 1 3 // 4]
        )
        @test eltype(c1) == Rational{Int}

        # Associativity: (c1 ; c2) ; c3 === c1 ; (c2 ; c3) in exact rational arithmetic
        lhs = compose_channels(compose_channels(c1, c2), c3)
        rhs = compose_channels(c1, compose_channels(c2, c3))
        @test lhs == rhs
        @test compose_channels(c1, c2, c3) == lhs
        @test eltype(lhs) == Rational{Int}

        # Left and right identity laws
        id_x = identity_channel(c1.states; T = Rational{Int})
        id_y = identity_channel(c1.observations; T = Rational{Int})
        @test compose_channels(id_x, c1) == c1
        @test compose_channels(c1, id_y) == c1

        # Exact 3-level eDNA channel factorization: site -> availability -> qPCR
        edna_comp = compose_channels(
            edna_availability_channel(3 // 4, 2),
            edna_pcr_channel(2 // 3, 2, 3; fp_pcr = 1 // 20)
        )
        edna_dir = multiscale_edna_channel(3 // 4, 2 // 3, 2, 3; fp_pcr = 1 // 20)
        @test edna_comp == edna_dir
        @test eltype(edna_dir) == Rational{Int}

        # Monoidal parallel_channels associativity & interchange law:
        # (c1 ; c2) ⊗ (a ; b) == (c1 ⊗ a) ; (c2 ⊗ b)
        a = occupancy_channel(1 // 2, 1)
        b = ObservationChannel([:d0, :d1], [:clear, :flag], [1 // 1 1 // 3; 0 // 1 2 // 3])
        @test parallel_channels(compose_channels(c1, c2), compose_channels(a, b)) ==
            compose_channels(parallel_channels(c1, a), parallel_channels(c2, b))
        # Parallel associativity (matrices identical!)
        p_lhs = parallel_channels(parallel_channels(c1, a), c3)
        p_rhs = parallel_channels(c1, parallel_channels(a, c3))
        @test p_lhs.likelihood == p_rhs.likelihood
        # Symmetry up to state/observation permutation
        p_ab = parallel_channels(c1, a)
        p_ba = parallel_channels(a, c1)
        @test size(p_ab) == size(p_ba)
        @test sort(vec(p_ab.likelihood)) == sort(vec(p_ba.likelihood))

        # Copy-then-parallel joint multi-method channel (same state space)
        vis = occupancy_channel(1 // 2, 2; obs_name = :visual)
        edna = multiscale_edna_channel(3 // 4, 4 // 5, 2, 2; obs_name = :edna)
        both = joint_observation_channel(vis, edna)
        @test both.states == [:unoccupied, :occupied]
        @test size(both) == (length(vis.observations) * length(edna.observations), 2)
        @test eltype(both) == Rational{Int}

        # Domain channel constructors preserve Rational arithmetic
        nm_ch = nmixture_channel(1 // 2, 3; n_visits = 2)
        @test eltype(nm_ch) == Rational{Int}
        @test size(nm_ch) == (7, 4)
        cmr_ch = cmr_detection_channel([3 // 5, 3 // 5], [4 // 5, 4 // 5])
        @test eltype(cmr_ch) == Rational{Int}
        @test size(cmr_ch) == (3, 2)
        @test occursin("ObservationChannel", sprint(show, MIME"text/plain"(), vis))
        @test Tables.istable(typeof(vis))
    end

    @testset "Bayes disintegration identity & Blackwell garbling MI data-processing inequality" begin
        prior = [3 // 5, 2 // 5]
        ch = occupancy_channel(3 // 4, 3; fp_rate = 1 // 10)
        res = posterior_belief(prior, ch)
        @test eltype(res.evidence) == Rational{Int}
        @test res.evidence == marginal_observations(prior, ch)
        @test sum(res.evidence) == 1 // 1

        # Exact Bayes disintegration: Σ_y P(y) P(θ | y) == π(θ)
        reconstructed = sum(
            res.evidence[y] .* res.posteriors[y]
                for y in eachindex(res.evidence)
                if res.posteriors[y] !== nothing
        )
        @test reconstructed == prior
        # Joint recovery: P(θ | y) * P(y) == L[y, θ] * π(θ)
        for y in eachindex(res.evidence)
            res.posteriors[y] === nothing && continue
            @test res.posteriors[y] .* res.evidence[y] == vec(res.joint[y, :])
        end
        @test posterior_belief(prior, ch, :d2) == res.posteriors[3]

        # Blackwell garbling data-processing inequality: I(Θ; G ∘ L) <= I(Θ; L)
        G = ObservationChannel(
            ch.observations, [:none, :some],
            [
                1 // 1 1 // 4 0 // 1 0 // 1;
                0 // 1 3 // 4 1 // 1 1 // 1
            ]
        )
        garbled = compose_channels(ch, G)
        mi_fine = shannon_mutual_information(prior, ch)
        mi_coarse = shannon_mutual_information(prior, garbled)
        @test mi_fine >= mi_coarse - 1.0e-12
        @test mi_fine > mi_coarse # strict loss from non-sufficient garbling

        # Joint observation strictly improves MI over either single channel
        vis = occupancy_channel(1 // 2, 2)
        edna = multiscale_edna_channel(3 // 4, 4 // 5, 2, 2)
        both = joint_observation_channel(vis, edna)
        @test shannon_mutual_information(prior, both) >
            max(
            shannon_mutual_information(prior, vis),
            shannon_mutual_information(prior, edna)
        )
    end

    @testset "EcologicalMonitoringFiniteKernelsExt exact parity" begin
        ch1 = occupancy_channel(3 // 4, 2; fp_rate = 1 // 10)
        ch2 = ObservationChannel(
            ch1.observations, [:low, :high],
            [1 // 1 1 // 2 0 // 1; 0 // 1 1 // 2 1 // 1];
            state_name = :detections, obs_name = :alert
        )
        k1 = to_finite_kernel(ch1)
        k2 = FiniteKernel(ch2)
        @test k1 isa FiniteKernel{Rational{Int}}
        @test from_finite_kernel(k1) == ch1
        @test ObservationChannel(k2) == ch2

        # Sequential composition parity
        @test from_finite_kernel(compose_kernel(k1, k2)) == compose_channels(ch1, ch2)

        # Parallel tensor product parity
        ch_a = occupancy_channel(1 // 2, 1)
        @test kernel_matrix(tensor_kernel(k1, to_finite_kernel(ch_a))) ==
            parallel_channels(ch1, ch_a).likelihood

        # Exact Bayesian inversion parity with FiniteKernels.invert_kernel!
        prior = [2 // 5, 3 // 5]
        fk_prior = state(FiniteSpace(FiniteAxis(ch1.state_name, ch1.states)), prior)
        inv_fk = invert_kernel(fk_prior, k1)
        inv_em = posterior_belief(prior, ch1)
        @test vec(kernel_matrix(inv_fk.evidence)) == inv_em.evidence
        @test kernel_matrix(inv_fk.inverse) == inv_em.inverse
        for y in eachindex(inv_em.posteriors)
            if inv_em.posteriors[y] === nothing
                @test inv_fk.posteriors[y] === nothing
            else
                @test vec(kernel_matrix(inv_fk.posteriors[y])) == inv_em.posteriors[y]
            end
        end
    end

    @testset "EcologicalMonitoringDecisionAnalysisExt (Experiment, EVSI, ENBS, survey_or_act)" begin
        # Exact finite EVSI & survey_or_act via to_experiment
        payoff = PayoffTable(
            [:do_nothing, :treat], [:unoccupied, :occupied],
            [100 20; 85 90]
        )
        prob = DecisionProblem(
            payoff,
            FiniteBelief([:unoccupied, :occupied], [1 // 2, 1 // 2]);
            baseline = :do_nothing
        )
        ch = occupancy_channel(3 // 4, 3)
        exp_ch = to_experiment(ch)
        @test exp_ch isa Experiment
        @test Experiment(ch) == exp_ch
        val_evsi = evsi(prob, exp_ch)
        @test val_evsi isa Rational
        @test val_evsi > 0

        # Garbled experiment has strictly smaller EVSI (Blackwell's theorem!)
        G = ObservationChannel(
            ch.observations, [:neg, :pos],
            [
                1 // 1 1 // 3 0 // 1 0 // 1;
                0 // 1 2 // 3 1 // 1 1 // 1
            ]
        )
        @test evsi(prob, to_experiment(compose_channels(ch, G))) <= val_evsi

        # survey_or_act works directly with to_experiment(ch)
        soa = survey_or_act(
            prob, exp_ch; action_costs = (; do_nothing = 0, treat = 50),
            survey_cost = 5
        )
        @test soa.choice in (:act_now, :survey)

        # compare_channels_mi_evsi: concrete MI-vs-EVSI rank-reversal example!
        # States (:absent, :low, :outbreak) with prior [2/5, 2/5, 1/5].
        # Only :outbreak triggers :intervene (payoffs identical under :absent and :low).
        # Channel A distinguishes :absent vs :low perfectly (MI = 0.8 bits) but never shifts
        # the optimal decision (EVSI = 0.0). Channel B pools :absent & :low and detects
        # :outbreak perfectly (MI = H(0.2) ≈ 0.7219 bits < 0.8, EVSI = EVPI = 18.0)!
        rr_payoff = PayoffTable(
            [:wait, :intervene], [:absent, :low, :outbreak],
            [100 100 0; 70 70 90]
        )
        rr_prob = DecisionProblem(
            rr_payoff,
            FiniteBelief(
                [:absent, :low, :outbreak],
                [2 // 5, 2 // 5, 1 // 5]
            );
            baseline = :wait
        )
        ch_high_mi = ObservationChannel(
            [:absent, :low, :outbreak], [:y1, :y2],
            [
                1 // 1 0 // 1 1 // 2;
                0 // 1 1 // 1 1 // 2
            ]
        )
        ch_actionable = ObservationChannel(
            [:absent, :low, :outbreak], [:safe, :alert],
            [
                1 // 1 1 // 1 0 // 1;
                0 // 1 0 // 1 1 // 1
            ]
        )
        cmp = compare_channels_mi_evsi(
            rr_prob,
            (;
                high_mi_irrelevant = ch_high_mi,
                low_mi_actionable = ch_actionable,
            )
        )
        @test length(cmp) == 2
        @test cmp[1].channel === :low_mi_actionable
        @test cmp[2].channel === :high_mi_irrelevant
        @test cmp[2].mi > cmp[1].mi
        @test isapprox(cmp[2].mi, 0.8; atol = 1.0e-12)
        @test cmp[1].evsi > cmp[2].evsi
        @test isapprox(cmp[1].evsi, 18.0; atol = 1.0e-12)
        @test isapprox(cmp[2].evsi, 0.0; atol = 1.0e-12)
        @test isapprox(cmp[1].evpi_fraction, 1.0; atol = 1.0e-12)
        @test isapprox(cmp[2].evpi_fraction, 0.0; atol = 1.0e-12)
        @test cmp[1].mi_rank == 2 && cmp[1].evsi_rank == 1 && cmp[1].rank_reversal
        @test cmp[2].mi_rank == 1 && cmp[2].evsi_rank == 2 && cmp[2].rank_reversal

        # Costs re-rank ENBS cleanly, and Vector{Pair}/Dict/Vector{ObservationChannel}/nats work
        cmp_cost = compare_channels_mi_evsi(
            rr_prob,
            [
                :high_mi_irrelevant => ch_high_mi,
                :low_mi_actionable => ch_actionable,
            ];
            costs = (;
                high_mi_irrelevant = 1.0,
                low_mi_actionable = 25.0,
            )
        )
        @test cmp_cost[1].channel === :high_mi_irrelevant
        @test isapprox(cmp_cost[1].enbs, -1.0; atol = 1.0e-12)
        @test isapprox(cmp_cost[2].enbs, -7.0; atol = 1.0e-12)

        cmp_nats = compare_channels_mi_evsi(
            rr_prob, [ch_high_mi, ch_actionable];
            costs = [0.0, 2.0], base = MathConstants.e
        )
        @test cmp_nats[1].channel === :channel_2
        @test isapprox(cmp_nats[2].mi, 0.8 * log(2.0); atol = 1.0e-12)
        cmp_dict = compare_channels_mi_evsi(
            rr_prob,
            Dict(:a => ch_high_mi, :b => ch_actionable);
            costs = Dict(:a => 0.0, :b => 0.0)
        )
        @test cmp_dict[1].channel === :b

        # Sample-based MonitoringStudyDesign for :occupancy, :multiscale_edna, :nmixture, :distance
        rng = Xoshiro(777)
        n_d = 400
        draws_edna = (;
            psi = clamp.(0.45 .+ 0.15 .* randn(rng, n_d), 0.05, 0.95),
            theta = clamp.(0.65 .+ 0.08 .* randn(rng, n_d), 0.1, 0.95),
            p = clamp.(0.75 .+ 0.06 .* randn(rng, n_d), 0.1, 0.95),
        )
        sb_edna = SampleBelief(draws_edna)
        Q_edna = vcat(
            (100.0 .* (1.0 .- draws_edna.psi))',
            (70.0 .* (1.0 .- draws_edna.psi) .+ 45.0 .* draws_edna.psi)'
        )
        prob_edna = DecisionProblem(
            PayoffTable(
                [:no_action, :manage],
                [Symbol(:s, i) for i in 1:n_d], Q_edna
            ),
            sb_edna; baseline = :no_action
        )
        d_occ = monitoring_study_design(:occupancy; sites = 15, visits = 3)
        d_edna = monitoring_study_design(:multiscale_edna; sites = 15, samples = 3, pcrs = 3)
        e_occ = evsi(prob_edna, SummaryStatistics(prob_edna, d_occ; seed = 11))
        e_edna_ss = evsi(prob_edna, SummaryStatistics(prob_edna, d_edna; seed = 12))
        e_edna_is = evsi(
            prob_edna,
            ImportanceSampling(prob_edna, d_edna; seed = 13, datasets = 80)
        )
        @test e_occ.value >= 0.0 && isfinite(e_occ.standard_error)
        @test e_edna_ss.value >= 0.0 && isfinite(e_edna_ss.standard_error)
        @test e_edna_is.value >= 0.0 && isfinite(e_edna_is.standard_error)

        # enbs_curve & optimal_sample_size across site counts
        ns = [5, 15, 30, 60]
        evs = [
            evsi(
                prob_edna,
                SummaryStatistics(
                    prob_edna,
                    monitoring_study_design(
                        :multiscale_edna; sites = s,
                        samples = 3, pcrs = 3
                    );
                    seed = 20 + s
                )
            ) for s in ns
        ]
        curve = enbs_curve(evs; n = ns, setup_cost = 0.5, per_sample_cost = 0.05, population = 10)
        opt = optimal_sample_size(curve)
        @test opt.n in ns

        # :nmixture and :distance MonitoringStudyDesign
        draws_nm = (;
            lambda = clamp.(4.0 .+ 2.0 .* randn(rng, n_d), 0.5, 15.0),
            p = clamp.(0.5 .+ 0.1 .* randn(rng, n_d), 0.1, 0.9),
        )
        sb_nm = SampleBelief(draws_nm)
        Q_nm = vcat((-2.0 .* draws_nm.lambda)', (-6.0 .- 0.5 .* draws_nm.lambda)')
        prob_nm = DecisionProblem(
            PayoffTable(
                [:none, :control],
                [Symbol(:s, i) for i in 1:n_d], Q_nm
            ),
            sb_nm; baseline = :none
        )
        d_nm = monitoring_study_design(:nmixture; sites = 12, visits = 3)
        e_nm_ss = evsi(prob_nm, SummaryStatistics(prob_nm, d_nm; seed = 31))
        e_nm_is = evsi(prob_nm, ImportanceSampling(prob_nm, d_nm; seed = 32, datasets = 60))
        @test e_nm_ss.value >= 0.0 && e_nm_is.value >= 0.0

        draws_ds = (;
            density = clamp.(0.01 .+ 0.005 .* randn(rng, n_d), 0.001, 0.04),
            sigma = clamp.(8.0 .+ 1.5 .* randn(rng, n_d), 2.0, 15.0),
        )
        sb_ds = SampleBelief(draws_ds)
        Q_ds = vcat((1000.0 .* draws_ds.density)', (5.0 .+ 500.0 .* draws_ds.density)')
        prob_ds = DecisionProblem(
            PayoffTable(
                [:status_quo, :intervene],
                [Symbol(:s, i) for i in 1:n_d], Q_ds
            ),
            sb_ds; baseline = :status_quo
        )
        d_ds = monitoring_study_design(:distance; effort = 1500.0, truncation = 20.0)
        e_ds_is = evsi(prob_ds, ImportanceSampling(prob_ds, d_ds; seed = 33, datasets = 60))
        @test e_ds_is.value >= 0.0 && isfinite(e_ds_is.standard_error)
    end

    @testset "EcologicalMonitoringResilienceCoreExt (ledger & CoarseningBound)" begin
        # IPM multi-stream derivation ledger
        sim_ipm = simulate_ipm(
            Xoshiro(950), 8; N0 = 120.0, phi_j = 0.35, phi_a = 0.68, f = 2.0,
            p_cmr = 0.65
        )
        ipm = fit_ipm(sim_ipm.data)
        evs = derivation_events(ipm; model_name = :dipper_ipm)
        @test length(evs) == 4 # counts + cmr + productivity + compose
        @test evs[end].kind === :compose
        led = derivation_ledger(ipm; model_name = :dipper_ipm)
        @test led isa ModelLedger
        @test led.model_name === :dipper_ipm

        # N-mixture truncation CoarseningBound & ledger error bound
        sim_nm = simulate_nmixture(Xoshiro(951), 60, 3, 5.0, 0.5)
        fit_nm = fit_nmixture(sim_nm.data; K = 40)
        cb_nm = coarsening_bound(fit_nm)
        @test cb_nm isa CoarseningBound
        @test cb_nm.metric === :tv
        @test cb_nm.method === :truncation
        @test cb_nm.error_bound == fit_nm.tail_mass
        led_nm = derivation_ledger(fit_nm)
        @test total_error_bound(led_nm) == fit_nm.tail_mass

        # Observation channel TV coarsening bound
        ch_fine = occupancy_channel(3 // 4, 2)
        ch_pert = occupancy_channel(7 // 10, 2)
        cb_ch = coarsening_bound(ch_fine, ch_pert)
        @test cb_ch.metric === :tv
        @test cb_ch.error_bound > 0.0
        @test coarsening_bound(ch_fine, ch_fine).error_bound == 0.0
    end
end
