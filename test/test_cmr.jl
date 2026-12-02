@testset "Capture-mark-recapture and SCR models" begin
    @testset "Lebreton et al. (1992) European Dipper exact m-array replication" begin
        # Exact published m-array of 294 European Dippers (Cinclus cinclus, 1981-1987)
        # from Lebreton et al. (1992, Ecological Monographs 62:67-118).
        released = [22, 60, 78, 80, 88, 98]
        recaptures = [
            11 2 0 0 0 0;
            0 24 1 0 0 0;
            0 0 34 2 0 0;
            0 0 0 45 1 2;
            0 0 0 0 51 0;
            0 0 0 0 0 52
        ]
        dipper = CaptureHistoryData(released, recaptures)
        @test dipper.m_array.never_recaptured == [9, 35, 42, 32, 37, 46]
        @test sum(released) == 426
        @test occursin("MArray", sprint(show, MIME"text/plain"(), dipper.m_array))

        # Model 1: phi(.) p(.)
        m_const = fit_cjs(dipper; phi = :constant, p = :constant)
        @test m_const.converged
        @test m_const.n_params == 2
        @test isapprox(m_const.phi[1], 0.5602; atol = 1.0e-3)
        @test isapprox(m_const.p[1], 0.9026; atol = 1.0e-3)

        # Model 2: phi(flood) p(.) where flood = 1982->83 and 1983->84 (intervals 2 and 3)
        flood = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        m_flood = fit_cjs(dipper; phi = flood, p = :constant)
        @test m_flood.converged
        @test m_flood.n_params == 3
        @test isapprox(m_flood.phi[1], 0.607; atol = 2.0e-3)  # normal years
        @test isapprox(m_flood.phi[2], 0.469; atol = 2.0e-3)  # flood years
        @test isapprox(m_flood.p[1], 0.9; atol = 3.0e-3)
        @test m_flood.gof.p_value > 0.05

        # Model 3: phi(t) p(t) -- terminal product phi_6 * p_7 is confounded (rank_deficiency >= 1)
        m_time = fit_cjs(dipper; phi = :time, p = :time)
        @test m_time.converged
        @test m_time.rank_deficiency >= 1
        @test m_time.n_params == 11 # 2*(7-1) - 1 = 11 estimable parameters (Lebreton 1992)

        # Model 4: phi(t) p(.)
        m_phit = fit_cjs(dipper; phi = :time, p = :constant)
        @test m_phit.converged
        @test m_phit.n_params == 7

        cmp = compare_models(
            (;
                phi_flood_p_dot = m_flood, phi_dot_p_dot = m_const,
                phi_t_p_dot = m_phit, phi_t_p_t = m_time,
            )
        )
        @test cmp.names[1] == :phi_flood_p_dot
        @test cmp.weight[1] > 0.65
        @test occursin("CJSModel", sprint(show, MIME"text/plain"(), m_flood))

        # Unequal intervals simulation & recovery
        sim_iv = simulate_cjs(
            Xoshiro(801), [120, 120, 120, 120], 0.7, 0.65;
            intervals = [1.0, 2.0, 1.0, 0.5]
        )
        fit_iv = fit_cjs(sim_iv.data; phi = :constant, p = :constant)
        @test fit_iv.converged
        @test abs(fit_iv.phi[1] - 0.7) < 0.05
        @test abs(fit_iv.p[1] - 0.65) < 0.06
        @test haskey(parameter_draws(m_flood; n_draws = 200, seed = 8), :phi)
    end

    @testset "Closed-population CMR (Otis et al. 1978: M0, Mt, Mb)" begin
        rng = Xoshiro(802)
        N_true = 180
        K = 5
        H0 = [rand(rng) < 0.35 ? 1 : 0 for _ in 1:N_true, _ in 1:K]
        fit_m0 = fit_closed_cmr(H0; model = :M0)
        @test fit_m0.converged
        @test abs(fit_m0.N - N_true) < 25.0
        @test fit_m0.N_ci[1] <= fit_m0.N <= fit_m0.N_ci[2]
        @test abs(fit_m0.p[1] - 0.35) < 0.06

        # Time-varying p_t (Mt)
        ps = [0.2, 0.45, 0.3, 0.5, 0.25]
        Ht = [rand(rng) < ps[j] ? 1 : 0 for _ in 1:220, j in 1:K]
        fit_mt = fit_closed_cmr(Ht; model = :Mt)
        @test fit_mt.converged
        @test abs(fit_mt.N - 220.0) < 25.0
        @test length(fit_mt.p) == K

        # Behavioural trap response (Mb: p = 0.25, c = 0.65)
        Hb = zeros(Int, 200, K)
        for i in 1:200
            caught = false
            for j in 1:K
                prob = caught ? 0.65 : 0.25
                if rand(rng) < prob
                    Hb[i, j] = 1
                    caught = true
                end
            end
        end
        fit_mb = fit_closed_cmr(Hb; model = :Mb)
        @test fit_mb.converged
        @test abs(fit_mb.N - 200.0) < 35.0
        @test abs(fit_mb.p[1] - 0.25) < 0.08
        @test abs(fit_mb.c - 0.65) < 0.08
        @test haskey(parameter_draws(fit_mb; n_draws = 200, seed = 12), :c)
    end

    @testset "Pradel (1996) temporal-symmetry and Jolly-Seber POPAN" begin
        # Simulate open population with constant N_1 = 200, phi = 0.70, f = 0.35 (lambda = 1.05), p = 0.60
        rng = Xoshiro(803)
        T = 6
        φ_true, f_true, p_true = 0.7, 0.35, 0.6
        N_cur = 250
        rows = Vector{Vector{Int}}()
        # Track individual histories across T occasions
        alive_ids = collect(1:N_cur)
        for _ in 1:N_cur
            push!(rows, zeros(Int, T))
        end
        for t in 1:T
            for id in alive_ids
                rand(rng) < p_true && (rows[id][t] = 1)
            end
            t == T && break
            next_alive = Int[]
            for id in alive_ids
                rand(rng) < φ_true && push!(next_alive, id)
            end
            n_rec = round(Int, length(alive_ids) * f_true)
            for _ in 1:n_rec
                push!(rows, zeros(Int, T))
                push!(next_alive, length(rows))
            end
            alive_ids = next_alive
        end
        H = reduce(vcat, [r' for r in rows])
        N_super_true = size(H, 1)

        fit_pr = fit_pradel(H; phi = :constant, f = :constant, p = :constant)
        @test fit_pr.converged
        @test abs(fit_pr.phi[1] - φ_true) < 0.06
        @test abs(fit_pr.f[1] - f_true) < 0.06
        @test abs(fit_pr.lambda[1] - (φ_true + f_true)) < 0.06
        @test abs(fit_pr.gamma[1] - φ_true / (φ_true + f_true)) < 0.06
        @test abs(fit_pr.p[1] - p_true) < 0.06
        @test haskey(parameter_draws(fit_pr; n_draws = 100, seed = 13), :lambda)

        fit_pop = fit_popan(H; phi = :constant, p = :constant, entry = :time)
        @test fit_pop.converged
        @test abs(fit_pop.N - N_super_true) / N_super_true < 0.12
        @test isapprox(sum(fit_pop.b), 1.0; atol = 1.0e-10)
        @test abs(fit_pop.phi[1] - φ_true) < 0.06
        @test abs(fit_pop.p[1] - p_true) < 0.06
        @test haskey(parameter_draws(fit_pop; n_draws = 100, seed = 14), :N)
    end

    @testset "2D Spatial Capture-Recapture (Efford 2004; Royle et al. 2014)" begin
        # 5x5 trap grid at spacing 1.0, buffered mask with spacing 0.5
        xs = collect(0.0:1.0:4.0)
        traps = reduce(vcat, [[x y] for y in xs for x in xs])
        m = make_scr_mask(traps; buffer = 2.5, spacing = 0.5)
        sim = simulate_scr(Xoshiro(804), traps, m.mask, m.pixel_area, 5, 1.8, 0.35, 0.85)
        fit = fit_scr(sim.data)
        @test fit.converged
        @test abs(fit.density - 1.8) / 1.8 < 0.25
        @test abs(fit.g0 - 0.35) < 0.15
        @test abs(fit.sigma - 0.85) < 0.2
        @test fit.esa > 0 && isapprox(fit.density, fit.n_detected / fit.esa; rtol = 1.0e-3)
        @test occursin("SCRModel", sprint(show, MIME"text/plain"(), fit))
        draws = parameter_draws(fit; n_draws = 200, seed = 15)
        @test haskey(draws, :sigma)
    end
end
