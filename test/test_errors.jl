@testset "Typed errors and missing-extension guards" begin
    # Before loading FiniteKernels / DecisionAnalysis, extension hooks throw typed errors.
    ch = occupancy_channel(1 // 2, 2)
    @test_throws MissingMonitoringExtensionError to_finite_kernel(ch)
    @test_throws MissingMonitoringExtensionError from_finite_kernel(:dummy)
    @test_throws MissingMonitoringExtensionError to_experiment(ch)
    @test_throws MissingMonitoringExtensionError monitoring_study_design(:occupancy;
                                                                         sites=10, visits=3)
    @test_throws MissingMonitoringExtensionError compare_channels_mi_evsi(:dummy, [ch])

    # Error printing
    e1 = MonitoringDomainError(:psi, 1.5, "out of bounds")
    @test occursin("MonitoringDomainError", sprint(showerror, e1))
    e2 = ConvergenceError(:TestModel, 100, 0.25, "did not converge")
    @test occursin("ConvergenceError", sprint(showerror, e2))
    e3 = DesignError(:baci, "insufficient sites")
    @test occursin("DesignError", sprint(showerror, e3))
    e4 = MissingMonitoringExtensionError(:to_experiment, :DecisionAnalysis)
    @test occursin("DecisionAnalysis", sprint(showerror, e4))

    # Domain validation errors across modules
    @test_throws MonitoringDomainError OccupancyData([0 2; 1 0])
    @test_throws MonitoringDomainError OccupancyData(zeros(Int, 0, 3))
    @test_throws MonitoringDomainError NMixtureData([-1 0; 2 1])
    @test_throws MonitoringDomainError DistanceData([-0.5, 1.0]; truncation=5.0)
    @test_throws MonitoringDomainError MArray([10], [12;;])
    @test_throws MonitoringDomainError ObservationChannel([:a, :b], [:y1, :y2],
                                                          [0.5 0.5; 0.3 0.5])
    @test_throws MonitoringDomainError ObservationChannel([:a, :b], [:y1, :y2],
                                                          [-0.1 0.5; 1.1 0.5])
    @test_throws DesignError optimal_occupancy_design(0.5, 0.3; budget=1.0, site_cost=5.0,
                                                      visit_cost=1.0)
    @test_throws DesignError baci_power(; effect_size=1.0, sigma_obs=1.0, n_control=1,
                                        n_impact=3, n_before=2, n_after=2)
    @test_throws DesignError trend_power(; annual_change=-0.05, n_years=2, sigma_obs=0.1)
    @test_throws DesignError sprt_thresholds(; alpha=0.6, beta=0.1)
    @test_throws MonitoringDomainError sprt_test([0, 2, 1]; h0=0.1, h1=0.5,
                                                 distribution=:bernoulli)
end
