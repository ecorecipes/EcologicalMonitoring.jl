using JET
using EcologicalMonitoring
using Test

@testset "JET static analysis" begin
    JET.test_package(EcologicalMonitoring; target_modules = (EcologicalMonitoring,), toplevel_logger = nothing)
end
