function owned_undocumented(M; allow = Symbol[])
    return filter(
        n -> Base.which(M, n) === M && n ∉ allow,
        Base.Docs.undocumented_names(M)
    )
end

@testset "Docstrings, reserved ecosystem names, and zero Core.Box" begin
    @test isempty(owned_undocumented(EcologicalMonitoring))
    @test length(names(EcologicalMonitoring)) >= 50
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom,
        )
        @test reserved ∉ names(EcologicalMonitoring)
        @test !isdefined(EcologicalMonitoring, reserved)
    end

    # Ensure strictly Catlab-free Project.toml (ADR 0009)
    proj = read(joinpath(@__DIR__, "..", "Project.toml"), String)
    for forbidden in ("Catlab", "GATlab", "ACSets")
        @test !occursin(forbidden, proj)
    end

    # Ensure no method of EcologicalMonitoring contains a boxed closure variable (`Core.Box`).
    boxed = String[]
    for name in names(EcologicalMonitoring; all = true)
        isdefined(EcologicalMonitoring, name) || continue
        f = getfield(EcologicalMonitoring, name)
        f isa Function || continue
        for method in methods(f)
            method.module === EcologicalMonitoring || continue
            code = try
                Base.uncompressed_ir(method)
            catch
                continue
            end
            for statement in code.code
                statement isa Expr && statement.head === :(=) || continue
                target = statement.args[1]
                target isa Core.SlotNumber || continue
                occursin("Core.Box", string(statement.args[2])) || continue
                push!(
                    boxed,
                    string(
                        method.name, " (", basename(string(method.file)), ":",
                        method.line, "): ", code.slotnames[target.id]
                    )
                )
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
