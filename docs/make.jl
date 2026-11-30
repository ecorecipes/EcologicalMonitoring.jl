using Documenter
using EcologicalInterfaces
using EcologicalMonitoring

DocMeta.setdocmeta!(EcologicalMonitoring, :DocTestSetup, :(using EcologicalMonitoring);
                    recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

reference = Any["Category-theoretic blueprint" => "categorical.md",
                "API Reference" => ["Occupancy models" => "api/occupancy.md",
                                    "Abundance estimation" => "api/abundance.md",
                                    "Capture–mark–recapture and SCR" => "api/cmr.md",
                                    "Integrated population models" => "api/ipm.md",
                                    "Survey design and observation channels" => "api/design.md",
                                    "Ecosystem interfaces and exceptions" => "api/interfaces.md"]]

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
in_field(field) = page -> occursin(Regex("/\\d+_" * field * "_"), "/" * last(page))
ecology = filter(in_field("ecology"), tutorials)
tutorials = filter(p -> !(p in ecology), tutorials)
isempty(tutorials) || push!(pages, "Tutorials" => tutorials)
isempty(ecology) || push!(pages, "Case studies" => ["Ecology" => ecology])
append!(pages, reference)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "EcologicalMonitoring.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

makedocs(;
         remote_kw...,
         modules=[EcologicalMonitoring, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="EcologicalMonitoring.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/EcologicalMonitoring.jl",
                                repolink="https://github.com/ecorecipes/EcologicalMonitoring.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/EcologicalMonitoring.jl.git",
                                    devbranch="main")
