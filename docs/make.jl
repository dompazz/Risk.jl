using Risk
using Documenter

DocMeta.setdocmeta!(Risk, :DocTestSetup, :(using Risk); recursive=true)

makedocs(;
    modules=[Risk],
    authors="Dominic Pazzula",
    sitename="Risk.jl",
    format=Documenter.HTML(;
        canonical="https://dpazzula@dumac.duke.edu.github.io/Risk.jl",
        edit_link="master",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/dpazzula@dumac.duke.edu/Risk.jl",
    devbranch="master",
)
