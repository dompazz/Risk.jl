using Risk
using Documenter

DocMeta.setdocmeta!(Risk, :DocTestSetup, :(using Risk); recursive=true)

makedocs(;
    modules=[Risk],
    authors="Dominic Pazzula",
    sitename="Risk.jl",
    format=Documenter.HTML(;
        canonical="https://www.github.com/dompazz/Risk.jl",
        edit_link="initial",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/dompazz/Risk.jl",
    devbranch="initial",
)
