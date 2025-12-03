module Simulation

    using Random
    using LinearAlgebra
    using Distributions

    import ..RiskStats: nearPSD, cholPSD!

    export simulateNormal, simulatePCA

    include(joinpath(@__DIR__,"normal.jl"))

end