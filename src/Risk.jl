module Risk



include(joinpath(@__DIR__, "Returns", "returns.jl"))
using .Returns

include(joinpath(@__DIR__, "RiskStats", "riskstats.jl"))
using .RiskStats

export Returns, RiskStats
# export Returns.return_accumulate, Returns.aggDiscreteReturns, Returns.return_calculate

end

