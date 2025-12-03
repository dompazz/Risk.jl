module Risk



    include(joinpath(@__DIR__, "Returns", "returns.jl"))
    using .Returns
    export Returns
    export return_accumulate, aggDiscreteReturns, return_calculate


    include(joinpath(@__DIR__, "RiskStats", "riskstats.jl"))
    using .RiskStats
    export RiskStats
    export ewCovar, expW, missingCov, VaR, ES, aggRisk, nearPSD, highamNearestPSD, cubeAggregate

    include(joinpath(@__DIR__, "Portfolio", "portfolio.jl"))
    using .Portfolio
    export Portfolio
	export BaseHoldingType, HoldingType, pricer, @inherit, State, StateType
	export @kwconstructor, inherit
	export InitialState, FwdState, BaseState, HistoricState, States
	export getInitialState, getFwdStates, getHistoricStates, getFwdStateWithHistory
	export PricePortfolio, ReturnType, BaseReturnType, PRICING_CACHE, ResetPricingCache!
    export structs2DataFrame


    include(joinpath(@__DIR__, "Simulation", "simulation.jl"))
    using .Simulation
    export Simulation
    export simulateNormal, simulatePCA
    
end

