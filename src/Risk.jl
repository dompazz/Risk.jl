module Risk



    include(joinpath(@__DIR__, "Returns", "returns.jl"))
    using .Returns
    export Returns
    export return_accumulate, aggDiscreteReturns, return_calculate


    include(joinpath(@__DIR__, "RiskStats", "riskstats.jl"))
    using .RiskStats
    export RiskStats
    export ewCovar, expW, missingCov, VaR, ES, aggRisk, nearPSD, highamNearestPSD

    include(joinpath(@__DIR__, "Portfolio", "portfolio.jl"))
    using .Portfolio
    export Portfolio
    export BaseHoldingType, HoldingType, pricer, @inherit, State, StateType, InitialState, FwdState, BaseState
    export PricePortfolio, ReturnType, BaseReturnType, PRICING_CACHE, ResetPricingCache!


end

