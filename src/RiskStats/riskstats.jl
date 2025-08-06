module RiskStats
using Statistics
using DataFrames
using Distributions
using QuadGK
using StatsBase

# This module is intended to be part of the larger Risk module.
# Exported functions, types, and constants can be added here.

export ewCovar, expW, missingCov, VaR, ES, aggRisk, nearPSD, highamNearestPSD

include("covariance.jl")



"""
    VaR(a; alpha=0.05)

Calculates the Value at Risk (VaR) for the given data `a` at the specified confidence level `alpha`.

# Arguments
- `a`: Array or collection of numerical values representing returns or losses.
- `alpha`: Confidence level for VaR calculation (default is 0.05, representing 95% confidence).

# Returns
- The VaR value, which is the quantile of the distribution of `a` at the specified `alpha` level.

# Example
"""
function VaR(a; alpha=0.05)
    x = sort(a)
    nup = convert(Int64,ceil(size(a,1)*alpha))
    ndn = convert(Int64,floor(size(a,1)*alpha))
    v = 0.5*(x[nup]+x[ndn])

    return -v
end

"""
    VaR(d::T; alpha=0.05) where T <: UnivariateDistribution

Computes the Value at Risk (VaR) at the specified confidence level `alpha` for a given univariate probability distribution `d`.

# Arguments
- `d::T`: A univariate probability distribution (subtype of `UnivariateDistribution`).
- `alpha`: The significance level (default is `0.05`), representing the probability of loss exceeding the VaR.

# Returns
- The VaR value corresponding to the given confidence level.

# Example
"""
function VaR(d::T; alpha=0.05) where T <: UnivariateDistribution
    -quantile(d,alpha)
end

"""
    ES(a; alpha=0.05)

Calculates the Expected Shortfall (ES) at a given significance level `alpha` for the input array `a`.

# Arguments
- `a`: Array of numerical values representing losses or returns.
- `alpha`: Significance level (default is 0.05), representing the tail probability for which the ES is computed.

# Returns
- The expected shortfall, which is the average of losses exceeding the Value-at-Risk (VaR) at the specified `alpha` level.

# Example
"""
function ES(a; alpha=0.05)
    #ReWrite VaR code so that we are not forcing a double sort on a
    x = sort(a)
    nup = convert(Int64,ceil(size(a,1)*alpha))
    ndn = convert(Int64,floor(size(a,1)*alpha))
    v = 0.5*(x[nup]+x[ndn])
    
    es = mean(x[x.<=v])
    return -es
end

"""
    ES(d::T; alpha=0.05) where T <: UnivariateDistribution

Calculates the Expected Shortfall (ES) at the specified significance level `alpha` for a given univariate probability distribution `d`.

# Arguments
- `d::T`: A univariate probability distribution, subtype of `UnivariateDistribution`.
- `alpha`: Significance level for ES calculation (default is `0.05`).

# Returns
- The expected shortfall value at the given `alpha` level.

# Example
"""
function ES(d::T; alpha=0.05) where T <: UnivariateDistribution
    v = VaR(d;alpha=alpha)
    f(x) = x*pdf(d,x)
    st = quantile(d,1e-12)
    return -quadgk(f,st,-v)[1]/alpha
end


#Calculation of Risk Metrics

#
"""
    aggRisk(df, aggLevel::Vector{Symbol}; metrics=[...])

Aggregate risk statistics in the given DataFrame `df` at the specified aggregation levels, with user-specified metrics and optional percentage columns.

# Arguments
- `df`: A `DataFrame` containing risk data to be aggregated.
- `aggLevel`: A vector of `Symbol`s specifying the columns to group by for aggregation.
- `metrics`: A vector of tuples `(colname, func, pctflag)` where:
    - `colname`: Symbol for the output column name
    - `func`: Function to apply to the `:pnl` column (e.g., `x -> VaR(x, alpha=0.05)`)
    - `pctflag`: Boolean, if true, also create a percentage column (e.g., `:VaR95_Pct`)

# Returns
- A `DataFrame` with risk statistics aggregated at the specified levels, including any requested percentage columns.

# Example
aggRisk(df, [:portfolio, :asset]; metrics=[
    (:VaR90, x -> VaR(x, alpha=0.10), true),
    (:VaR95, x -> VaR(x, alpha=0.05), true),
    (:ES95, x -> ES(x, alpha=0.05), true),
    (:mean, mean, false)
])
"""
function aggRisk(df, aggLevel::Vector{Symbol};
                 metrics=[
                     (:VaR95, x -> VaR(x, alpha=0.05), true),
                     (:ES95, x -> ES(x, alpha=0.05), true),
                     (:VaR99, x -> VaR(x, alpha=0.01), true),
                     (:ES99, x -> ES(x, alpha=0.01), true),
                     (:Standard_Dev, std, false),
                     (:min, x -> extrema(x)[1], false),
                     (:max, x -> extrema(x)[2], false),
                     (:mean, mean, false)
                 ])
    gdf = []
    isFinal = true

    if !isempty(aggLevel)
        isFinal = false
        gdf = groupby(df, vcat(aggLevel, [:iteration]))
        agg = combine(gdf,
            :currentValue => sum => :currentValue,
            :simulatedValue => sum => :simulatedValue,
            :pnl => sum => :pnl
        )
        gdf = groupby(agg, aggLevel)
    else
        gdf = groupby(df, [:iteration])
        gdf = combine(gdf,
            :currentValue => sum => :currentValue,
            :simulatedValue => sum => :simulatedValue,
            :pnl => sum => :pnl
        )
    end

    # Build combine arguments dynamically
    combine_args = [(:currentValue => (x -> first(x, 1)) => :currentValue)]
    pct_cols = Symbol[]
    for metric in metrics
        colname, func, pctflag = metric
        push!(combine_args, :pnl => func => colname)
        if pctflag
            push!(pct_cols, colname)
        end
    end

    risk = combine(gdf, combine_args...)

    # Add percentage columns for flagged metrics
    for col in pct_cols
        risk[!, Symbol(col, :_Pct)] = risk[!, col] ./ risk.currentValue
    end

    if isFinal
        return risk
    else
        n = length(aggLevel)
        uplevel = aggRisk(df, aggLevel[1:(n-1)]; metrics=metrics)
        uplevel[!, aggLevel[n]] .= "Total"
        return append!(risk, uplevel)
    end
end

end # module RiskStats