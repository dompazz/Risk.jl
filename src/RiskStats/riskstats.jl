module RiskStats
using Statistics
using DataFrames
using Distributions
using QuadGK
using StatsBase

# This module is intended to be part of the larger Risk module.
# Exported functions, types, and constants can be added here.

export ewCovar, expW, missing_cov, VaR, ES, aggRisk

"""
    ewCovar(X::AbstractMatrix, λ::Real)

Compute the exponentially weighted covariance matrix of the input data `X`.

# Arguments
- `X::AbstractMatrix`: A matrix where each column represents a variable and each row an observation.
- `λ::Real`: The decay factor (0 < λ < 1) controlling the weighting of recent observations.

# Returns
- `covar::Matrix`: The exponentially weighted covariance matrix.

# Description
This function calculates the covariance matrix using exponential weighting, giving more importance to recent observations. It is commonly used in financial applications to estimate time-varying covariance.

"""
function ewCovar(x,λ)
    m , _ = size(x)

    #Calculate the weights
    w = expW(m,λ)

    #Remove the weighted mean from the series and add the weights to the covariance calculation
    xm = sqrt.(w) .* (x .- w' * x)

    #covariance = (sqrt(w) # x)' * (sqrt(w) # x)  where # is elementwise multiplication.
    return xm' * xm
end

"""
    expW(m, λ)

Creates a vector of weights using an exponential decay factor `λ`, where more recent observations receive higher weights.

# Arguments
- `m`: The number of weights to generate (typically the number of observations).
- `λ`: The exponential weighting factor (lambda). Typically, this is a value between 0 and 1, where values closer to 1 give more weight to recent data.

# Returns
- The exponentially weighted result, which applies the exponential weighting scheme to the input `m` using the factor `λ`.

# Example
"""
function expW(m,λ)
    w = Vector{Float64}(undef,m)
    @inbounds for i in 1:m
        w[i] = (1-λ)*λ^(m-i)
    end
    #normalize weights to 1
    w = w ./ sum(w)
    return w
end

"""
    missing_cov(x; skipMiss=true, fun=cov)

Compute the covariance matrix of a DataFrame or matrix `x` that may contain missing values.
If missing values are present, either skip rows with any missing values (`skipMiss=true`),
or compute pairwise covariances for each variable pair using only rows where both are present (`skipMiss=false`).
The function used for covariance calculation can be customized with the `fun` argument (default: `cov`).

# Arguments
- x: matrix containing data (may include missing values)
- skipMiss: If true, skip all rows with any missing values; if false, compute pairwise covariances
- fun: Covariance function to use (default: `cov`), use `cor` for correlation instead.

# Returns
- Covariance matrix (Array{Float64,2}) or result of `fun(x)` if no missing values
"""
function missing_cov(x; skipMiss=true, fun=cov)
    n,m = size(x)
    nMiss = count.(ismissing, eachcol(x))
    #nothing missing, just calculate it.
    if 0==sum(nMiss)
        return fun(x)
    end

    idxMissing = Set.(findall.(ismissing,eachcol(x)))
    
    if skipMiss
        #Skipping Missing, get all the rows which have values and calculate the covariance
        rows = Set([i for i in 1:n])
        for c in 1:m
            for rm in idxMissing[c]
                delete!(rows,rm)
            end
        end
        rows = sort(collect(rows))
        return fun(x[rows,:])
    else
        #Pairwise, for each cell, calculate the covariance.
        out = Array{Float64,2}(undef,m,m)
        for i in 1:m
            for j in 1:i
                rows = Set([i for i in 1:n]) 
                for c in (i,j)
                    for rm in idxMissing[c]
                        delete!(rows,rm)
                    end
                end
                rows = sort(collect(rows))
                out[i,j] = fun(x[rows,[i,j]])[1,2]
                if i!=j
                    out[j,i] = out[i,j]
                end
            end
        end
        return out
    end
end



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
"""
    aggRisk(df, aggLevel::Vector{Symbol})

Aggregates risk statistics in the given DataFrame `df` at the specified aggregation levels.

# Arguments
- `df`: A `DataFrame` containing risk data to be aggregated.
- `aggLevel`: A vector of `Symbol`s specifying the columns to group by for aggregation.

# Returns
- A `DataFrame` with risk statistics aggregated at the specified levels.

# Example
"""
function aggRisk(df,aggLevel::Vector{Symbol})
    gdf = []
    isFinal = true

    if !isempty(aggLevel)
        isFinal = false
        gdf = groupby(df,vcat(aggLevel,[:iteration]))

        agg = combine(gdf,
            :currentValue => sum => :currentValue,
            :simulatedValue => sum => :simulatedValue,
            :pnl => sum => :pnl
        )
        
        gdf = groupby(agg,aggLevel)
    else
        gdf = groupby(df,[:iteration])

        gdf = combine(gdf,
            :currentValue => sum => :currentValue,
            :simulatedValue => sum => :simulatedValue,
            :pnl => sum => :pnl
        )
    end

    risk = combine(gdf, 
        :currentValue => (x-> first(x,1)) => :currentValue,
        :pnl => (x -> VaR(x,alpha=0.05)) => :VaR95,
        :pnl => (x -> ES(x,alpha=0.05)) => :ES95,
        :pnl => (x -> VaR(x,alpha=0.01)) => :VaR99,
        :pnl => (x -> ES(x,alpha=0.01)) => :ES99,
        :pnl => std => :Standard_Dev,
        :pnl => (x -> [extrema(x)]) => [:min, :max],
        :pnl => mean => :mean
    )
    risk[!,:VaR95_Pct] =  risk.VaR95 ./ risk.currentValue
    risk[!,:VaR99_Pct] =  risk.VaR99 ./ risk.currentValue
    risk[!,:ES95_Pct] =  risk.ES95 ./ risk.currentValue
    risk[!,:ES99_Pct] =  risk.ES99 ./ risk.currentValue

    if isFinal
        return risk
    else
        n = length(aggLevel)
        uplevel = aggRisk(df,aggLevel[1:(n-1)])
        uplevel[!,aggLevel[n]] .= "Total"
        return append!(risk,uplevel)
    end
end

end # module RiskStats