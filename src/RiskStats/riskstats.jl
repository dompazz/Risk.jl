module RiskStats
using Statistics
using DataFrames
using Distributions
using QuadGK
using StatsBase
using Base.Threads
using LoopVectorization
include(joinpath(@__DIR__,"../Portfolio/portfolio.jl"))
import .Portfolio.ReturnType

# This module is intended to be part of the larger Risk module.
# Exported functions, types, and constants can be added here.

export ewCovar, expW, missingCov, VaR, ES, aggRisk, nearPSD, highamNearestPSD, cubeAggregate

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


function fast_sum(x::AbstractArray{T}) where {T}
    if length(x) > 10^3
        s = zero(T)
        @tturbo for i in eachindex(x)
            s += x[i]
        end
        return s
    else
        s = zero(T)
        @turbo for i in eachindex(x)
            s += x[i]
        end
        return s
    end
end

"""
    cubeAggregate(df::DataFrame; dims=[:dim1, :dim2, :dim3], facts=[:f1,:f2,:f3,:f4,:f5])

Perform OLAP cube-style aggregation on a DataFrame by creating all possible combinations of dimension rollups.

# Arguments
- `df::DataFrame`: Input DataFrame containing the data to aggregate
- `dims`: Vector of Symbols specifying the dimension columns to aggregate over (default: `[:dim1, :dim2, :dim3]`)
- `facts`: Vector of Symbols specifying the fact columns to sum during aggregation (default: `[:f1,:f2,:f3,:f4,:f5]`)

# Returns
- `DataFrame`: A DataFrame containing all possible aggregation levels, where:
  - Each row represents a unique combination of dimension values and iteration
  - Rolled-up dimensions are filled with `missing` values
  - Fact columns contain summed values for each aggregation level
  - The `:StateID` column is always preserved as a grouping dimension

# Description
This function implements OLAP cube aggregation by generating 2^n different aggregation levels, where n is the number of dimensions. For each level, it:
1. Determines which dimensions to keep and which to roll up using bit manipulation
2. Groups the data by the kept dimensions plus `:StateID`
3. Sums the fact columns within each group
4. Fills rolled-up dimension columns with `missing` values
5. Maintains consistent column ordering across all aggregation levels

The function uses a binary mask to iterate through all possible combinations of dimensions to keep vs. roll up, creating a complete cube of aggregated data.

# Example
```julia
# Sample data
df = DataFrame(
    dim1 = ["A", "A", "B", "B", "A", "B"],
    dim2 = ["X", "Y", "X", "Y", "X", "Y"], 
    dim3 = ["P", "P", "Q", "Q", "P", "Q"],
    StateID = [1, 1, 1, 1, 2, 2],
    f1 = [10, 20, 30, 40, 15, 25],
    f2 = [5, 10, 15, 20, 7, 12]
)

# Perform cube aggregation
result = cubeAggregate(df; dims=[:dim1, :dim2, :dim3], facts=[:f1, :f2])

# Result contains all aggregation levels:
# - Grand total (all dims missing)
# - Single dimension aggregations (dim1 only, dim2 only, dim3 only)
# - Two dimension aggregations (dim1+dim2, dim1+dim3, dim2+dim3)  
# - Full detail level (all dimensions present)
```

# Notes
- The `:StateID` column is automatically included in all grouping operations
- Rolled-up dimensions are marked with `missing` values to indicate aggregation
- All fact columns are summed using the `sum` function
- Column order is preserved as: dimensions, StateID, facts
"""
function cubeAggregate(df::DataFrame; dims=[:dim1, :dim2, :dim3], facts=[:f1,:f2,:f3,:f4,:f5])
    results = DataFrame[]
    n = length(dims)

    for mask in 0:(2^n - 1)
        keep_dims = Symbol[]
        rolled_up = Symbol[]

        for (i, d) in enumerate(dims)
            if (mask >> (i-1)) & 1 == 1
                push!(keep_dims, d)   # keep this dimension
            else
                push!(rolled_up, d)   # roll this one up
            end
        end

        group_keys = vcat(keep_dims, [:StateID])

        gdf = groupby(df, group_keys)
        agg = combine(gdf, [f => fast_sum => f for f in facts]...)

        # Insert rolled-up columns filled with `missing`
        for d in rolled_up
            agg[!, d] .= missing
        end

        # Ensure consistent column order
        agg = select!(agg, dims..., :StateID, facts...)

        push!(results, agg)
    end

    return vcat(results...)
end


"""
    cubeAggregate(data::AbstractVector; dims=[:dim1, :dim2, :dim3], facts=[:f1, :f2, :f3, :f4, :f5])

Perform OLAP cube-style aggregation on an array of structs (for example any concrete subtype of
`Portfolio.ReturnType`). Each struct must expose its fields via `getproperty` and support keyword
construction so aggregated rows can be rebuilt.

# Arguments
- `data::AbstractVector`: Collection of portfolio return structs to aggregate.
- `dims`: Symbols identifying the dimension fields to roll up. Defaults to `[:dim1, :dim2, :dim3]`.
- `facts`: Symbols identifying numeric fact fields to sum. Defaults to `[:f1, :f2, :f3, :f4, :f5]`.

# Returns
- `Vector{T}` containing one struct per aggregation level with rolled-up dimensions populated with
  `missing` and fact fields holding aggregated totals.

# Notes
- All tracked dimension/fact fields must be covered by `dims` or `facts`.
- Dimension fields should accept `missing` (for example `Union{Missing, String}`) to allow rollups.
- Fact fields are summed using a promoted floating-point accumulator with missing values treated as
  absent observations.
"""
function cubeAggregate(data::AbstractVector;
                       dims=[:dim1, :dim2, :dim3],
                       facts=[:f1, :f2, :f3, :f4, :f5])
    nDim = length(dims)
    nFacts = length(facts)
    nObs = size(data,1)
    t = typeof(data[1])
    results = t[]
    factValues = Array{Float64}(undef, nObs, nFacts)
    for i in 1:nFacts
        factValues[:, i] = [convert(Float64, getproperty(p, facts[i])) for p in data]
    end


    # Get the index of each of the unique fact values
    idx = Dict{Tuple,Vector{Int}}()
    _rt = @elapsed for i in 1:nObs
        fact_tuple = (tuple((getproperty(data[i], f) for f in dims)...,data[i].StateID))
        idx[fact_tuple] = [i]
    end
    println("First Loop: $_rt")

    idxRolls = Dict{Tuple,Set{Int}}()
    # idxRolls[(missing,missing)] = [i for i in 1:nObs]

    used_keys = []

    _rt = @elapsed for mask in 0:(2^nDim - 1)
        keep_dims = [nDim+1] # Always keep the StateID
        rolled_up = Int[]

        for (i, d) in enumerate(dims)
            if (mask >> (i-1)) & 1 == 1
                push!(keep_dims, i)   # keep this dimension
            else
                push!(rolled_up, i)   # roll this one up
            end
        end
        # println("Keeping: ", keep_dims)
        # println("Rolling up: ", rolled_up)

        for (key,v) in idx 
            k = Vector{Any}(undef,nDim+1)
            for i in keep_dims
                k[i] = key[i]
            end
            for j in rolled_up
                k[j] = missing
            end
            _k = tuple(k...)
            # println("k: $_k")
            # push!(used_keys,_k)
            if haskey(idxRolls, _k)
                push!(idxRolls[_k], v...)
            else
                idxRolls[_k] = Set(v)
            end
        end
    end
    println("Second Loop: $_rt")

    _keys = collect(keys(idxRolls))
    nIDX = length(_keys)
    nth = max(min(Threads.nthreads(), nIDX), 1)
    chunk = cld(nIDX, nth)
    thread_accums = Vector{Vector{t}}(undef, nth)

    _rt = @elapsed Threads.@threads for tid in 1:nth
        start_idx = (tid - 1) * chunk + 1
        if start_idx > nIDX
            thread_accums[tid] = t[]
            continue
        end
        end_idx = min(start_idx + chunk - 1, nIDX)
        local_accum = t[]
        for kIdx in start_idx:end_idx
            k = _keys[kIdx]
            v = idxRolls[k]

            f = @view factValues[collect(v),:]
            aggF = sum(f,dims=1)
            pairs_vec = Vector{Pair{Symbol, Any}}(undef,nDim+nFacts+1)
            for i in 1:nDim
                pairs_vec[i] = dims[i] => k[i]
            end
            for i in 1:nFacts
                pairs_vec[i+nDim] = facts[i] => aggF[1,i]
            end
            pairs_vec[1+nDim+nFacts] = :StateID=>k[nDim+1]
            push!(local_accum,t(;pairs_vec...))
        end
        thread_accums[tid] = local_accum
    end

    println("Third Loop: $_rt")

    return vcat(thread_accums...)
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