

module Returns

using DataFrames
using Dates

export return_accumulate, aggDiscreteReturns, return_calculate

"""
    return_accumulate(returns::DataFrame; method="DISCRETE", toFreq="MONTH", dateColumn="date")

Aggregate returns in a DataFrame to a specified frequency (DAY, MONTH, QUARTER, YEAR) using either discrete or log return methods.

# Arguments
- returns: DataFrame containing return columns and a date column
- method: "DISCRETE" (default) or "LOG"
- toFreq: Target frequency ("DAY", "MONTH", "QTR", "YR")
- dateColumn: Name of the date column (default "Date")

# Returns
DataFrame with aggregated returns and corresponding date columns.
"""

    function return_accumulate(returns::DataFrame;
        method="DISCRETE",
        toFreq="MONTH",
        dateColumn="Date"
    )

    if uppercase(toFreq) in ("DAY", "DAILY")
        # println("Daily")
        byVars = [:year, :month, :day]
        _selector = "YMD"
    elseif uppercase(toFreq) in ("MONTH","MONTHLY","MTH")
        # println("Monthly")
        byVars = [:year, :month]
        _selector = "YM"
    elseif uppercase(toFreq) in ("QTR","QUARTERLY","QUARTER")
        # println("Quarterly")
        byVars = [:year, :qtr]
        _selector = "YQ"
    elseif uppercase(toFreq) in ("YR","YEARLY","YEAR")
        # println("Yearly")
        byVars = [:year]
        _selector = "Y"
    else
        throw(ArgumentError(string("toFreq: ", toFreq, " must be one of ",
                ("DAY", "DAILY")," / ",
                ("MONTH","MONTHLY","MTH")," / ",
                ("QTR","QUARTERLY","QUARTER")," / ",
                ("YR","YEARLY","YEAR")
                )))
    end

    # println(byVars)

    vars = names(returns)
    nVars = length(vars)
    vars = Symbol.(vars[vars.!=dateColumn])
    if nVars == length(vars)
        throw(ArgumentError(string("dateColumn: ", dateColumn, " not in DataFrame: ",vars)))
    end
    nVars = nVars-1
    n = size(returns,1)
    dc = Symbol(dateColumn)

    out = returns[:, vars]
    dates = returns[:,dc]
    out[!,:year] =  Dates.Year.(dates)
    if findfirst("M", _selector) != nothing
        out[!,:month] = Dates.Month.(dates)
    end
    if findfirst("Q", _selector) != nothing
        out[!,:qtr] = Dates.quarterofyear.(dates)
    end
    if findfirst("D", _selector) != nothing
        out[!,:day] = Dates.Day.(dates)
    end


    if uppercase(method) == "DISCRETE"
        out = DataFrames.rename(
                combine(
                    groupby(out,byVars),
                    [vars[i] => aggDiscreteReturns for i in 1:size(vars,1)]
                ),
                Dict(Symbol(String(string(vars[i],"_aggDiscreteReturns"))) => vars[i] for i in 1:size(vars,1))
            )
    elseif uppercase(method) == "LOG"
        out = DataFrames.rename(
                combine(
                    groupby(out,byVars),
                    [vars[i] => sum for i in 1:size(vars)[1]]
                ),
                Dict(Symbol(String(string(vars[i],"_sum"))) => vars[i] for i in 1:size(vars,1))
            )
    else
        throw(ArgumentError(string("method: ", method, " must be in (\"LOG\",\"DISCRETE\")")))
    end

    if "YM" == _selector
        out[!, dc] = Date.(out.year,out.month).+ Dates.Month(1) .- Dates.Day(1)
    elseif "YQ"  == _selector
        out[!, dc] = Date.(out.year) + Dates.Month.( out.qtr .* 3) .- Dates.Day(1)
    elseif "YMD" == _selector
        out[!, Symbol(dateColumn)] = Date.(out.year,out.month,out.day)
    else
        out[!, Symbol(dateColumn)] = Date.(out.year) .+ Dates.Year(1) .- Dates.Day(1)
    end

    return(out[!, vcat(dc, vars)])
    end


    """
    aggDiscreteReturns(returns)
    
    Aggregate a vector of discrete returns into a single cumulative return.
    
    # Arguments
    - returns: Vector of discrete returns
    
    # Returns
    Cumulative discrete return as a Float64.
    """
    function aggDiscreteReturns(returns)
        n = size(returns,1)
        p = 1.0
        @inbounds for i ∈ 1:n
            p = p * (returns[i] + 1.0)
        end
        return(p-1.0)
    end

    """
    return_calculate(prices::DataFrame; method="DISCRETE", dateColumn="Date")

    Calculate returns from a DataFrame of prices using either discrete or log return methods.

    # Arguments
    - prices: DataFrame containing price columns and a date column
    - method: "DISCRETE" (default) or "LOG"
    - dateColumn: Name of the date column (default "Date")

    # Returns
    DataFrame with calculated returns for each column and corresponding dates.
    """
    function return_calculate(prices::DataFrame;
        method="DISCRETE",
        dateColumn="Date")

        # println("TEST")
        vars = names(prices)
        nVars = length(vars)
        vars = Symbol.(vars[vars.!=dateColumn])
        if nVars == length(vars)
            throw(ArgumentError(string("dateColumn: ", dateColumn, " not in DataFrame: ",vars)))
        end
        nVars = nVars-1

        p = Matrix(prices[!,vars])
        n = size(p,1)
        m = size(p,2)
        p2 = Array{Union{Missing,Float64},2}(undef,n-1,m)
        # p = p[1:(n-1),:]

        @inbounds for i ∈ 1:(n-1), j ∈ 1:m
            p2[i,j] = p[i+1,j] / p[i,j]
        end

        if uppercase(method) == "DISCRETE"
            p2 = p2 .- 1.0
        elseif uppercase(method) == "LOG"
            p2 = log.(p2)
        else
            throw(ArgumentError(string("method: ", method, " must be in (\"LOG\",\"DISCRETE\")")))
        end

        dates = prices[2:n,Symbol(dateColumn)]
        out = DataFrame(Symbol(dateColumn)=>dates)
        for i in 1:nVars
            out[!,vars[i]] = p2[:,i]
        end
        return(out)
    end
end # module Returns
