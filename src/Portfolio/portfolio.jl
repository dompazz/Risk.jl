module Portfolio
	using Dates, DataFrames

	export BaseHoldingType, HoldingType, pricer, @inherit, State, StateType
	export @kwconstructor, inherit
	export InitialState, FwdState, BaseState, HistoricState, States
	export getInitialState, getFwdStates, getHistoricStates, getFwdStateWithHistory
	export PricePortfolio, ReturnType, BaseReturnType, PRICING_CACHE, ResetPricingCache!
	export structs2DataFrame

	include(joinpath(@__DIR__,"util.jl"))
	include(joinpath(@__DIR__,"states.jl"))

	"""
		HoldingType

	An abstract type to be the super type for all portfolio holdings.
	"""
	abstract type HoldingType end

	"""
		BaseHoldingType

	An base type representing the base class for different types of holdings in a financial portfolio.
	Subtypes of `BaseHoldingType` should implement specific holding behaviors and properties.
	Use the @import macro to include the fields from this base type in your custom holding types.

	#Fields
		Type::Symbol
		ID::Int64
		MutableFields::Dict{Symbol, Any}
	"""
	struct BaseHoldingType <: HoldingType
		Type
		ID::Int64
		MutableFields::Dict{Symbol, Any}
	end


	"""
		ReturnType

	An abstract type to be the super type for all pricing return values.
	"""
	abstract type ReturnType end

	"""
		BaseReturnType

	A type alias or abstract type that represents the base return type for pricing functions. 
	Use the @import macro to include the fields from this base type in your custom return types.

	#Fields
		StateID::Int64
		HoldingID::Int64
		Price::Float64

	"""
	struct BaseReturnType <: ReturnType
		StateID::Int64
		HoldingID::Int64
		Price::Float64
	end

	"""
    pricer(state::AbstractArray{T}, holding::H) where {T <: State, H <: HoldingType}

		Generic pricing function for portfolio holdings. This function serves as a fallback for holdings that do not have a specific `pricer` implementation. 

		# Arguments
		- `state`: An array of market states (subtypes of `State`) used for pricing.
		- `holding`: A portfolio holding (subtype of `HoldingType`) to be priced.

		# Throws
		- `ErrorException`: If called directly, indicating that a specific `pricer` function must be implemented for the given holding type.

		# Notes
		To price a specific holding type, create a new `pricer` function specialized for that holding type.

		# Example
		```julia
		@inherit Equity BaseHoldingType HoldingType begin		
			ticker::String
			shares::Float64
		end

		function pricer(state::AbstractArray{T}, holding::Equity) where {T <: State}
			# Custom pricing logic for Equity
			return BaseReturnType(StateID=state[1].ID, HoldingID=holding.ID, Price=100.0)
		end
		```
	"""
	function pricer(state::AbstractArray{T}, holding::H, statesIdx::Int) where {T <: State, H <:HoldingType}
		throw(ErrorException("Generic Holding Type cannot be priced, create an extension and new pricer function"))
	end

"""
   		PricePortfolio(portfolio::AbstractArray{T}, states::AbstractArray{S})::Vector{ReturnType} where {T <: HoldingType, S <: State}

	Prices a portfolio of holdings across a set of market states by calling the appropriate `pricer` function for each holding.

	# Arguments
	- `portfolio`: An array of portfolio holdings (subtypes of `HoldingType`) to be priced.
	- `states`: An array of market states (subtypes of `State`) used for pricing.

	# Returns
	- A vector of `ReturnType` objects, where each element represents the pricing result for a holding.

	# Notes
	- The function dispatches to the appropriate `pricer` function for each holding type.
	- If no specific `pricer` function is defined for a holding type, the generic `pricer` function will throw an error.

	# Example
	```julia
	@inherit Equity BaseHoldingType HoldingType begin
		ticker::String
		shares::Float64
	end
	Equity(id, ticker,shares) = Equity("",id,Dict{Symbol, Any}(),ticker,shares) #empty Type and MutableFields constructor

	@inherit MyState BaseState State begin
		GOOGL::Float64
		AAPL::Float64
	end
	MyState(GOOGL::Float64, AAPL::Float64) = MyState(1, 0, Dates.today(), InitialState, 100, 200)

	function pricer(states::AbstractArray{T}, holding::Equity) where {T <: State}
		# Custom pricing logic for Equity
		s = states[end]
		p = getproperty(s,Symbol(holding.ticker))
		return BaseReturnType(StateID=states[1].ID, HoldingID=holding.ID, Price=p*h.shares)
	end

	portfolio = [Equity(1, "AAPL", 10), Equity(2,"GOOGL", 5)]
	states = [MyState(100,200)]
	results = PricePortfolio(portfolio, states)
"""
	function PricePortfolio(portfolio::AbstractArray{T}, states::AbstractArray{S})::Vector{ReturnType} where {T <: HoldingType, S <: State}
		n = length(portfolio)
		m = length(states)
		outVals = Vector{ReturnType}(undef, n*m)

		# Threads.@threads for i in 1:n
		# 	@inbounds h = portfolio[i]
		# 	for j in 1:m
		# 		@inbounds s = @view states[j:j]
		# 		@inbounds outVals[m*(i-1)+j] = pricer(s, h, 1)
		# 	end
		# end
		Threads.@threads for j in 1:m
			@inbounds s = @view states[j:j]
			for i in 1:n
				@inbounds outVals[(j-1)*n + i] = pricer(s, portfolio[i], 1)
			end
		end

    	return outVals
	end

	PricePortfolio(portfolio::Vector{T}, states::S) where {T <: HoldingType, S <: State} = PricePortfolio(portfolio,[states])
	
	
	# function PricePortfolio(portfolio::AbstractArray{T}, states::States)::Vector{ReturnType} where {T <: HoldingType}
	# 	n = length(portfolio)
	# 	m = length(states.idxFwdStates) + (ismissing(states.idxInitialState) ? 0 : 1)
	# 	outVals = Vector{ReturnType}(undef, n*m)

	# 	if ismissing(states.idxInitialState)
	# 		idx = states.idxFwdStates
	# 	else
	# 		idx = vcat(states.idxInitialState, states.idxFwdStates)
	# 	end

	# 	for i in 1:n
	# 		@inbounds h = portfolio[i]
	# 		for j in 1:m
	# 			# @inbounds s = @view states[j:j]
	# 			# @inbounds id = @view idx[j]
	# 			@inbounds outVals[m*(i-1)+j] = pricer(states, h, idx[j])
	# 		end
	# 	end
	# 	# for j in idx
	# 	# 	for i in 1:n
	# 	# 		@inbounds outVals[(j-1)*n + i] = pricer(states, portfolio[i],j)
	# 	# 	end
	# 	# end

    # 	return outVals
	# end


end # module Portfolio
