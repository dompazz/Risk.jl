module Portfolio
	using Dates

	export BaseHoldingType, HoldingType, pricer, @inherit, State, StateType, InitialState, FwdState, BaseState
	export PricePortfolio, ReturnType, BaseReturnType, PRICING_CACHE, ResetPricingCache!

"""
    @inherit(name, base, fields)

Macro to create a new struct inheriting fields and types from a base struct.

# Arguments
- `name`: Symbol. Name of the new struct.
- `base`: Symbol. Name of the base struct to inherit fields from.
- `fields`: Expr. Additional fields to add to the new struct.

# Example
```julia
@inherit(MyHolding, BaseHoldingType, :(ticker::String, shares::Float64))

@inherit MyHolding BaseHoldingType begin
	ticker::String
	shares::Float64
end
```
Creates a struct `MyHolding` with all fields from `BaseHoldingType` plus `ticker` and `shares`.
"""
	macro inherit(name, base, fields)
		base_type = Core.eval(@__MODULE__, base)
		base_fieldnames = fieldnames(base_type)
		base_types = [t for t in base_type.types]
		base_fields = [:($f::$T) for (f, T) in zip(base_fieldnames, base_types)]
		res = :(struct $name <: $abType end)
		push!(res.args[end].args, base_fields...)
		push!(res.args[end].args, fields.args...)
		return res
	end

"""
    @inherit(name, base, abType, fields)

Macro to create a new struct inheriting fields and types from a base struct, specifying an abstract supertype.

# Arguments
- `name`: Symbol. Name of the new struct.
- `base`: Symbol. Name of the base struct to inherit fields from.
- `abType`: Symbol. Abstract supertype for the new struct.
- `fields`: Expr. Additional fields to add to the new struct.

# Example
```julia
@inherit(MyHolding, BaseHoldingType, HoldingType, :(ticker::String, shares::Float64))

@inherit MyHolding BaseHoldingType HoldingType begin
	ticker::String
	shares::Float64
end
```
Creates a struct `MyHolding <: HoldingType` with all fields from `BaseHoldingType` plus `ticker` and `shares`.
	MyHolding <: HoldingType == true
"""
	macro inherit(name, base, abType, fields)
		base_type = Core.eval(@__MODULE__, base)
		base_fieldnames = fieldnames(base_type)
		base_types = [t for t in base_type.types]
		base_fields = [:($f::$T) for (f, T) in zip(base_fieldnames, base_types)]
		res = :(struct $name <: $abType end)
		push!(res.args[end].args, base_fields...)
		push!(res.args[end].args, fields.args...)
		return res
	end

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
		State

	An abstract type to be the super type for all market states.
	"""
	abstract type State end

	"""
		StateType

	Enum with different type of market states.
		InitialState -- The initial state of the market.
		FwdState -- A forward state of the market.
	"""
	@enum StateType InitialState=0 FwdState=1

	"""
		BaseState

	A base type representing the state of the market at a specific point in time.
	Use the @import macro to include the fields from this base type in your custom state types.

	#Fields
		ID::Int64
		horizon::Int64
		date::Date
		stateType::StateType
	"""
	struct BaseState <: State
		ID::Int64
		horizon::Int64
		date::Date
		stateType::StateType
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
	function pricer(state::AbstractArray{T}, holding::H) where {T <: State, H <:HoldingType}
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

	@inherit MyState BaseState State begin
		GOOGL::Float64
		AAPL::Float64
	end
	MyState(GOOGL::Float64, AAPL::Float64) = MyState(1, 0, Dates.today(), InitialState, GOOGL, AAPL)

	function pricer(states::AbstractArray{T}, holding::Equity) where {T <: State}
		# Custom pricing logic for Equity
		s = states[end]
		p = getproperty(s,Symbol(holding.ticker))
		return BaseReturnType(StateID=states[1].ID, HoldingID=holding.ID, Price=p*h.shares)
	end

	portfolio = [Equity("AAPL", 10), Equity("GOOGL", 5)]
	states = [MyState(100,200)]
	results = PricePortfolio(portfolio, states)
"""
	function PricePortfolio(portfolio::AbstractArray{T}, states::AbstractArray{S})::Vector{ReturnType} where {T <: HoldingType, S <: State}
		n = length(portfolio)
		outVals = Vector{ReturnType}(undef, n)

		for i in 1:n
			h = portfolio[i]
			outVals[i] = pricer(states, h)
		end

    	return outVals
	end

	PricePortfolio(portfolio::Vector{T}, states::S) where {T <: HoldingType, S <: State} = PricePortfolio(portfolio,[states])

	"""
		PRICING_CACHE

	A global dictionary used to store persistent data for each holding across calls to the `pricer` function.

	# Structure
	- The dictionary is keyed by `Int64` values representing the `ID` of each holding.
	- Each key maps to a `Dict{Symbol, Any}` that holds any number of key-value pairs for the holding.

	# Purpose
	- Allows the `pricer` function to maintain and reuse data for each holding across multiple calls.
	- Useful for caching intermediate calculations, storing state-specific data, or tracking custom metrics.

	# Example
	```julia
	# Add data to the cache for a holding with ID 1
	PRICING_CACHE[1] = Dict(:last_price => 100.0, :volatility => 0.2)

	# Access cached data
	last_price = PRICING_CACHE[1][:last_price]

	# Clear the cache
	ResetPricingCache!()
	```
"""
	const PRICING_CACHE = Dict{Int64, Dict{Symbol, Any}}()

	"""
		ResetPricingCache!()
	
	Generic Function to empty and reset the PRICING_CACHE.  Overload if necessary

	# Example
	```
	ResetPricingCache!()

	# Create new reset function to prepopulate values for the portfolio

	import Risk.ResetPricingCache!
	function ResetPricingCache!(holding::AbstractArray{H}) where {H <: HoldingType}
		empty!(PRICING_CACHE)
		for h in holding
			PRICING_CACHE[h.ID] = Dict{Symbol, Any}()
			PRICING_CACHE[h.ID][:nCalls] = 0
		end
	end
	```
"""
	function ResetPricingCache!()
		empty!(PRICING_CACHE)
	end

end # module Portfolio
