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