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
	inherit(name::Symbol, base::Symbol, abType::Symbol, fields::Vector)

Create a new struct type that inherits fields from a base type and adds additional fields.

# Arguments
- `name::Symbol`: The name of the new struct type to be created
- `base::Symbol`: The name of the base type from which to inherit fields
- `abType::Symbol`: The abstract type that the new struct will be a subtype of
- `fields::Vector`: A vector of mappings `("field_name" => field_type)` specifying additional fields to add

# Returns
- The newly created struct type

# Description
This function dynamically generates a new struct type by:
1. Extracting all field names and types from the specified base type
2. Combining the base type's fields with the user-specified additional fields
3. Creating a new struct that is a subtype of the specified abstract type
4. Evaluating and returning the new struct type

# Example
```julia
MyHolding = inherit(:MyState, :BaseState, :State, ["x"=>Float64, "y"=>Int64])
```
"""

	function inherit(name::Symbol, base::Symbol, abType::Symbol, fields::Vector; mod=Main)
		# caller = Base.@caller_module
		base_type = Core.eval(mod, base)
		base_fieldnames = fieldnames(base_type)
		base_types = [t for t in base_type.types]
		base_fields = [:($f::$T) for (f, T) in zip(base_fieldnames, base_types)]
		user_fields = [:( $(Symbol(k))::$T ) for (k, T) in fields]

		res = :(struct $name <: $abType end)
		push!(res.args[end].args, base_fields...)
		push!(res.args[end].args, user_fields...)
		return Core.eval(mod, res)
	end

"""
    @kwconstructor T

Generate a keyword constructor for struct `T`.
All fields become keyword arguments, defaulting to `zero(T)` if available,
otherwise `missing`.

TIP: Override Base.convert(::Type{T}, ::Missing) to change the default for missing values.
	Override Base.zero(::Type{T}) to change the default for zero values.
# Example
```julia
@kwconstructor MyState
```
"""
macro kwconstructor(name)
    # `name` is a Symbol passed by the user
    T = Core.eval(Main, name)
    fnames = fieldnames(T)
    ftypes = T.types

    syms = [Symbol(f) for f in fnames]

    defaults = [
        :( try zero($ft) catch; missing end )
        for ft in ftypes
    ]

    kwargs = [Expr(:kw, s, d) for (s, d) in zip(syms, defaults)]

    return quote
        function $(esc(name))(; $(kwargs...))
            $(esc(name))($(syms...))
        end
    end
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

"""
    structs2DataFrame(structs::Vector)

Convert a vector of structs to a DataFrame.

# Arguments
- `structs::Vector`: A vector of struct instances. All structs in the vector should have the same type and field structure.

# Returns
- `DataFrame`: A DataFrame where each column corresponds to a field from the input structs, and each row represents one struct instance. Returns an empty DataFrame if the input vector is empty.

# Description
This function extracts the property names from the first struct in the vector and uses them as column names for the resulting DataFrame. Each property's values across all structs become the corresponding column data.

# Requirements
- All structs in the input vector must have the same type and field structure
- The input vector can be empty (returns empty DataFrame)
- All field types must be compatible with DataFrame columns

# Example
```julia
struct Person
    name::String
    age::Int64
    salary::Float64
end

people = [
    Person("Alice", 30, 50000.0),
    Person("Bob", 25, 45000.0),
    Person("Carol", 35, 60000.0)
]

df = structs2DataFrame(people)
# Results in a 3×3 DataFrame:
# │ Row │ name   │ age │ salary  │
# │     │ String │ Int │ Float64 │
# ├─────┼────────┼─────┼─────────┤
# │ 1   │ Alice  │ 30  │ 50000.0 │
# │ 2   │ Bob    │ 25  │ 45000.0 │
# │ 3   │ Carol  │ 35  │ 60000.0 │

# Empty vector returns empty DataFrame
empty_df = structs2DataFrame(Person[])  # Returns DataFrame()
```
"""
function structs2DataFrame(structs::Vector)
	if isempty(structs)
		return DataFrame()
	end
	
	props = propertynames(structs[1])
	types = fieldtypes(typeof(structs[1]))
	columns = NamedTuple{props}(tuple([Vector{T}(undef, length(structs)) for T in types]...))
	
	# Fill using broadcasting for better performance
	Threads.@threads for i in 1:length(props)
		@inbounds columns[i] .= getproperty.(structs, props[i])
	end
	
	return DataFrame(columns)
end