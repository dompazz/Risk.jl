module Portfolio


	export BaseHoldingType, HoldingType, pricer, @inherit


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


	abstract type HoldingType end

	struct BaseHoldingType <: HoldingType
		Type
		ID::Int64
		MutableFields::Dict{Symbol, Any}
	end

	function pricer(state, holding::BaseHoldingType)
		throw(ErrorException("Base Holding Type cannot be priced, create an extension and new pricer function"))
	end

end # module Portfolio
