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
@enum StateType InitialState=0 FwdState=1 HistoricState=2

import Base.convert
Base.convert(::Type{StateType}, ::Missing) = FwdState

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

struct States
    _states::AbstractArray{State}
    idxInitialState::Union{Int64,Missing}
    idxFwdStates::AbstractArray{Int64,1}
    idxHistoricStates::AbstractArray{Int64,1}
end

function States(states::AbstractArray{T,1}) where T <: State
    n = size(states,1)
    initState = missing
    fwdStates = Vector{Int}()
    histStates = Vector{Int}()

    for i in 1:n
        s = states[i]
        if s.stateType == InitialState
            if !ismissing(initState)
                throw(ErrorException("Cannot have more than 1 Initial State: indexes($initState, $i)"))
            else
                initState = i 
            end
        elseif s.stateType == HistoricState
            push!(histStates,i)
        elseif s.stateType == FwdState
            push!(fwdStates,i)
        else
            throw(ErrorException("Unsupported StateType encountered: $s.stateType at index $i"))
        end
    end
    States(states,initState,fwdStates,histStates)
end

function getInitialState(states::States)
    if ismissing(states.idxInitialState)
        throw(ErrorException("No Initial State found"))
    end
    return @view states._states[states.idxInitialState]
end

function getFwdStates(states::States)
    if isempty(states.idxFwdStates)
        throw(ErrorException("No Forward States found"))
    end
    return @view states._states[states.idxFwdStates]
end

function getHistoricStates(states::States)
    if isempty(states.idxHistoricStates)
        throw(ErrorException("No Historic States found"))
    end
    return @view states._states[states.idxHistoricStates]
end

function getFwdStateWithHistory(states::States, fwdI::Int)
    idx = Int[]
    push!(idx,states.idxHistoricStates...)
    if !(ismissing(states.idxInitialState))
        push!(idx,states.idxInitialState)
    end
    push!(idx,states.idxFwdStates[fwdI])
    
    @view states._states[idx]
end