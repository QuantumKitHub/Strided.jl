module Strided

import Base: parent, size, strides, tail, setindex
using Base: @propagate_inbounds, RangeIndex, Dims
const SliceIndex = Union{RangeIndex, Colon}

using LinearAlgebra

using TupleTools
# using TupleTools: StaticLength

using StridedViews
using StridedViews: offset, ParentIndex, unsafe_stridedview
# permutation check and its error, shared with `permutedims(::StridedView, p)`
using StridedViews: _isperm, _throw_invalidperm

# re-export?
export StridedView, @strided, sreshape, sview, isstrided

const _NTHREADS = Ref(1)
get_num_threads() = _NTHREADS[]

function set_num_threads(n::Int)
    N = Base.Threads.nthreads()
    if n > N
        n = N
        _set_num_threads_warn(n)
    end
    return _NTHREADS[] = n
end
@noinline function _set_num_threads_warn(n)
    return @warn "Maximal number of threads limited by number of Julia threads,
            setting number of threads equal to Threads.nthreads() = $n"
end

enable_threads() = set_num_threads(Base.Threads.nthreads())
disable_threads() = set_num_threads(1)

const _use_threaded_mul = Ref(false)
use_threaded_mul() = _use_threaded_mul[]

function disable_threaded_mul()
    _use_threaded_mul[] = false
    return
end

function enable_threaded_mul()
    _use_threaded_mul[] = true
    return
end

function __init__()
    return set_num_threads(Base.Threads.nthreads())
end

# Errors are thrown from `@noinline` functions, so that building the exception and its
# message does not end up in the code of the (often inlined) callers. Messages start with a
# lowercase letter, as in Base, and say which sizes did not match; messages with
# interpolation are `LazyString`s, so that they are only built when they are shown.
# The check and error for permutations are those of StridedViews.jl (`_isperm` and
# `_throw_invalidperm`).
@noinline function _throw_map_dimensionmismatch(dstsize::Dims, srcsize::Dims)
    throw(DimensionMismatch(lazy"dimensions must match: destination has size $dstsize, source has size $srcsize"))
end
@noinline function _throw_broadcast_dimensionmismatch(dstsize::Dims, srcsize::Dims)
    throw(DimensionMismatch(lazy"array of size $srcsize can not be broadcast to destination of size $dstsize"))
end
@noinline function _throw_mul_dimensionmismatch(szC::Dims, szA::Dims, szB::Dims)
    throw(DimensionMismatch(lazy"incompatible sizes for `mul!(C, A, B)`: C has size $szC, A has size $szA, B has size $szB"))
end
@noinline function _throw_unknown_neutral_element(op)
    throw(ArgumentError(lazy"cannot determine a neutral element for the reduction operation `$op`"))
end

include("linalg.jl")
include("mapreduce.jl")
include("broadcast.jl")
include("macros.jl")
include("convert.jl")

include("precompile.jl")

end
