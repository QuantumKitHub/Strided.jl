# Methods based on map!
Base.copy!(dst::StridedView{<:Any, N}, src::StridedView{<:Any, N}) where {N} = map!(identity, dst, src)
Base.conj!(a::StridedView{<:Real}) = a
Base.conj!(a::StridedView) = map!(conj, a, a)
LinearAlgebra.adjoint!(dst::StridedView, src::StridedView) = copy!(dst, adjoint(src))
LinearAlgebra.transpose!(C::StridedView, A::StridedView) = copy!(C, transpose(A))
# Same as `copy!(dst, permutedims(src, p))`, but skips normalizing the strides of the
# permuted view, which the kernels don't need (see `_fusedims`).
function Base.permutedims!(
        dst::StridedView{<:Any, N}, src::StridedView{<:Any, N}, p
    ) where {N}
    _isperm(N, p) || _throw_invalidperm(N, p)
    newsize = ntuple(i -> @inbounds(size(src)[p[i]]), Val(N))
    newstrides = ntuple(i -> @inbounds(strides(src)[p[i]]), Val(N))
    return copy!(dst, unsafe_stridedview(src, newsize, newstrides))
end
Base.fill!(A::StridedView, val) = map!(Returns(val), A, A)
function Base.fill!(
        A::StridedView{<:Union{BigFloat, Complex{BigFloat}, BigInt, Complex{BigInt}}}, val
    )
    isempty(A) && return A
    _mapreduce_order!(Returns(val), nothing, nothing, (A,))
    return A
end

# This is a wrapper function intended to allow us to
# intercept "conj" and rewrite it in cases where the
# GPU compiler seemingly isn't compiling bare conj
# correctly (https://github.com/QuantumKitHub/Strided.jl/issues/63).
# It should be removed as soon as the underlying
# compilation problem is resolved. It uses the first
# argument to dispatch so that only AMD arrays are affected.
_get_op(A::StridedView) = A.op

function Base.mapreduce(f, op, A::StridedView; dims = :, kw...)
    return Base._mapreduce_dim(f, op, values(kw), A, dims)
end

function Base._mapreduce_dim(f, op, nt::NamedTuple{(:init,)}, A::StridedView, ::Colon)
    return _mapreduce(f, op, A, nt)
end
Base._mapreduce_dim(f, op, ::NamedTuple{()}, A::StridedView, ::Colon) = _mapreduce(f, op, A)

function Base._mapreduce_dim(f, op, nt::NamedTuple{(:init,)}, A::StridedView, dims)
    return Base.mapreducedim!(f, op, Base.reducedim_initarray(A, dims, nt.init), A)
end
function Base._mapreduce_dim(f, op, ::NamedTuple{()}, A::StridedView, dims)
    return Base.mapreducedim!(f, op, Base.reducedim_init(f, op, A, dims), A)
end

function Base.map(
        f::F, a1::StridedView{<:Any, N},
        A::Vararg{StridedView{<:Any, N}}
    ) where {F, N}
    T = Base.promote_op(f, eltype(a1), eltype.(A)...)
    return map!(f, similar(a1, T), a1, A...)
end

# Note that here and below we have to specialize on the `f` and `op` arguments.
# This is because the kernel always specializes, so if the callers don't
# we end up with a dynamic dispatch that has to box these variables, causing allocations
# and overhead

function Base.map!(
        f::F, b::StridedView{<:Any, N}, a1::StridedView{<:Any, N},
        A::Vararg{StridedView{<:Any, N}}
    ) where {F, N}
    dims = size(b)

    # Check dimensions
    size(a1) == dims || _throw_map_dimensionmismatch(dims, size(a1))
    for a in A
        size(a) == dims || _throw_map_dimensionmismatch(dims, size(a))
    end

    any(isequal(0), dims) && return b # don't do anything

    _mapreduce_order!(f, nothing, nothing, (b, a1, A...))

    return b
end

function _mapreduce(f::F, op::OP, A::StridedView{T}, nt = nothing) where {F, OP, T}
    if isempty(A)
        b = Base.mapreduce_empty(f, op, T)
        return nt === nothing ? b : op(b, nt.init)
    end

    dims = size(A)
    a = Base.mapreduce_first(f, op, first(A))
    a2 = nt === nothing ? a : op(a, nt.init)
    ndims(A) == 0 && return a2 # 0-dim scalar: single-element reduction is the result
    out = similar(A, typeof(a2), (1,))
    if nt === nothing
        _init_reduction!(out, f, op, a)
    else
        out[ParentIndex(1)] = nt.init
    end
    _mapreducedim!(f, op, nothing, dims, (sreshape(out, one.(dims)), A))
    return out[ParentIndex(1)]
end

function Base.mapreducedim!(
        f::F, op::OP, b::StridedView{<:Any, N},
        a1::StridedView{<:Any, N},
        A::Vararg{StridedView{<:Any, N}}
    ) where {F, OP, N}
    outdims = size(b)
    dims = map(max, outdims, map(max, map(size, (a1, A...))...))

    # Check dimensions
    Broadcast.check_broadcast_axes(map(Base.OneTo, dims), b, a1, A...)

    return _mapreducedim!(f, op, nothing, dims, (b, a1, A...))
end

function _mapreducedim!(
        f::F, op::OP, initop::I, dims::Dims, arrays::Tuple{Vararg{StridedView}}
    ) where {F, OP, I}
    if any(isequal(0), dims)
        if length(arrays[1]) != 0 && !isnothing(initop)
            map!(initop, arrays[1], arrays[1])
        end
    else
        arrays′ = promoteshape(dims, arrays...)
        _mapreduce_order!(f, op, initop, arrays′)
    end
    return arrays[1]
end

# Pipeline entry point. All arrays are expected to have the same size, with broadcast and
# reduction dimensions encoded as zero strides (see `promoteshape`).
@inline function _mapreduce_order!(
        f::F, op::OP, initop::I, arrays::Tuple{Vararg{StridedView}}
    ) where {F, OP, I}
    dims = size(arrays[1])
    len = prod(dims) # callers handle empty arrays
    # A single element needs no layout planning, regardless of the number of axes.
    len == 1 && return _mapreduce_scalar!(f, op, initop, arrays, map(offset, arrays))
    if len <= MAXNAIVELENGTH
        plan = _small_plan(dims, map(strides, arrays))
        return _execute_small!(f, op, initop, plan, map(_operand, arrays), map(offset, arrays))
    end
    plan = _blocked_plan(dims, map(strides, arrays), map(_elsize, arrays))
    return _execute_blocked!(f, op, initop, plan, map(_operand, arrays), map(offset, arrays))
end

# A plain parent uses linear indices. A lazy view interprets the same index
# through its element operation, including any reinterpretation on load/store.
_operand(a::StridedView) = a.op === identity && eltype(a) === eltype(parent(a)) ? parent(a) : a
_parentindex(::DenseArray, i) = i
_parentindex(::StridedView, i) = ParentIndex(i)

@inline function _execute_small!(f::F, op::O, initop::I, plan, arrays, offsets) where {F, O, I}
    indices = map(i -> i + 1, offsets)
    initop === nothing || _initloops!(initop, first(arrays), plan.dims, map(first, plan.steps), first(indices))
    return _kernelloops!(f, op, arrays, plan.dims, plan.steps, indices)
end

# Single-element fast path: bypass the kernel
function _mapreduce_scalar!(f::F, op::OP, initop::I, arrays, offsets) where {F, OP, I}
    out = arrays[1]
    iout = _parentindex(out, first(offsets) + 1)
    v = f(map((a, i) -> a[_parentindex(a, i + 1)], tail(arrays), tail(offsets))...)
    if op === nothing
        out[iout] = v
    else
        o = initop === nothing ? out[iout] : initop(out[iout])
        out[iout] = op(o, v)
    end
    return nothing
end

const MINTHREADLENGTH = 1 << 15 # minimal length before any kind of threading is applied
function _execute_blocked!(f::F, op::O, initop::I, plan, arrays, offsets) where {F, O, I}
    dims, steps = plan.dims, plan.steps
    indices = map((i, shift) -> i + shift + 1, offsets, plan.shifts)
    nt = get_num_threads()
    if nt == 1 || prod(dims) <= MINTHREADLENGTH
        return _blockloops!(f, op, initop, arrays, dims, plan.blocks, steps, indices, true, (), steps)
    end

    costs = map(s -> _stridecost(s...), steps)
    if op !== nothing && _length(dims, map(first, steps)) == 1 # complete reduction
        out = first(arrays)
        T = eltype(out)
        spacing = isbitstype(T) ? max(1, div(64, sizeof(T))) : 1
        threadedout = similar(out, spacing * nt)
        iout = _parentindex(out, first(indices))
        a = out[iout]
        initop === nothing || (a = initop(a))
        _init_reduction!(threadedout, f, op, a)
        partials = (threadedout, tail(arrays)...)
        _mapreduce_threaded!(f, op, nothing, plan, costs, partials, dims, (1, tail(indices)...), nt, spacing)
        for i in 1:nt
            a = op(a, threadedout[(i - 1) * spacing + 1])
        end
        out[iout] = a
    else
        # Never split a reduction axis across tasks writing the same output.
        costs = costs .* .!(iszero.(map(first, steps)))
        _mapreduce_threaded!(f, op, initop, plan, costs, arrays, dims, indices, nt, 0)
    end
    return nothing
end

_init_reduction!(out, f, op::Union{typeof(+), typeof(Base.add_sum)}, a) = fill!(out, zero(a))
_init_reduction!(out, f, op::Union{typeof(*), typeof(Base.mul_prod)}, a) = fill!(out, one(a))
_init_reduction!(out, f, op::typeof(min), a) = fill!(out, a)
_init_reduction!(out, f, op::typeof(max), a) = fill!(out, a)
_init_reduction!(out, f, op::typeof(&), a) = fill!(out, true)
_init_reduction!(out, f, op::typeof(|), a) = fill!(out, false)
function _init_reduction!(out, f, op, a)
    return op(a, a) == a ? fill!(out, a) : _throw_unknown_neutral_element(op)
end

# Tasks share the plan. Split the iteration range and advance only the starting
# indices. For complete reductions, spacing separates adjacent partial results.
function _mapreduce_threaded!(
        f::F, op::O, initop::I, plan, costs, arrays, dims, indices, nt, spacing
    ) where {F, O, I}
    work = (dims .- 1) .* costs
    i = _lastargmax(work)
    if nt == 1 || prod(dims) <= MINTHREADLENGTH || iszero(work[i])
        return _blockloops!(f, op, initop, arrays, dims, plan.blocks, plan.steps, indices, true, (), plan.steps)
    end
    half = dims[i] >> 1
    left = nt >> 1
    t = Threads.@spawn _mapreduce_threaded!(
        f, op, initop, plan, costs, arrays, setindex(dims, half, i), indices, left, spacing
    )
    next = indices .+ half .* plan.steps[i]
    next = setindex(next, first(next) + left * spacing, 1)
    _mapreduce_threaded!(f, op, initop, plan, costs, arrays, setindex(dims, dims[i] - half, i), next, nt - left, spacing)
    wait(t)
    return nothing
end

# `init`: whether the entries of `A1` in this block are visited for the first time
@inline function _blockloops!(
        f::F, op::OP, initop::IOP, arrays, ::Tuple{}, ::Tuple{}, ::Tuple{}, I, init::Bool,
        bdims, Sall
    ) where {F, OP, IOP}
    if initop !== nothing && init
        _initloops!(initop, arrays[1], bdims, map(first, Sall), I[1])
    end
    _kernelloops!(f, op, arrays, bdims, Sall, I)
    return nothing
end
@inline function _blockloops!(
        f::F, op::OP, initop::IOP, arrays, dims::Tuple, blocks::Tuple, S::Tuple, I,
        init::Bool, bdims, Sall
    ) where {F, OP, IOP}
    d, b, s = last(dims), last(blocks), last(S)
    J = 1
    while J <= d
        bd = min(b, d - J + 1)
        _blockloops!(
            f, op, initop, arrays, Base.front(dims), Base.front(blocks), Base.front(S), I, init,
            (bd, bdims...), Sall
        )
        init &= !iszero(first(s))
        I = map((i, si) -> i + bd * si, I, s)
        J += b
    end
    return nothing
end

# calls `inner!` for the first dimension
@inline _loops!(inner!::G, dims::Tuple{Int}, S::Tuple{Any}, I) where {G} = inner!(dims[1], S[1], I)
# Only the innermost MAX_INLINED_LOOPS loops are inlined into a single function. Inlining the
# whole nest makes compile time explode for high-order arrays (it hangs in LLVM on Julia 1.10).
const MAX_INLINED_LOOPS = 6
@inline function _loops!(inner!::G, dims::Tuple, S::Tuple, I) where {G}
    return _loops!(inner!, dims, S, I, Val(length(dims) > MAX_INLINED_LOOPS))
end
@inline _loops!(inner!::G, dims::Tuple, S::Tuple, I, ::Val{false}) where {G} =
    _loopsouter!(inner!, dims, S, I)
@noinline _loops!(inner!::G, dims::Tuple, S::Tuple, I, ::Val{true}) where {G} =
    _loopsouter!(inner!, dims, S, I)
# The loops test at the end, so that a dimension of size 1 costs only a comparison. Fusing
# dimensions leaves such dimensions anywhere in the loop nest. All sizes are at least 1.
@inline function _loopsouter!(inner!::G, dims::Tuple, S::Tuple, I) where {G}
    s = last(S)
    n = last(dims)
    while true
        _loops!(inner!, Base.front(dims), Base.front(S), I)
        n -= 1
        n == 0 && break
        I = map(+, I, s)
    end
    return nothing
end

# unit-stride inner loops are vectorized, which pays off from about this length
const MIN_UNIT_LENGTH = 4

@inline function _kernelloops!(f::F, op::OP, arrays, dims, S, I) where {F, OP}
    # decide on unit strides once, rather than for every inner loop
    if first(dims) >= MIN_UNIT_LENGTH && all(isone, first(S))
        if op === nothing
            _loops!(@inline((n, s, I) -> _innermap!(f, arrays, n, Val(1), I)), dims, S, I)
        else
            _loops!(@inline((n, s, I) -> _innerreduce!(f, op, arrays, n, Val(1), I)), dims, S, I)
        end
    elseif op === nothing
        _loops!(@inline((n, s, I) -> _innermap!(f, arrays, n, s, I)), dims, S, I)
    else
        _loops!(@inline((n, s, I) -> _innerreduce!(f, op, arrays, n, s, I)), dims, S, I)
    end
    return nothing
end

@inline _stepoffsets(I, s) = map(+, I, s)
@inline _stepoffsets(I, ::Val{1}) = map(i -> i + 1, I)
@inline _apply_f(f::F, arrays, I) where {F} = f(map((a, i) -> @inbounds(a[_parentindex(a, i)]), arrays, I)...)

@inline function _innermap!(f::F, arrays, n::Int, s, I) where {F}
    A1, As = arrays[1], tail(arrays)
    @simd for _ in Base.OneTo(n)
        @inbounds A1[_parentindex(A1, I[1])] = _apply_f(f, As, tail(I))
        I = _stepoffsets(I, s)
    end
    return nothing
end
# iterations are assumed to be independent: inputs that share memory with the output, other
# than at the same indices, give undefined results
@inline function _innermap!(f::F, arrays, n::Int, s::Val{1}, I) where {F}
    A1, As = arrays[1], tail(arrays)
    @simd ivdep for _ in Base.OneTo(n)
        @inbounds A1[_parentindex(A1, I[1])] = _apply_f(f, As, tail(I))
        I = _stepoffsets(I, s)
    end
    return nothing
end

@inline function _innerreduce!(f::F, op::OP, arrays, n::Int, s, I) where {F, OP}
    A1, As = arrays[1], tail(arrays)
    i1, Is, ss = I[1], tail(I), tail(s)
    if iszero(s[1]) # accumulate in a register
        a = @inbounds A1[_parentindex(A1, i1)]
        if all(isone, ss)
            @simd for _ in Base.OneTo(n)
                a = op(a, _apply_f(f, As, Is))
                Is = _stepoffsets(Is, Val(1))
            end
        else
            @simd for _ in Base.OneTo(n)
                a = op(a, _apply_f(f, As, Is))
                Is = _stepoffsets(Is, ss)
            end
        end
        @inbounds A1[_parentindex(A1, i1)] = a
    else
        _innerupdate!(f, op, arrays, n, s, I)
    end
    return nothing
end
@inline _innerreduce!(f::F, op::OP, arrays, n::Int, s::Val{1}, I) where {F, OP} =
    _innerupdate!(f, op, arrays, n, s, I)
@inline function _innerupdate!(f::F, op::OP, arrays, n::Int, s, I) where {F, OP}
    A1, As = arrays[1], tail(arrays)
    @simd for _ in Base.OneTo(n)
        i = _parentindex(A1, I[1])
        @inbounds A1[i] = op(A1[i], _apply_f(f, As, tail(I)))
        I = _stepoffsets(I, s)
    end
    return nothing
end
@inline function _innerupdate!(f::F, op::OP, arrays, n::Int, s::Val{1}, I) where {F, OP}
    A1, As = arrays[1], tail(arrays)
    @simd ivdep for _ in Base.OneTo(n)
        i = _parentindex(A1, I[1])
        @inbounds A1[i] = op(A1[i], _apply_f(f, As, tail(I)))
        I = _stepoffsets(I, s)
    end
    return nothing
end

# applies `initop` once to every entry of `A1`
@inline function _initloops!(initop::IOP, A1, dims, s1, i1::Int) where {IOP}
    dims′ = map((d, s) -> ifelse(iszero(s), 1, d), dims, s1)
    _loops!(@inline((n, s, I) -> _innerinit!(initop, A1, n, s[1], I[1])), dims′, map(tuple, s1), (i1,))
    return nothing
end
@inline function _innerinit!(initop::IOP, A1, n::Int, s::Int, i::Int) where {IOP}
    @simd for _ in Base.OneTo(n)
        index = _parentindex(A1, i)
        @inbounds A1[index] = initop(A1[index])
        i += s
    end
    return nothing
end

function _length(dims::Tuple, strides::Tuple)
    return ifelse(iszero(strides[1]), 1, dims[1]) *
        _length(Base.tail(dims), Base.tail(strides))
end
_length(dims::Tuple{}, strides::Tuple{}) = 1
function _maxlength(dims::Tuple, strides::Tuple{Vararg{Tuple}})
    return maximum(broadcast(_length, (dims,), strides))
end

function _lastargmax(t::Tuple)
    i = 1
    for j in 2:length(t)
        @inbounds if t[j] >= t[i]
            i = j
        end
    end
    return i
end
