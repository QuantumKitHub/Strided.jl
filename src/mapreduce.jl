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

    _checkoverlap((b, a1, A...))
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
        _checkoverlap(arrays′)
        _mapreduce_order!(f, op, initop, arrays′)
    end
    return arrays[1]
end

# Fuse dimensions if possible: merge a dimension into the preceding one when the two are contiguous in *every* array.
# Returns the new sizes and strides.
# The stride of a size 1 dimension does not affect the iteration, so size 1 dimensions always merge into the preceding dimension, and their strides are never used.
_fusedims(dims::Tuple{}, allstrides::Tuple) = dims, allstrides
@inline function _fusedims(dims::NTuple{N, Int}, allstrides::Tuple) where {N}
    merges = (
        false,
        _mergeflags(tail(dims), map(tail, allstrides), dims[1] > 1, dims[1], map(first, allstrides))...,
    )
    fdims = first(_fusescan(dims, merges))
    fstrides = map(s -> setindex(s, _leadingstride(dims, s, s[1]), 1), allstrides)
    return fdims, fstrides
end
# `seen`: whether a dimension of size > 1 precedes; `d` and `ps`: size and strides of the last one
_mergeflags(::Tuple{}, ::Tuple, seen::Bool, d::Int, ps::Tuple) = ()
@inline function _mergeflags(dims::Tuple, allstrides::Tuple, seen::Bool, d::Int, ps::Tuple)
    di = dims[1]
    si = map(first, allstrides)
    single = di == 1
    m = single | !seen | _allcontiguous(si, d, ps)
    rest = _mergeflags(
        tail(dims), map(tail, allstrides), seen | !single, ifelse(single, d, di),
        map((p, s) -> ifelse(single, p, s), ps, si)
    )
    return (m, rest...)
end
_allcontiguous(::Tuple{}, d::Int, ::Tuple{}) = true
@inline function _allcontiguous(s::Tuple, d::Int, ps::Tuple)
    return (s[1] == d * ps[1]) & _allcontiguous(tail(s), d, tail(ps))
end
_fusescan(::Tuple{}, ::Tuple{}) = ((), 1)
@inline function _fusescan(dims::Tuple, merges::Tuple)
    rest, carry = _fusescan(tail(dims), tail(merges))
    d = dims[1] * carry
    return (ifelse(merges[1], 1, d), rest...), ifelse(merges[1], d, 1)
end
# stride of the first dimension of size > 1, or `s1` if there is none
_leadingstride(::Tuple{}, ::Tuple{}, s1::Int) = s1
@inline function _leadingstride(dims::Tuple, strides::Tuple, s1::Int)
    return ifelse(dims[1] > 1, strides[1], _leadingstride(tail(dims), tail(strides), s1))
end

# Fusing only changes sizes, so surviving dimensions retain their importance
# order. The second permutation only moves singleton dimensions to the back.
function order_and_fuse_dims(dims::Dims, allstrides::Tuple)
    stride_orders = map(indexorder, allstrides)
    loop_order = TupleTools.sortperm(_importance(dims, stride_orders); rev = true)
    ordered_dims = TupleTools.getindices(dims, loop_order)
    ordered_strides = map(s -> TupleTools.getindices(s, loop_order), allstrides)

    fused_dims, fused_strides = _fusedims(ordered_dims, ordered_strides)
    active_order = TupleTools.sortperm(map(d -> Int(d > 1), fused_dims); rev = true)
    return TupleTools.getindices(fused_dims, active_order),
        map(s -> TupleTools.getindices(s, active_order), fused_strides)
end
function order_and_fuse_dims(arrays::Tuple{Vararg{StridedView}})
    dims, allstrides = order_and_fuse_dims(size(arrays[1]), map(strides, arrays))
    return map((a, s) -> unsafe_stridedview(a, dims, s), arrays, allstrides)
end

@inline function _flipnegative(arrays::Tuple{StridedView{<:Any, N}, Vararg{StridedView{<:Any, N}}}) where {N}
    dims = size(arrays[1])
    allstrides = map(strides, arrays)
    flips = ntuple(i -> _firstnonzero(map(s -> @inbounds(s[i]), allstrides)) < 0, Val(N))
    any(flips) || return arrays
    flipped = map(arrays, allstrides) do a, s
        flippedstrides = map((f, si) -> ifelse(f, -si, si), flips, s)
        shift = sum(map((f, d, si) -> ifelse(f, (d - 1) * si, 0), flips, dims, s))
        return unsafe_stridedview(a, dims, flippedstrides, offset(a) + shift)
    end
    return order_and_fuse_dims(flipped)
end
_firstnonzero(::Tuple{}) = 0
_firstnonzero(s::Tuple) = iszero(s[1]) ? _firstnonzero(tail(s)) : s[1]

# Each stride rank gets enough bits to hold all array votes without carries.
# The output array gets two votes; each input gets one.
function _importance(dims::NTuple{N, Int}, stride_orders::NTuple{M, NTuple{N, Int}}) where {N, M}
    bits_per_rank = 8 * sizeof(Int) - leading_zeros(M + 1) # ceil(Int, log2(M + 2))
    importance = 2 .* (1 .<< (bits_per_rank .* (N .- stride_orders[1])))
    for k in 2:M
        importance = importance .+ (1 .<< (bits_per_rank .* (N .- stride_orders[k])))
    end
    return importance .* (dims .> 1)
end

# Per-dimension cost: twice the smallest nonzero absolute stride, or 1 if all strides are zero.
_computecosts(strides) = map(s -> ifelse(s == typemax(Int), 1, s << 1), map(_minabsstride, strides...))
_minabsstride(s::Int...) = minimum(x -> ifelse(iszero(x), typemax(Int), abs(x)), s)

# Inputs with at most this many elements skip the blocking and the threading: at these sizes
# everything is cache resident, and the fixed cost of planning outweighs what it saves.
const MAXNAIVELENGTH = 1 << 12

# Check if traversal is "dense": smallest stride goes first, ignoring size 1 and reduction dimensinos.
@inline function _smallestfirst(dims::Dims, strides::Dims)
    s1 = abs(strides[1])
    iszero(s1) && return false
    for i in 2:length(dims)
        si = abs(strides[i])
        (dims[i] > 1 && !iszero(si) && si < s1) && return false
    end
    return true
end

# Throws if an input shares memory with the output `arrays[1]`, other than at the same indices.
# The result would then depend on the order of the loops, which is not defined.
@inline function _checkoverlap(arrays)
    A1 = arrays[1]
    if any(map(A -> _overlaps(A1, A), tail(arrays)))
        _throw_overlap()
    end
    return nothing
end
function _overlaps(A1::StridedView, A::StridedView)
    if parent(A1) !== parent(A)
        # offsets cannot be compared; callers have returned for empty arrays
        return Base.mightalias(parent(A1), parent(A))
    elseif offset(A1) == offset(A) && strides(A1) == strides(A)
        return false
    else
        lo1, hi1 = _offsetrange(A1)
        lo, hi = _offsetrange(A)
        return lo <= hi1 && lo1 <= hi
    end
end
function _offsetrange(A::StridedView)
    steps = map((d, s) -> (d - 1) * s, size(A), strides(A))
    return offset(A) + sum(min.(steps, 0); init = 0), offset(A) + sum(max.(steps, 0); init = 0)
end

# Pipeline entry point. All arrays are expected to have the same size, with broadcast and
# reduction dimensions encoded as zero strides (see `promoteshape`), and not to overlap (see
# `_checkoverlap`).
@inline function _mapreduce_order!(
        f::F, op::OP, initop::I, arrays::Tuple{Vararg{StridedView}}
    ) where {F, OP, I}
    dims = size(arrays[1])
    len = prod(dims) # callers handle empty arrays
    # A single element needs no layout planning, regardless of the number of axes.
    len == 1 && return _mapreduce_scalar!(f, op, initop, arrays)
    if len <= MAXNAIVELENGTH
        fdims, fstrides = _fusedims(dims, map(strides, arrays))
        fused = if any(s -> _smallestfirst(fdims, s), fstrides)
            map((a, s) -> unsafe_stridedview(a, fdims, s), arrays, fstrides)
        else
            order_and_fuse_dims(arrays)
        end
        # a single call site, so that the inlined kernel is not duplicated
        return _mapreduce_kernel!(f, op, initop, nothing, fused)
    end
    return _mapreduce_block!(f, op, initop, order_and_fuse_dims(arrays))
end

# Single-element fast path: bypass the kernel
function _mapreduce_scalar!(f::F, op::OP, initop::I, arrays) where {F, OP, I}
    out = arrays[1]
    iout = ParentIndex(offset(out) + 1)
    v = f(map(a -> a[ParentIndex(offset(a) + 1)], Base.tail(arrays))...)
    if op === nothing
        out[iout] = v
    else
        o = initop === nothing ? out[iout] : initop(out[iout])
        out[iout] = op(o, v)
    end
    return nothing
end

const MINTHREADLENGTH = 1 << 15 # minimal length before any kind of threading is applied
function _mapreduce_block!(f::F, op::OP, initop::I, arrays) where {F, OP, I}
    arrays = _flipnegative(arrays)
    dims = size(arrays[1])
    allstrides = map(strides, arrays)
    costs = _computecosts(allstrides)
    bytestrides = map((array, stride) -> sizeof(eltype(array)) .* abs.(stride), arrays, allstrides)
    memoryregion = totalmemoryregion(dims, bytestrides)
    # No blocking if the footprint fits or no cache lines are reused.
    if memoryregion <= BLOCKMEMORYSIZE || !_needsblocking(dims, bytestrides, BLOCKMEMORYSIZE)
        blocks = dims # a single block; `nothing` would compile a second kernel
    else
        strideorders = map(indexorder, allstrides)
        blocks = _computeblocks(dims, costs, bytestrides, strideorders, BLOCKMEMORYSIZE, memoryregion)
    end

    if get_num_threads() == 1 || prod(dims) <= MINTHREADLENGTH
        _mapreduce_kernel!(f, op, initop, blocks, arrays)
    elseif op !== nothing && _length(dims, allstrides[1]) == 1 # complete reduction
        out = arrays[1]
        T = eltype(out)
        spacing = isbitstype(T) ? max(1, div(64, sizeof(T))) : 1 # to avoid false sharing
        threadedout = similar(out, spacing * get_num_threads())
        iout = ParentIndex(offset(out) + 1)
        a = out[iout]
        if initop !== nothing
            a = initop(a)
        end
        _init_reduction!(threadedout, f, op, a)

        # all strides of the output are zero, so the partial results only differ by offset
        newarrays = (unsafe_stridedview(threadedout, dims, allstrides[1]), Base.tail(arrays)...)
        _mapreduce_threaded!(
            f, op, nothing, blocks, costs, newarrays, get_num_threads(), spacing, 1
        )

        for i in 1:get_num_threads()
            a = op(a, threadedout[(i - 1) * spacing + 1])
        end
        out[iout] = a
    else
        costs = costs .* .!(iszero.(allstrides[1]))
        # make cost of dimensions with zero stride in output array (reduction dimensions),
        # so that they are not divided in threading (which would lead to race conditions)

        _mapreduce_threaded!(
            f, op, initop, blocks, costs, arrays, get_num_threads(), 0, 1
        )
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

# nthreads: number of threads spacing: extra addition to offset of array 1, to account for
# reduction
function _mapreduce_threaded!(
        f::F, op::OP, initop::I, blocks, costs, arrays, nthreads, spacing, taskindex
    ) where {F, OP, I}
    dims = size(arrays[1])
    if nthreads == 1 || prod(dims) <= MINTHREADLENGTH
        return _mapreduce_kernel!(f, op, initop, blocks, _shiftoutput(arrays, spacing, taskindex))
    end
    # may cut through a block, so that unblocked plans can be split too
    work = (dims .- 1) .* costs
    i = _lastargmax(work)
    # only partial reductions, once all output dimensions are split to size 1
    iszero(work[i]) && return _mapreduce_kernel!(f, op, initop, blocks, _shiftoutput(arrays, spacing, taskindex))
    di = dims[i]
    ndi = di >> 1
    nnthreads = nthreads >> 1
    arrays1 = map(a -> unsafe_stridedview(a, setindex(size(a), ndi, i), strides(a)), arrays)
    t = Threads.@spawn _mapreduce_threaded!(
        f, op, initop, blocks, costs, arrays1, nnthreads, spacing, taskindex
    )
    arrays2 = map(arrays) do a
        return unsafe_stridedview(
            a, setindex(size(a), di - ndi, i), strides(a), offset(a) + ndi * stride(a, i)
        )
    end
    _mapreduce_threaded!(
        f, op, initop, blocks, costs, arrays2, nthreads - nnthreads, spacing,
        taskindex + nnthreads
    )
    wait(t)
    return nothing
end

@inline function _shiftoutput(arrays, spacing, taskindex)
    iszero(spacing) && return arrays
    out = arrays[1]
    shifted = unsafe_stridedview(out, size(out), strides(out), offset(out) + spacing * (taskindex - 1))
    return (shifted, Base.tail(arrays)...)
end

# Kernel: `A1 = f(A2, ...)` or `A1 = op(A1, f(A2, ...))`, with nested loops built by inlined
# recursion over the dimensions. `I`: parent index per array; `S`: strides per dimension.
# Only the unblocked kernel is inlined.
@inline function _mapreduce_kernel!(
        f::F, op::OP, initop::IOP, ::Nothing, arrays::Tuple{StridedView, Vararg{StridedView}}
    ) where {F, OP, IOP}
    dims = size(arrays[1])
    S = _stridesperdim(arrays)
    I = map(a -> offset(a) + 1, arrays)
    initop === nothing || _initloops!(initop, arrays[1], dims, map(first, S), I[1])
    _kernelloops!(f, op, arrays, dims, S, I)
    return nothing
end
function _mapreduce_kernel!(
        f::F, op::OP, initop::IOP, blocks::Dims, arrays::Tuple{StridedView, Vararg{StridedView}}
    ) where {F, OP, IOP}
    dims = size(arrays[1])
    S = _stridesperdim(arrays)
    I = map(a -> offset(a) + 1, arrays)
    _blockloops!(f, op, initop, arrays, dims, blocks, S, I, true, (), S)
    return nothing
end

@inline function _stridesperdim(
        arrays::Tuple{StridedView{<:Any, N}, Vararg{StridedView{<:Any, N}}}
    ) where {N}
    allstrides = map(strides, arrays)
    return ntuple(d -> map(s -> @inbounds(s[d]), allstrides), Val(N))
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
# The loops test at the end, so that a dimension of size 1 costs only a comparison. Fusing
# dimensions leaves such dimensions anywhere in the loop nest. All sizes are at least 1.
@inline function _loops!(inner!::G, dims::Tuple, S::Tuple, I) where {G}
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
@inline _apply_f(f::F, arrays, I) where {F} = f(map((a, i) -> @inbounds(a[ParentIndex(i)]), arrays, I)...)

@inline function _innermap!(f::F, arrays, n::Int, s, I) where {F}
    A1, As = arrays[1], tail(arrays)
    @simd for _ in Base.OneTo(n)
        @inbounds A1[ParentIndex(I[1])] = _apply_f(f, As, tail(I))
        I = _stepoffsets(I, s)
    end
    return nothing
end
# iterations are independent, since the arrays do not overlap (see `_checkoverlap`)
@inline function _innermap!(f::F, arrays, n::Int, s::Val{1}, I) where {F}
    A1, As = arrays[1], tail(arrays)
    @simd ivdep for _ in Base.OneTo(n)
        @inbounds A1[ParentIndex(I[1])] = _apply_f(f, As, tail(I))
        I = _stepoffsets(I, s)
    end
    return nothing
end

@inline function _innerreduce!(f::F, op::OP, arrays, n::Int, s, I) where {F, OP}
    A1, As = arrays[1], tail(arrays)
    i1, Is, ss = I[1], tail(I), tail(s)
    if iszero(s[1]) # accumulate in a register
        a = @inbounds A1[ParentIndex(i1)]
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
        @inbounds A1[ParentIndex(i1)] = a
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
        @inbounds A1[ParentIndex(I[1])] = op(A1[ParentIndex(I[1])], _apply_f(f, As, tail(I)))
        I = _stepoffsets(I, s)
    end
    return nothing
end
@inline function _innerupdate!(f::F, op::OP, arrays, n::Int, s::Val{1}, I) where {F, OP}
    A1, As = arrays[1], tail(arrays)
    @simd ivdep for _ in Base.OneTo(n)
        @inbounds A1[ParentIndex(I[1])] = op(A1[ParentIndex(I[1])], _apply_f(f, As, tail(I)))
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
        @inbounds A1[ParentIndex(i)] = initop(A1[ParentIndex(i)])
        i += s
    end
    return nothing
end

function indexorder(strides::NTuple{N, Int}) where {N}
    # Rank absolute nonzero strides. Ties share a rank; zero strides get rank 1.
    return ntuple(Val(N)) do i
        si = abs(strides[i])
        iszero(si) && return 1
        k = 1
        for s in strides
            if !iszero(s) && abs(s) < si
                k += 1
            end
        end
        return k
    end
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

const BLOCKMEMORYSIZE = 1 << 15 # L1 cache size in bytes
function _computeblocks(
        dims::Tuple{}, costs::Tuple{},
        bytestrides::Tuple{Vararg{Tuple{}}},
        strideorders::Tuple{Vararg{Tuple{}}},
        blocksize::Int = BLOCKMEMORYSIZE
    )
    return ()
end

function _computeblocks(
        dims::NTuple{N, Int}, costs::NTuple{N, Int},
        bytestrides::Tuple{Vararg{NTuple{N, Int}}},
        strideorders::Tuple{Vararg{NTuple{N, Int}}},
        blocksize::Int = BLOCKMEMORYSIZE,
        memoryregion::Int = totalmemoryregion(dims, bytestrides)
    ) where {N}
    if memoryregion <= blocksize
        return dims
    end
    minstrideorder = minimum(minimum.(strideorders))
    if all(isequal(minstrideorder), first.(strideorders))
        d1 = dims[1]
        dr = _computeblocks(
            tail(dims), tail(costs),
            map(tail, bytestrides), map(tail, strideorders), blocksize
        )
        return (d1, dr...)
    end

    if minimum(minimum.(bytestrides)) > blocksize
        return ntuple(n -> 1, Val(N))
    end

    # reduce dims to find appropriate blocks
    blocks = dims
    while totalmemoryregion(blocks, bytestrides) >= 2 * blocksize
        i = _lastargmax((blocks .- 1) .* costs)
        blocks = TupleTools.setindex(blocks, (blocks[i] + 1) >> 1, i)
    end
    while totalmemoryregion(blocks, bytestrides) > blocksize
        i = _lastargmax((blocks .- 1) .* costs)
        blocks = TupleTools.setindex(blocks, blocks[i] - 1, i)
    end
    return blocks
end

# Blocking only helps if an outer loop revisits cache lines: through a stride smaller than the
# span of the inner loops, or through a zero stride if the reused data exceeds `blocksize`.
function _needsblocking(dims::Dims{N}, bytestrides::Tuple{Vararg{Dims{N}}}, blocksize::Int) where {N}
    for s in bytestrides
        span = 0
        for p in 2:N
            span = max(span, (dims[p - 1] - 1) * s[p - 1])
            (dims[p] > 1 && span > 0) || continue
            if iszero(s[p])
                innerdims = ntuple(i -> ifelse(i < p, dims[i], 1), Val(N))
                totalmemoryregion(innerdims, (s,)) > blocksize && return true
            elseif s[p] <= span
                return true
            end
        end
    end
    return false
end

const _cachelinelength = 64
function totalmemoryregion(dims, bytestrides)
    memoryregion = 0
    for i in 1:length(bytestrides)
        strides = bytestrides[i]
        numcontigeouscachelines = 0
        numcachelineblocks = 1
        for (d, s) in zip(dims, strides)
            if s < _cachelinelength
                numcontigeouscachelines += (d - 1) * s
            else
                numcachelineblocks *= d
            end
        end
        numcontigeouscachelines = div(numcontigeouscachelines, _cachelinelength) + 1
        memoryregion += _cachelinelength * numcontigeouscachelines * numcachelineblocks
    end
    return memoryregion
end
