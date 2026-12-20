abstract type AbstractMapPlan{N, A} end

"""
    Strided.MapPlan(dst, src, others...)
    Strided.MapPlan(dims, (dst_strides, src_strides, ...); elsizes)

Plan a map over equal-sized views. GPU-backed views select a [`GPUMapPlan`](@ref).
The layout-only constructor selects the CPU. Use a permuted source to fuse
permutation and mapping. The plan stores the loop order, strides, offset
adjustments and blocking, independently of the buffers. For layout-only
construction, `elsizes` gives bytes per element for each operand (default
one machine word). It affects cache blocking only.

Call `plan(f, parents, offsets)` with tuples in destination-first order.
Each offset counts elements before the first logical entry in its dense parent.
The plan supplies the entire layout. Pass the destination twice for updates,
e.g. `plan(+, (y, x, y), (iy, ix, iy))`. Apply conjugation in `f`.
For an update, `plan(f, op, parents, offsets)` combines the old destination
and mapped value with `op`. The destination layout must have distinct entries.
Use `@inbounds` only when all planned accesses fit their respective buffers.
"""
struct MapPlan{N, A} <: AbstractMapPlan{N, A}
    dims::Dims{N}
    steps::NTuple{N, NTuple{A, Int}}
    blocks::Dims{N}
    shifts::NTuple{A, Int}

    @inline function MapPlan{N, A}(
            dims::Dims{N}, layout::NTuple{A, Dims{N}}, blocks = dims, shifts = ntuple(_ -> 0, Val(A))
        ) where {N, A}
        return new{N, A}(dims, _stridesperdim(layout, Val(N)), blocks, shifts)
    end
end

function MapPlan(
        dims::Dims{N}, layout::NTuple{A, Dims{N}};
        elsizes::NTuple{A, Int} = ntuple(_ -> sizeof(Int), Val(A))
    ) where {N, A}
    len = _check_layout(dims, layout)
    all(>=(0), elsizes) || throw(ArgumentError("negative element size"))
    len <= 1 && return MapPlan{N, A}(dims, layout)
    return _mapplan(dims, layout, len, elsizes)
end

function _check_layout(dims::Dims, layout::Tuple)
    !isempty(layout) || throw(ArgumentError("a destination is required"))
    all(>=(0), dims) || throw(ArgumentError("negative map dimension"))
    return foldl(Base.checked_mul, dims; init = 1)
end

_elsize(a) = Base.elsize(Vector{eltype(a)})

function MapPlan(dst::StridedView, src::StridedView, others::StridedView...)
    arrays = (dst, src, others...)
    _check_mapsizes(arrays)
    return MapPlan(size(dst), map(strides, arrays); elsizes = map(_elsize, arrays))
end

function _check_mapsizes(arrays)
    all(a -> size(a) == size(first(arrays)), arrays) || throw(DimensionMismatch("unequal map sizes"))
    return nothing
end

"""
    Strided.GPUMapPlan(dims, (dst_strides, src_strides, ...))

Plan a GPU map from element strides. Alternatively, call [`MapPlan`](@ref) with
GPU-backed views. The plan caches the ordered and fused strides and launch
dimensions. It can be called with new GPU parents and zero-based offsets using
the same syntax as a CPU plan. All parents must reside on the same device.
The function and optional update operation must be GPU-compatible.
"""
struct GPUMapPlan{N, A} <: AbstractMapPlan{N, A}
    dims_out::Dims{N}
    dims_red::Dims{N}
    layout::NTuple{A, Dims{N}}
end

function GPUMapPlan(dims::Dims{N}, layout::NTuple{A, Dims{N}}) where {N, A}
    len = _check_layout(dims, layout)
    len == 0 && return GPUMapPlan(dims, one.(dims), layout)
    if len > 1 && any(d -> dims[d] > 1 && iszero(first(layout)[d]), 1:N)
        throw(ArgumentError("a map requires distinct destination entries"))
    end
    return _gpu_plan(dims, layout)
end

# Internal reductions encode reduced axes with zero destination strides.
function _gpu_plan(dims::Dims{N}, layout::Tuple) where {N}
    # KernelAbstractions needs at least one launch dimension.
    N == 0 && return GPUMapPlan((1,), (1,), map(_ -> (0,), layout))
    sizes, strides = order_and_fuse_dims(dims, layout)
    reduced = iszero.(first(strides))
    return GPUMapPlan(ifelse.(reduced, 1, sizes), ifelse.(reduced, sizes, 1), strides)
end

# Both the cached and immediate paths reach here with a checked, nontrivial shape.
@inline function _mapplan(dims::Dims{N}, layout::NTuple{A, Dims{N}}, len, elsizes) where {N, A}
    len <= MAXNAIVELENGTH && return _small_plan(dims, layout)
    return _blocked_plan(dims, layout, elsizes)
end

@inline function _small_plan(dims::Dims{N}, layout::NTuple{A, Dims{N}}) where {N, A}
    fdims, fused = _fusedims(dims, layout)
    any(s -> _smallestfirst(fdims, s), fused) && return MapPlan{N, A}(fdims, fused)
    return MapPlan{N, A}(order_and_fuse_dims(dims, layout)...)
end

function _blocked_plan(dims::Dims{N}, strides::NTuple{A, Dims{N}}, elsizes) where {N, A}
    dims, original = order_and_fuse_dims(dims, strides)
    # Orient the leading nonzero stride of each axis forward. The displacement
    # is relative to the caller's offset, even when a new buffer is supplied.
    flips = ntuple(i -> _firstnonzero(map(s -> s[i], original)) < 0, Val(N))
    layout = original
    shifts = ntuple(_ -> 0, Val(A))
    if any(flips)
        delta = map((flip, d) -> flip ? d - 1 : 0, flips, dims)
        shifts = map(s -> sum(delta .* s), layout)
        layout = map(s -> map(ifelse, flips, .-s, s), layout)
        dims, layout = order_and_fuse_dims(dims, layout)
    end
    bytes = map((s, n) -> n .* abs.(s), layout, elsizes)
    region = totalmemoryregion(dims, bytes)
    blocks = if region <= BLOCKMEMORYSIZE || !_needsblocking(dims, bytes, BLOCKMEMORYSIZE)
        dims
    else
        _computeblocks(dims, _computecosts(layout), bytes, map(indexorder, layout), BLOCKMEMORYSIZE, region)
    end
    return MapPlan{N, A}(dims, layout, blocks, shifts)
end

@propagate_inbounds (plan::AbstractMapPlan)(f::F, parents::Tuple, offsets::Tuple) where {F} =
    plan(f, nothing, parents, offsets)

@inline function (plan::MapPlan{N, A})(
        f::F, op::OP, parents::NTuple{A, DenseArray}, offsets::NTuple{A, Int}
    ) where {N, A, F, OP}
    len = prod(plan.dims)
    iszero(len) && return first(parents)
    @boundscheck _check_map_bounds(plan, plan.dims, parents, offsets)
    _execute!(f, op, nothing, plan, parents, offsets, len)
    return first(parents)
end

_shift(plan::MapPlan, j) = plan.shifts[j]
_shift(::GPUMapPlan, j) = 0
_step(plan::MapPlan, d, j) = plan.steps[d][j]
_step(plan::GPUMapPlan, d, j) = plan.layout[j][d]

@inline function _check_map_bounds(plan::AbstractMapPlan{N, A}, dims, parents, offsets) where {N, A}
    for j in 1:A
        lo = hi = Base.checked_add(offsets[j], _shift(plan, j))
        for d in 1:N
            delta = Base.checked_mul(dims[d] - 1, _step(plan, d, j))
            lo = Base.checked_add(lo, min(0, delta))
            hi = Base.checked_add(hi, max(0, delta))
        end
        0 <= lo <= hi < length(parents[j]) || throw(BoundsError(parents[j], (lo + 1):(hi + 1)))
    end
    return nothing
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

# Inputs with at most this many elements skip the blocking and the threading: at these sizes
# everything is cache resident, and the fixed cost of planning outweighs what it saves.
const MAXNAIVELENGTH = 1 << 12

# Check if traversal is "dense": smallest stride goes first, ignoring size 1 and reduction dimensions.
@inline function _smallestfirst(dims::Dims, strides::Dims)
    s1 = abs(strides[1])
    iszero(s1) && return false
    for i in 2:length(dims)
        si = abs(strides[i])
        (dims[i] > 1 && !iszero(si) && si < s1) && return false
    end
    return true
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

@inline function _stridesperdim(layout, ::Val{N}) where {N}
    return ntuple(d -> map(s -> @inbounds(s[d]), layout), Val(N))
end

# Per-dimension cost: twice the smallest nonzero absolute stride, or 1 if all strides are zero.
_computecosts(strides) = map(_stridecost, strides...)
function _stridecost(s::Int...)
    m = minimum(x -> ifelse(iszero(x), typemax(Int), abs(x)), s)
    return m == typemax(Int) ? 1 : m << 1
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
