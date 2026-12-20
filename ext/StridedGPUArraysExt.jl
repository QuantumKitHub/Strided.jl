module StridedGPUArraysExt

using Strided, GPUArrays, LinearAlgebra
using GPUArrays: Adapt, KernelAbstractions
using GPUArrays.KernelAbstractions: @kernel, @index
using StridedViews: ParentIndex

import Strided: _get_op

ALL_FS = Union{typeof(adjoint), typeof(conj), typeof(identity), typeof(transpose)}

# StridedView backed by any GPU array type, with element type linked to the parent.
const GPUStridedView{T, N} = StridedView{T, N, <:AnyGPUArray{T}}

KernelAbstractions.get_backend(sv::GPUStridedView) = KernelAbstractions.get_backend(parent(sv))

# Conversion to CPU Array: materialise into a contiguous GPU array first (so the
# GPU-to-GPU copy! path is used), then let the GPU array type handle the transfer.
function Base.Array(a::GPUStridedView)
    b = similar(parent(a), eltype(a), size(a))
    copy!(StridedView(b), a)
    return Array(b)
end

# ---------- GPU mapreduce support ----------

@inline _gpu_init_acc(::Nothing, current_val) = current_val
@inline _gpu_init_acc(initop, current_val) = initop(current_val)

@inline _gpu_accum(::Nothing, acc, val) = val
@inline _gpu_accum(op, acc, val) = op(acc, val)

@inline function cartesian2parent(strides::NTuple{N, Int}, cidx::CartesianIndex{N}) where {N}
    s = 0
    for d in Base.OneTo(N)
        @inbounds s += strides[d] * (cidx[d] - 1)
    end
    return s
end

@kernel function _mapreduce_gpu_kernel!(
        f, op, initop,
        dims_red, strides, offsets, ops, arrays
    )

    I_out = @index(Global, Cartesian)

    # Compute parent index for current index.
    Is_parent = cartesian2parent.(strides, Ref(I_out)) .+ offsets .+ 1

    # Initialize accumulator from current output value (or apply initop)
    out = arrays[1]
    out_I_parent = Is_parent[1]
    @inbounds acc = _gpu_init_acc(initop, ops[1](out[out_I_parent]))

    inputs = Base.tail(arrays)
    inputs_I_parent = Base.tail(Is_parent)
    inputs_strides = Base.tail(strides)
    inputs_ops = Base.tail(ops)

    for I_red in CartesianIndices(dims_red)
        # Compute parent index for current reduction index
        Is_red_parent = cartesian2parent.(inputs_strides, Ref(I_red))
        Is_inputs = inputs_I_parent .+ Is_red_parent
        # Get values from each input array, apply map function, and accumulate
        vals = map(inputs, inputs_ops, Is_inputs) do in, in_op, in_I
            in_op(getindex(in, in_I))
        end
        acc = _gpu_accum(op, acc, f(vals...))
    end
    # Write back result to output array
    @inbounds out[out_I_parent] = ops[1](acc)
end

# GPU-compatible _mapreduce: avoids scalar indexing (first(A), out[ParentIndex(1)])
# that JLArrays/real GPUs prohibit. Mirrors GPUArrays' neutral_element approach:
# infer output type via Broadcast machinery, look up the neutral element (errors on
# unknown ops), fill the output buffer, then read back a single scalar via Array().
function Strided._mapreduce(
        f, op, A::GPUStridedView{T, N}, nt = nothing
    ) where {T, N}
    if isempty(A)
        b = Base.mapreduce_empty(f, op, T)
        return nt === nothing ? b : op(b, nt.init)
    end

    dims = size(A)

    if nt === nothing
        ET = Base.Broadcast.combine_eltypes(f, (A,))
        ET = Base.promote_op(op, ET, ET)
        (ET === Union{} || ET === Any) &&
            throw(ArgumentError("cannot infer the output element type of `mapreduce`; pass an explicit `init`"))
        init = GPUArrays.neutral_element(op, ET)
    else
        ET = typeof(nt.init)
        init = nt.init
    end

    out = similar(parent(A), ET, (1,))
    fill!(out, init)

    Strided._mapreducedim!(f, op, nothing, dims, (sreshape(StridedView(out), one.(dims)), A))

    return Array(out)[1]
end

function Strided.MapPlan(dst::GPUStridedView, src::GPUStridedView, others::GPUStridedView...)
    arrays = (dst, src, others...)
    Strided._check_mapsizes(arrays)
    return Strided.GPUMapPlan(size(dst), map(strides, arrays))
end

@inline function (plan::Strided.GPUMapPlan{N, A})(
        f::F, op::O, parents::NTuple{A, AnyGPUArray}, offsets::NTuple{A, Int}
    ) where {N, A, F, O}
    any(iszero, plan.dims_out) && return first(parents)
    @boundscheck Strided._check_map_bounds(plan, plan.dims_out .* plan.dims_red, parents, offsets)
    _launch!(plan, f, op, nothing, parents, offsets, ntuple(_ -> identity, Val(A)))
    return first(parents)
end

# GPU views are ordered and fused like CPU views, so that neighbouring work items access
# neighbouring entries, but are not blocked: every output element gets its own work item,
# which loops over the reduction dimensions.
function Strided._mapreduce_order!(
        f, op, initop,
        arrays::Tuple{GPUStridedView{TO, N}, Vararg{GPUStridedView{<:Any, N}}}
    ) where {TO, N}
    # a single element (any number of dimensions, all of size 1) needs no kernel launch
    length(arrays[1]) == 1 && return _mapreduce_scalar!(f, op, initop, arrays)
    plan = Strided._gpu_plan(size(first(arrays)), map(strides, arrays))
    return _launch!(plan, f, op, initop, map(parent, arrays), map(Strided.offset, arrays), map(_get_op, arrays))
end

@inline function _launch!(plan, f::F, op::O, initop::I, parents, offsets, ops) where {F, O, I}
    any(iszero, plan.dims_out) && return nothing
    backend = KernelAbstractions.get_backend(first(parents))
    kernel! = _mapreduce_gpu_kernel!(backend)
    kernel!(f, op, initop, plan.dims_red, plan.layout, offsets, ops, parents; ndrange = plan.dims_out)
    return nothing
end

# single-element case: a kernel launch is not worth it, use scalar indexing instead
function _mapreduce_scalar!(f, op, initop, arrays)
    out = arrays[1]
    iout = ParentIndex(Strided.offset(out) + 1)
    @allowscalar begin
        v = f(map(a -> a[ParentIndex(Strided.offset(a) + 1)], Base.tail(arrays))...)
        if op === nothing
            out[iout] = v
        else
            o = initop === nothing ? out[iout] : initop(out[iout])
            out[iout] = op(o, v)
        end
    end
    return nothing
end

function Strided.getblasmatrix(A::GPUStridedView{T, 2}) where {T <: LinearAlgebra.BlasFloat}
    A2, CA = Strided._blasview(A)
    m, n = size(A2)
    return view(GPUArrays.derive(T, parent(A2), (stride(A2, 2), n), A2.offset), 1:m, :), CA
end

_applyblasop(M, c::Char) = c == 'N' ? M : c == 'T' ? transpose(M) : adjoint(M)

function Strided.blas_mul!(
        C::GPUStridedView{T, 2}, A::GPUStridedView{T, 2}, B::GPUStridedView{T, 2},
        α::Number, β::Number
    ) where {T <: LinearAlgebra.BlasFloat}
    isempty(C) && return C
    A2, CA = Strided.getblasmatrix(A)
    B2, CB = Strided.getblasmatrix(B)
    C2, _ = Strided.getblasmatrix(C) # `_mul!` guarantees `C.op == identity && stride(C, 1) < stride(C, 2)`
    LinearAlgebra.mul!(C2, _applyblasop(A2, CA), _applyblasop(B2, CB), convert(T, α), convert(T, β))
    return C
end

end
