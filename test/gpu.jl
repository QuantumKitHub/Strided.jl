test_result(a::AbstractArray, b::AbstractArray; kwargs...) =
    isapprox(Array(a), Array(b); kwargs...)
test_result(a::Number, b::Number; kwargs...) = isapprox(a, b; kwargs...)

function compare(f, AT::Type, xs...; kwargs...)
    cpu_in = map(deepcopy, xs) # copy on CPU
    gpu_in = map(adapt(AT), xs) # adapt on GPU

    cpu_out = f(cpu_in...)
    gpu_out = f(gpu_in...)
    return test_result(cpu_out, gpu_out; kwargs...)
end

# types to test for
ATs = []
!is_buildkite && push!(ATs, JLArray)
CUDACore.functional() && cuBLAS.functional() && push!(ATs, CuArray)
AMDGPU.functional() && push!(ATs, ROCArray)
Metal.functional() && push!(ATs, MtlArray)

@testset "GPU map plans ($AT)" for AT in ATs
    dst = StridedView(AT(zeros(Float32, 2, 3)))
    src = StridedView(AT(zeros(Float32, 3, 2)))
    plan = Strided.MapPlan(dst, permutedims(src, (2, 1)))
    @test isbitstype(typeof(plan))
    @test plan isa Strided.GPUMapPlan
    @test plan === Strided.GPUMapPlan((2, 3), ((1, 2), (3, 1)))
    @test_throws DimensionMismatch Strided.MapPlan(dst, src)
    @test_throws ArgumentError Strided.GPUMapPlan((2,), ((0,), (1,)))
    for k in (0, 2)
        x = Float32.(1:10) .+ k
        a, b = AT(x), AT(fill(2.0f0, 10))
        expected = fill(2.0f0, 10)
        expected[(k + 1):(k + 6)] .= vec(transpose(reshape(x[(2k + 1):(2k + 6)], 3, 2)))
        @test plan(identity, (b, a), (k, 2k)) === b
        @test Array(b) == expected
        plan(-, +, (b, a), (k, 2k))
        expected[(k + 1):(k + 6)] .= 0
        @test Array(b) == expected
        @test_throws BoundsError plan(identity, (b, a), (k, 5))
    end
    a, b = AT(Float32[1, 2, 3]), AT(zeros(Float32, 3))
    Strided.GPUMapPlan((0,), ((0,), (0,)))(identity, (b, a), (0, 0))
    @test Array(b) == zeros(Float32, 3)
    Strided.GPUMapPlan((), ((), ()))(identity, (b, a), (0, 1))
    @test Array(b) == [2, 0, 0]
    Strided.GPUMapPlan((3,), ((1,), (-1,)))(identity, (b, a), (0, 2))
    @test Array(b) == [3, 2, 1]
    add = Strided.GPUMapPlan((3,), ((1,), (1,), (0,)))
    @inbounds add(+, (b, a, a), (0, 0, 1))
    @test Array(b) == [3, 4, 5]
end

@testset "isblasmatrix ($AT)" for AT in ATs
    for T in (Float32, ComplexF32)
        A1 = StridedView(AT(randn(T, 20, 20)))
        @test Strided.isblasmatrix(A1)
        A2 = view(A1, 1:4:20, 1:5:20)
        @test !Strided.isblasmatrix(A2)
        A3 = view(conj!(A1), 1:4:20, 1:20) # stride(A3, 2) is not 1
        @test !Strided.isblasmatrix(A3)
        A4 = view(A1, 1:20, 1:2:20) # unit stride, columns are not packed but do not overlap
        @test Strided.isblasmatrix(A4)
        A5 = sreshape(StridedView(AT(randn(T, 4, 5, 20))), (20, 20)) # parent has 3 dims
        @test Strided.isblasmatrix(A5)
        A6 = permutedims(A1, (2, 1)) # packed rows, used as 'T'
        @test Strided.isblasmatrix(A6)
        A7 = permutedims(view(A1, 1:10, 1:20), (2, 1)) # unit stride along rows, not packed
        @test Strided.isblasmatrix(A7)
        A8 = adjoint(view(A1, 1:10, 1:20)) # conj op with unit stride along rows, not packed
        @test Strided.isblasmatrix(A8)
        if T <: Complex
            A9 = conj(view(A1, 1:10, 1:20)) # conj op without a transpose has no BLAS equivalent
            @test !Strided.isblasmatrix(A9)
        end
        @test Strided.isblasmatrix(StridedView(AT(zeros(T, 0, 5)))) # empty matrices
        @test Strided.isblasmatrix(StridedView(AT(zeros(T, 0, 0))))
    end
end

@testset "in-place matrix operations ($AT)" for AT in ATs
    for T in (Float32, ComplexF32)
        A1 = StridedView(randn(T, 20, 20))
        A2 = StridedView(randn(T, 20, 20))

        @test compare(conj!, AT, A1)
        @test compare(adjoint!, AT, A1, A2)
        @test compare(transpose!, AT, A1, A2)
        @test compare((x, y) -> permutedims!(x, y, (2, 1)), AT, A1, A2)

        B1 = A1[4:4:end, 1:4:end]
        B2 = A2[4:4:end, 1:4:end]

        @test compare(conj!, AT, B1)
        @test compare(adjoint!, AT, B1, B2)
        @test compare(transpose!, AT, B1, B2)
        @test compare((x, y) -> permutedims!(x, y, (2, 1)), AT, B1, B2)
    end
end

@testset "mul! ($AT{$T})" for AT in ATs, T in (Float32, ComplexF32)
    N = 2
    α = rand(T)
    β = rand(T)
    dims = ntuple(Returns(div(64, N)), N)
    A1 = permutedims(StridedView(rand(T, dims)), randperm(N))
    A2 = permutedims(StridedView(rand(T, dims)), randperm(N))
    A3 = permutedims(StridedView(rand(T, dims)), randperm(N))
    @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, A1, A2, A3)
    # test BLAS for all op combinations
    @testset for sz in ((32, 64), (64, 64), (64, 32))
        vA1 = view(StridedView(rand(T, sz)), 1:32, 1:32)
        vA2 = view(StridedView(rand(T, sz)), 1:32, 1:32)
        vA3 = view(StridedView(rand(T, sz)), 1:32, 1:32)
        @testset for f1 in (identity, conj, adjoint, transpose), f2 in (identity, conj, adjoint, transpose)
            @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vA1, f1(vA2), f2(vA3))
        end
    end
    # matrices reshaped out of higher-dimensional parents
    rA1, rA2, rA3 = (StridedView(rand(T, (4, 8, 32))) for _ in 1:3)
    @test compare(AT, rA1, rA2, rA3) do C, A, B
        return mul!(sreshape(C, (32, 32)), sreshape(A, (32, 32)), sreshape(B, (32, 32)), α, β)
    end
    # packed A and B, but C has unit stride without packed columns
    vA1 = view(StridedView(rand(T, (64, 32))), 1:32, 1:32)
    vA2, vA3 = (StridedView(rand(T, (32, 32))) for _ in 1:2)
    @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vA1, vA2, vA3)
    # unit stride and non-packed columns and all transposition combinations
    pA1, pA2, pA3 = (StridedView(rand(T, (64, 64))) for _ in 1:3)
    for (r1, r2) in ((1:32, 1:32), (33:64, 33:64))
        vA1 = view(pA1, 1:32, 1:32)
        vA2 = view(pA2, r1, 1:32)
        vA3 = view(pA3, r2, 33:64)
        @testset for f1 in (identity, conj, adjoint, transpose), f2 in (identity, conj, adjoint, transpose)
            @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vA1, f1(vA2), f2(vA3))
        end
    end
    # conjugated views: non-packed adjoints as inputs, and conjugated non-packed destination
    vA1, vA2, vA3 = (view(p, 1:32, 1:32) for p in (pA1, pA2, pA3))
    @test compare((C, A, B) -> mul!(C, A', B', α, β), AT, vA1, vA2, vA3)
    @test compare((C, A, B) -> mul!(C, conj(A), B, α, β), AT, vA1, vA2, vA3)
    @test compare((C, A, B) -> mul!(conj(C), A', B, α, β), AT, vA1, vA2, vA3)
    @test compare((C, A, B) -> mul!(C', A, B, α, β), AT, vA1, vA2, vA3)
    # non-packed destination
    vC = view(StridedView(rand(T, (64, 64))), 33:64, 1:32)
    @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vC, view(pA2, 1:32, 1:32), view(pA3, 1:32, 1:32))
    # empty matrices
    @test compare(
        (C, A, B) -> mul!(C, A, B, α, β), AT,
        StridedView(zeros(T, 0, 5)), StridedView(zeros(T, 0, 3)), StridedView(zeros(T, 3, 5))
    )
    # non-BLAS fallback path
    vA1 = view(StridedView(rand(T, (32, 32))), 1:32, 1:32)
    vA2 = view(StridedView(rand(T, (32, 64))), 1:32, 1:2:64)
    vA3 = view(StridedView(rand(T, (64, 32))), 1:2:64, 1:32)
    @testset for f1 in (identity, conj, adjoint, transpose), f2 in (identity, conj, adjoint, transpose)
        @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vA1, f1(vA2), f2(vA3))
    end
    # non-BLAS fallback path
    vA1 = view(StridedView(rand(T, (64, 32))), 1:2:64, 1:32)
    vA2 = view(StridedView(rand(T, (32, 64))), 1:32, 1:2:64)
    vA3 = view(StridedView(rand(T, (64, 32))), 1:2:64, 1:32)
    @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, vA1, vA2, vA3)
    # empty inner dimension, which only scales `C`
    A1, A2, A3 = StridedView(rand(T, (4, 4))), StridedView(rand(T, (4, 0))), StridedView(rand(T, (0, 4)))
    @test compare((C, A, B) -> mul!(C, A, B, α, β), AT, A1, A2, A3)
    @test compare((C, A, B) -> mul!(C, A, B, α, zero(T)), AT, A1, A2, A3)
end

@testset "map, scale!, axpy!, axpby! ($AT)" for AT in ATs
    for T in (Float32, ComplexF32)
        for N in 2:6
            dims = ntuple(Returns(div(60, N)), N)
            A1 = permutedims(StridedView(rand(T, dims)), randperm(N))
            A2 = permutedims(StridedView(rand(T, dims)), randperm(N))
            A3 = permutedims(StridedView(rand(T, dims)), randperm(N))

            @test compare(x -> rmul!(x, 1 // 2), AT, A1)
            @test compare(x -> lmul!(1 // 3, x), AT, A2)
            @test compare((x, y) -> axpy!(1 // 3, x, y), AT, A1, A2)
            @test compare((x, y) -> axpby!(1 // 3, x, 1 // 2, y), AT, A1, A2)
            @test compare((x, y, z) -> map((a, b, c) -> cos(a) + b / exp(-abs(c)), x, y, z), AT, A1, A2, A3)
            @test compare((x, y) -> mul!(x, 1, y), AT, A1, A2)
            @test compare((x, y) -> mul!(x, y, 1), AT, A1, A2)
        end

        dims = ntuple(Returns(20), 2)
        A1 = permutedims(StridedView(rand(T, dims))[2:2:end, 2:2:end], randperm(2))
        A2 = permutedims(StridedView(rand(T, dims))[2:2:end, 2:2:end], randperm(2))
        A3 = permutedims(StridedView(rand(T, dims))[2:2:end, 2:2:end], randperm(2))
        @test compare(x -> rmul!(x, 1 // 2), AT, A1)
        @test compare(x -> lmul!(1 // 3, x), AT, A2)
        @test compare((x, y) -> axpy!(1 // 3, x, y), AT, A1, A2)
        @test compare((x, y) -> axpby!(1 // 3, x, 1 // 2, y), AT, A1, A2)
        @test compare((x, y, z) -> map((a, b, c) -> cos(a) + b / exp(-abs(c)), x, y, z), AT, A1, A2, A3)
        @test compare((x, y) -> mul!(x, 1, y), AT, A1, A2)
        @test compare((x, y) -> mul!(x, y, 1), AT, A1, A2)
    end
end

@testset "copy ($AT)" for AT in ATs
    N = 2
    for m1 in (0, 16, 32), m2 in (0, 16, 32), T in (Float32, ComplexF32)
        dims = (m1, m2)
        A1 = StridedView(rand(T, dims))
        A2 = StridedView(rand(T, dims))
        A3 = StridedView(rand(T, dims))
        for f2 in (identity, conj, adjoint, transpose), f1 in (identity, conj, transpose, adjoint)
            axes(f1(A1)) == axes(f2(A2)) || continue
            B1 = f1(copy(A1))
            B2 = f2(copy(A2))
            @test compare((x, y) -> copy!(y, x), AT, B1, B2)
        end
    end
end

@testset "broadcasting ($AT)" for AT in ATs
    for T in (Float32, ComplexF32)
        A0 = StridedView(rand(T, ()))
        A1 = StridedView(rand(T, (10,)))
        A2 = permutedims(StridedView(rand(T, (10, 10))), randperm(2))
        A3 = permutedims(StridedView(rand(T, (10, 10, 10))), randperm(3))
        A4 = StridedView(rand(T, (2, 0)))

        @test compare((x, y) -> x .+ cos.(y .- 3), AT, A1, A2)
        @test compare((y, z) -> y' .* z .- Ref(1 // 2), AT, A2, A3)
        @test compare((x, y, z) -> y' .* z .- max.(abs.(x), real.(z)), AT, A1, A2, A3)
        @test compare((u, y, z) -> y' .* z .- u, AT, A0, A2, A3)

        @test compare(x -> x .+ x, AT, A4)
    end
end

@testset "mapreduce ($AT)" for AT in ATs
    sz = 10
    N = 6
    for T in (Float32, ComplexF32)
        A1 = StridedView(rand(T, ntuple(Returns(sz), N)))

        @test compare(x -> sum(x; dims = (1, 3, 5)), AT, A1)
        @test compare(x -> mapreduce(cos, +, x; dims = (1, 3, 5)), AT, A1)
        @test compare(x -> sum(x; dims = (1, 3, 5)), AT, permutedims(A1, randperm(N)))
        @test compare(x -> mapreduce(cos, +, x; dims = (1, 3, 5)), AT, permutedims(A1, randperm(N)))

        A2 = sreshape(StridedView(rand(T, ntuple(Returns(sz), 3))), (sz, 1, 1, sz, sz, 1))

        @test compare((x, y) -> Strided._mapreducedim!(cos, +, identity, ntuple(Returns(sz), N), (x, y)), AT, A1, A2)
        @test compare((x, y) -> Strided._mapreducedim!(cos, +, Returns(0), ntuple(Returns(sz), N), (x, y)), AT, A1, A2)
        @test compare((x, y) -> Strided._mapreducedim!(cos, +, conj, ntuple(Returns(sz), N), (x, y)), AT, A1, A2)

        β = rand(T)
        @test compare((x, y) -> Strided._mapreducedim!(cos, +, a -> β, ntuple(Returns(sz), N), (x, y)), AT, A1, A2)
        @test compare((x, y) -> Strided._mapreducedim!(cos, +, a -> β * a, ntuple(Returns(sz), N), (x, y)), AT, A1, A2)
    end
end

@testset "reduce ($AT)" for AT in ATs
    N = 4
    for T in (Float32, ComplexF32)
        A1 = StridedView(rand(T, ntuple(Returns(10), N)))
        A2 = permutedims(StridedView(rand(T, ntuple(Returns(10), N))), randperm(N))
        @test compare(sum, AT, A1)
        @test compare(sum, AT, A2)
        @test compare(x -> maximum(real, x), AT, A1)
        @test compare(x -> maximum(abs, x), AT, A2)
        @test compare(x -> minimum(abs, x), AT, A1)
        @test compare(x -> minimum(real, x), AT, A2)

        A3 = StridedView(rand(T, (5, 5, 5)))
        @test compare(x -> prod(exp, x), AT, A3)
    end
end

@testset "single-element StridedView ($AT)" for AT in ATs
    @testset for T in (Float32, ComplexF32), dims in ((), (1,), (1, 1), (1, 1, 1))
        R = fill(rand(T), dims)
        A = StridedView(AT(R))
        @test size(A) == dims

        # full reductions; `abs` and `abs2` may round differently on the device
        @test sum(A) == sum(R)
        @test prod(A) == prod(R)
        @test mapreduce(abs2, +, A) ≈ mapreduce(abs2, +, R)
        @test maximum(abs, A) ≈ maximum(abs, R)
        @test minimum(abs, A) ≈ minimum(abs, R)
        @test sum(abs2, A) ≈ sum(abs2, R)
        @test mapreduce(identity, +, A; init = one(T)) ==
            mapreduce(identity, +, R; init = one(T))

        # map / map! / copy! / fill!
        mapx = map(x -> 2x, A)
        GPUArrays.@allowscalar begin
            @test mapx[] == 2 * R[]
        end
        B = StridedView(AT(fill(zero(T), dims)))
        map!(x -> x + one(x), B, A)
        GPUArrays.@allowscalar begin
            @test B[] == collect(R)[] + one(T)
        end
        copy!(B, A)
        GPUArrays.@allowscalar begin
            @test B[] == R[]
        end
        fill!(B, one(T))
        GPUArrays.@allowscalar begin
            @test B[] == one(T)
        end

        # offset handling: singleton views into a larger parent
        Psrc = AT(rand(T, 5))
        Pdst = AT(rand(T, 5))
        s = sreshape(StridedView(Psrc)[4:4], dims)
        d = sreshape(StridedView(Pdst)[3:3], dims)
        GPUArrays.@allowscalar begin
            @test sum(s) == Psrc[4]
        end
        copy!(d, s)
        GPUArrays.@allowscalar begin
            @test Pdst[3] == Psrc[4]
        end

        # low-level in-place reduction with a custom initop
        Pd = AT(rand(T, 5))
        d2 = sreshape(StridedView(Pd)[2:2], dims)
        GPUArrays.@allowscalar begin
            prev = Pd[2]
        end
        Strided._mapreducedim!(cos, +, identity, dims, (d2, A))
        GPUArrays.@allowscalar begin
            @test Pd[2] ≈ prev + cos(R[])
        end
    end
end
