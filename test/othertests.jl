@testset "in-place matrix operations" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        A1 = randn(T, (1000, 1000))
        A2 = similar(A1)
        A1c = copy(A1)
        A2c = copy(A2)
        B1 = StridedView(A1c)
        B2 = StridedView(A2c)

        @test conj!(A1) == conj!(B1)
        @test adjoint!(A2, A1) == adjoint!(B2, B1)
        @test transpose!(A2, A1) == transpose!(B2, B1)
        @test permutedims!(A2, A1, (2, 1)) == permutedims!(B2, B1, (2, 1))
    end

    # Regression test for https://github.com/QuantumKitHub/Strided.jl/issues/115: a deep loop
    # nest used to hang LLVM on Julia 1.10 (the failure mode is a hang, not a wrong result)
    A = randn(ntuple(_ -> 2, 13)...)
    p = (2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 13)
    @test (@strided permutedims!(similar(A), A, p)) == permutedims(A, p)
end

map_allocations(dst, src, α) = @allocated map!(x -> α * x, dst, src)
@testset "map! on a six-dimensional StridedView does not allocate" begin
    dims = ntuple(_ -> 2, 6)
    src = permutedims(StridedView(randn(ComplexF64, dims)), (1, 4, 2, 5, 3, 6))
    dst = StridedView(zeros(ComplexF64, dims))
    map_allocations(dst, src, 0.75) # compile
    @test map_allocations(dst, src, 0.75) == 0
    @test collect(dst) ≈ 0.75 .* collect(src)
end

@testset "map, scale!, axpy! and axpby! with StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        @testset for N in 2:6
            dims = ntuple(n -> div(60, N), N)
            R1, R2, R3 = rand(T, dims), rand(T, dims), rand(T, dims)
            B1 = permutedims(StridedView(R1), randperm(N))
            B2 = permutedims(StridedView(R2), randperm(N))
            B3 = permutedims(StridedView(R3), randperm(N))
            A1 = convert(Array, B1)
            A2 = convert(Array{T}, B2) # test different converts
            A3 = convert(Array{T, N}, B3)
            C1 = deepcopy(B1)

            # Regression tests for https://github.com/QuantumKitHub/Strided.jl/issues/82:
            # `map` must infer its output eltype correctly when the input is a StridedView
            @test map(x -> ComplexF64(x), B1) == map(x -> ComplexF64(x), A1)
            @test map(x -> ComplexF64(x), B1) isa StridedView
            @test eltype(map(x -> ComplexF64(x), B1)) == ComplexF64
            @test eltype(map((x, y) -> ComplexF64(x) + im * ComplexF64(y), B1, B2)) ==
                ComplexF64

            @test rmul!(B1, 1 // 2) ≈ rmul!(A1, 1 // 2)
            @test lmul!(1 // 3, B2) ≈ lmul!(1 // 3, A2)
            @test axpy!(1 // 3, B1, B2) ≈ axpy!(1 // 3, A1, A2)
            @test axpy!(1, B2, B3) ≈ axpy!(1, A2, A3)
            @test axpby!(1 // 3, B1, 1 // 2, B3) ≈ axpby!(1 // 3, A1, 1 // 2, A3)
            @test axpby!(1, B2, 1, B1) ≈ axpby!(1, A2, 1, A1)
            @test map((x, y, z) -> sin(x) + y / exp(-abs(z)), B1, B2, B3) ≈
                map((x, y, z) -> sin(x) + y / exp(-abs(z)), A1, A2, A3)
            @test map((x, y, z) -> sin(x) + y / exp(-abs(z)), B1, B2, B3) isa StridedView
            @test map((x, y, z) -> sin(x) + y / exp(-abs(z)), B1, A2, B3) isa Array

            @test mul!(B1, 1, B2) ≈ mul!(A1, 1, A2)
            @test mul!(B1, B2, 1) ≈ mul!(A1, A2, 1)
        end
    end
end

@testset "broadcast with StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        R1, R2, R3 = rand(T, (10,)), rand(T, (10, 10)), rand(T, (10, 10, 10))
        B1 = StridedView(R1)
        B2 = permutedims(StridedView(R2), randperm(2))
        B3 = permutedims(StridedView(R3), randperm(3))
        A1 = convert(Array, B1)
        A2 = convert(Array{T}, B2)
        A3 = convert(Array{T, 3}, B3)

        @test @inferred(B1 .+ sin.(B2 .- 3)) ≈ A1 .+ sin.(A2 .- 3)
        @test @inferred(B2' .* B3 .- Ref(0.5)) ≈ A2' .* A3 .- Ref(0.5)
        @test @inferred(B2' .* B3 .- max.(abs.(B1), real.(B3))) ≈
            A2' .* A3 .- max.(abs.(A1), real.(A3))

        @test (B1 .+ sin.(B2 .- 3)) isa StridedView
        @test (B2' .* B3 .- Ref(0.5)) isa StridedView
        @test (B2' .* B3 .- max.(abs.(B1), real.(B3))) isa StridedView
        @test (B2' .* A3 .- max.(abs.(B1), real.(B3))) isa Array
    end
end

@testset "broadcast with zero-length StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        A1 = StridedView(zeros(T, (2, 0)))
        A2 = StridedView(zeros(T, (2, 0)))
        @test (A1 .+ A2) == StridedView(zeros(T, (2, 0)))
    end
end

@testset "mapreduce with StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        R1 = rand(T, (10, 10, 10, 10, 10, 10))
        @test sum(R1; dims = (1, 3, 5)) ≈ sum(StridedView(R1); dims = (1, 3, 5))
        @test mapreduce(sin, +, R1; dims = (1, 3, 5)) ≈
            mapreduce(sin, +, StridedView(R1); dims = (1, 3, 5))
        R2 = rand(T, (10, 10, 10))
        R2c = copy(R2)
        @test Strided._mapreducedim!(
            sin, +, identity, (10, 10, 10, 10, 10, 10),
            (
                sreshape(StridedView(R2c), (10, 1, 1, 10, 10, 1)),
                StridedView(R1),
            )
        ) ≈
            mapreduce(sin, +, R1; dims = (2, 3, 6)) .+ reshape(R2, (10, 1, 1, 10, 10, 1))
        R2c = copy(R2)
        @test Strided._mapreducedim!(
            sin, +, x -> 0, (10, 10, 10, 10, 10, 10),
            (
                sreshape(StridedView(R2c), (10, 1, 1, 10, 10, 1)),
                StridedView(R1),
            )
        ) ≈
            mapreduce(sin, +, R1; dims = (2, 3, 6))
        R2c = copy(R2)
        β = rand(T)
        @test Strided._mapreducedim!(
            sin, +, x -> β * x, (10, 10, 10, 10, 10, 10),
            (
                sreshape(StridedView(R2c), (10, 1, 1, 10, 10, 1)),
                StridedView(R1),
            )
        ) ≈
            mapreduce(sin, +, R1; dims = (2, 3, 6)) .+
            β .* reshape(R2, (10, 1, 1, 10, 10, 1))
        R2c = copy(R2)
        @test Strided._mapreducedim!(
            sin, +, x -> β, (10, 10, 10, 10, 10, 10),
            (
                sreshape(StridedView(R2c), (10, 1, 1, 10, 10, 1)),
                StridedView(R1),
            )
        ) ≈
            mapreduce(sin, +, R1; dims = (2, 3, 6), init = β)
        R2c = copy(R2)
        @test Strided._mapreducedim!(
            sin, +, conj, (10, 10, 10, 10, 10, 10),
            (
                sreshape(StridedView(R2c), (10, 1, 1, 10, 10, 1)),
                StridedView(R1),
            )
        ) ≈
            mapreduce(sin, +, R1; dims = (2, 3, 6)) .+
            conj.(reshape(R2, (10, 1, 1, 10, 10, 1)))

        R3 = rand(T, (100, 100, 2))
        @test sum(R3; dims = (1, 2)) ≈ sum(StridedView(R3); dims = (1, 2))
    end
end

@testset "complete reductions with StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        R1 = rand(T, (10, 10, 10, 10, 10, 10))

        @test sum(R1) ≈ sum(StridedView(R1))
        @test maximum(abs, R1) ≈ maximum(abs, StridedView(R1))
        @test minimum(real, R1) ≈ minimum(real, StridedView(R1))
        @test sum(x -> real(x) < 0, R1) == sum(x -> real(x) < 0, StridedView(R1))

        R2 = PermutedDimsArray(R1, (randperm(6)...,))

        @test sum(R2) ≈ sum(StridedView(R2))
        @test maximum(abs, R2) ≈ maximum(abs, StridedView(R2))
        @test minimum(real, R2) ≈ minimum(real, StridedView(R2))
        @test sum(x -> real(x) < 0, R1) == sum(x -> real(x) < 0, StridedView(R2))

        R3 = rand(T, (5, 5, 5))
        @test prod(exp, StridedView(R3)) ≈ exp(sum(StridedView(R3)))

        # Large enough to exercise threaded reduction, with offsets in both views.
        n = 2 * Strided.MINTHREADLENGTH
        input = sview(StridedView(fill(T(2), n + 20)), 11:(n + 10))
        for initop in (nothing, zero, x -> 3x)
            storage = StridedView(fill(T(99), 12))
            output = sview(storage, 5:5)
            fill!(output, T(7))
            if initop === nothing
                Base.mapreducedim!(identity, +, output, input)
            else
                Strided._mapreducedim!(identity, +, initop, (n,), (output, input))
            end
            initial = initop === nothing ? T(7) : initop(T(7))
            expected = fill(T(99), 12)
            expected[5] = initial + T(2) * n
            @test Array(storage) == expected
        end
    end
end

@testset "fill! and reductions with undef-initialized BigFloat/BigInt storage" begin
    @testset for T in (BigFloat, Complex{BigFloat}, BigInt, Complex{BigInt})
        # test the specific path in src/mapreduce here that avoids undefined
        # reference errors
        @test collect(fill!(StridedView(Vector{T}(undef, 5)), one(T))) == ones(T, 5)

        A = StridedView(Vector{T}(undef, 12), (2, 3), (1, 4), 0)
        @test collect(fill!(A, T(3))) == fill(T(3), 2, 3)

        B = StridedView(Vector{T}(undef, 6), (2, 3), (-1, 2), 1)
        @test collect(fill!(B, T(5))) == fill(T(5), 2, 3)

        @test fill!(StridedView(Vector{T}(undef, 0), (0,), (1,), 0), one(T)) |> isempty

        S = StridedView(Vector{T}(undef, 1), (), (), 0)
        @test fill!(S, T(7))[] == T(7)

        R = T[1, 4, 2, 3, 5, 6]
        V, M = StridedView(copy(R), (2, 3), (1, 2), 0), reshape(copy(R), 2, 3)
        @test norm(V) == norm(M)
        @test sum(V) == sum(M)
        @test prod(V) == prod(M)
        @test maximum(abs, V) == maximum(abs, M)
        @test minimum(abs, V) == minimum(abs, M)

        # large enough to reach the threaded reduction path
        L = StridedView(Vector{T}(undef, 1 << 17))
        @test sum(fill!(L, T(2))) == T(2) * (1 << 17)
    end
end

@testset "single-element StridedView" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64), dims in ((), (1,), (1, 1), (1, 1, 1))
        R = fill(rand(T), dims)
        A = StridedView(R)
        @test size(A) == dims

        # full reductions
        @test sum(A) == sum(R)
        @test prod(A) == prod(R)
        @test mapreduce(abs2, +, A) == mapreduce(abs2, +, R)
        @test maximum(abs, A) == maximum(abs, R)
        @test minimum(abs, A) == minimum(abs, R)
        @test sum(abs2, A) == sum(abs2, R)
        @test mapreduce(identity, +, A; init = one(T)) ==
            mapreduce(identity, +, R; init = one(T))

        # map / map! / copy! / fill!
        @test map(x -> 2x, A)[] == 2 * R[]
        B = StridedView(fill(zero(T), dims))
        map!(x -> x + one(T), B, A)
        @test B[] == R[] + one(T)
        copy!(B, A)
        @test B[] == R[]
        fill!(B, one(T))
        @test B[] == one(T)

        # offset handling: singleton views into a larger parent
        Psrc = rand(T, 5)
        Pdst = rand(T, 5)
        s = sreshape(StridedView(Psrc)[4:4], dims)
        d = sreshape(StridedView(Pdst)[3:3], dims)
        @test sum(s) == Psrc[4]
        copy!(d, s)
        @test Pdst[3] == Psrc[4]

        # low-level in-place reduction with a custom initop
        Pd = rand(T, 5)
        d2 = sreshape(StridedView(Pd)[2:2], dims)
        prev = Pd[2]
        Strided._mapreducedim!(sin, +, identity, dims, (d2, A))
        @test Pd[2] == prev + sin(R[])
    end
end

@testset "@strided macro" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        A1, A2, A3 = rand(T, (10,)), rand(T, (10, 10)), rand(T, (10, 10, 10))

        @test (@strided(@. A1 + sin(A2 - 3))) isa StridedView
        @test (@strided(A1 .+ sin.(A2 .- 3))) isa StridedView
        @test (@strided(A1 .+ sin.(A2 .- 3))) ≈ A1 .+ sin.(A2 .- 3)
        @test (@strided(A2' .* A3 .- Ref(0.5))) ≈ A2' .* A3 .- Ref(0.5)
        @test (@strided(A2' .* A3 .- max.(abs.(A1), real.(A3)))) ≈
            A2' .* A3 .- max.(abs.(A1), real.(A3))

        B2 = view(A2, :, 1:2:10)
        @test (@strided(A1 .+ sin.(view(A2, :, 1:2:10) .- 3))) ≈
            (@strided(A1 .+ sin.(B2 .- 3))) ≈
            A1 .+ sin.(view(A2, :, 1:2:10) .- 3)

        B2 = view(A2', :, 1:6)
        B3 = view(A3, :, 1:6, 4)
        @test (@strided(view(A2', :, 1:6) .* view(A3, :, 1:6, 4) .- Ref(0.5))) ≈
            (@strided(B2 .* B3 .- Ref(0.5))) ≈
            view(A2', :, 1:6) .* view(A3, :, 1:6, 4) .- Ref(0.5)

        B2 = view(A2, :, 3)
        B3 = view(A3, 1:5, :, 2:2:10)
        B1 = view(A1, 1:5)
        B3b = view(A3, 4:4, 4:4, 2:2:10)
        @test (
                @strided(
                    view(A2, :, 3)' .* view(A3, 1:5, :, 2:2:10) .-
                    max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))
                )
            ) ≈
            (@strided(B2' .* B3 .- max.(abs.(B1), real.(B3b)))) ≈
            view(A2, :, 3)' .* view(A3, 1:5, :, 2:2:10) .-
            max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))

        B2 = reshape(A2, (10, 2, 5))
        @test (@strided(A1 .+ sin.(reshape(A2, (10, 2, 5)) .- 3))) ≈
            (@strided(A1 .+ sin.(B2 .- 3))) ≈
            A1 .+ sin.(reshape(A2, (10, 2, 5)) .- 3)

        B2 = reshape(A2, 1, 100)
        B3 = reshape(A3, 100, 1, 10)
        @test (@strided(reshape(A2, 1, 100)' .* reshape(A3, 100, 1, 10) .- Ref(0.5))) ≈
            (@strided(B2' .* B3 .- Ref(0.5))) ≈
            reshape(A2, 1, 100)' .* reshape(A3, 100, 1, 10) .- Ref(0.5)

        B2 = view(A2, :, 3)
        B3 = reshape(view(A3, 1:5, :, :), 5, 10, 5, 2)
        B1 = view(A1, 1:5)
        B3b = view(A3, 4:4, 4:4, 2:2:10)
        @test (
                @strided(
                    view(A2, :, 3)' .* reshape(view(A3, 1:5, :, :), 5, 10, 5, 2) .-
                    max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))
                )
            ) ≈
            (@strided(B2' .* B3 .- max.(abs.(B1), real.(B3b)))) ≈
            view(A2, :, 3)' .* reshape(view(A3, 1:5, :, :), 5, 10, 5, 2) .-
            max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))

        x = @strided begin
            p = :A => A1
            f = pair -> (pair.first, pair.second)
            f(p)
        end
        @test x[2] === parent(StridedView(A1))
    end
end

@testset "@unsafe_strided macro" begin
    @testset for T in (Float32, Float64, ComplexF32, ComplexF64)
        A1, A2, A3 = rand(T, (10,)), rand(T, (10, 10)), rand(T, (10, 10, 10))

        @test (@unsafe_strided(A1, A2, @. A1 + sin(A2 - 3))) isa StridedView
        @test (@unsafe_strided(A1, A2, A1 .+ sin.(A2 .- 3))) isa StridedView

        @test (@unsafe_strided(A1, A2, A1 .+ sin.(A2 .- 3))) ≈ A1 .+ sin.(A2 .- 3)
        @test (@unsafe_strided(A2, A3, A2' .* A3 .- Ref(0.5))) ≈ A2' .* A3 .- Ref(0.5)
        @test (@unsafe_strided(A1, A2, A3, A2' .* A3 .- max.(abs.(A1), real.(A3)))) ≈
            A2' .* A3 .- max.(abs.(A1), real.(A3))

        B2 = view(A2, :, 1:2:10)
        @test (@unsafe_strided(A1, A2, A1 .+ sin.(view(A2, :, 1:2:10) .- 3))) ≈
            (@unsafe_strided(A1, B2, A1 .+ sin.(B2 .- 3))) ≈
            A1 .+ sin.(view(A2, :, 1:2:10) .- 3)

        B2 = view(A2', :, 1:6)
        B3 = view(A3, :, 1:6, 4)
        @test (
                @unsafe_strided(
                    A2, A3,
                    view(A2', :, 1:6) .* view(A3, :, 1:6, 4) .- Ref(0.5)
                )
            ) ≈
            (@unsafe_strided(B2, B3, B2 .* B3 .- Ref(0.5))) ≈
            view(A2', :, 1:6) .* view(A3, :, 1:6, 4) .- Ref(0.5)

        B2 = view(A2, :, 3)
        B3 = view(A3, 1:5, :, 2:2:10)
        B1 = view(A1, 1:5)
        B3b = view(A3, 4:4, 4:4, 2:2:10)
        @test (
                @unsafe_strided(
                    A1, A2, A3,
                    view(A2, :, 3)' .* view(A3, 1:5, :, 2:2:10) .-
                    max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))
                )
            ) ≈
            (@unsafe_strided(B1, B2, B3, B2' .* B3 .- max.(abs.(B1), real.(B3b)))) ≈
            view(A2, :, 3)' .* view(A3, 1:5, :, 2:2:10) .-
            max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))

        B2 = reshape(A2, (10, 2, 5))
        @test (@unsafe_strided(A1, A2, A1 .+ sin.(reshape(A2, (10, 2, 5)) .- 3))) ≈
            (@unsafe_strided(A1, B2, A1 .+ sin.(B2 .- 3))) ≈
            A1 .+ sin.(reshape(A2, (10, 2, 5)) .- 3)

        B2 = reshape(A2, 1, 100)
        B3 = reshape(A3, 100, 1, 10)
        @test (
                @unsafe_strided(
                    A2, A3,
                    reshape(A2, 1, 100)' .* reshape(A3, 100, 1, 10) .- Ref(0.5)
                )
            ) ≈
            (@unsafe_strided(B2, B3, B2' .* B3 .- Ref(0.5))) ≈
            reshape(A2, 1, 100)' .* reshape(A3, 100, 1, 10) .- Ref(0.5)

        B2 = view(A2, :, 3)
        B3 = reshape(view(A3, 1:5, :, :), 5, 10, 5, 2)
        B1 = view(A1, 1:5)
        B3b = view(A3, 4:4, 4:4, 2:2:10)
        @test (
                @unsafe_strided(
                    A1, A2, A3,
                    view(A2, :, 3)' .*
                    reshape(view(A3, 1:5, :, :), 5, 10, 5, 2) .-
                    max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))
                )
            ) ≈
            (@unsafe_strided(B1, B2, B3, B2' .* B3 .- max.(abs.(B1), real.(B3b)))) ≈
            view(A2, :, 3)' .* reshape(view(A3, 1:5, :, :), 5, 10, 5, 2) .-
            max.(abs.(view(A1, 1:5)), real.(view(A3, 4:4, 4:4, 2:2:10)))
    end
end

@testset "multiplication with StridedView: Complex{Int}" begin
    d = 103
    A1 = map(complex, rand(-100:100, (d, d)), rand(-100:100, (d, d)))
    A2 = map(complex, rand(-100:100, (d, d)), rand(-100:100, (d, d)))
    A3 = map(complex, rand(-100:100, (d, d)), rand(-100:100, (d, d)))
    A4 = map(complex, rand(-100:100, (d, d)), rand(-100:100, (d, d)))
    A1c = copy(A1)
    A2c = copy(A2)
    A3c = copy(A3)
    A4c = copy(A4)
    B1 = StridedView(A1c)
    B2 = StridedView(A2c)
    B3 = StridedView(A3c)
    B4 = StridedView(A4c)

    for op1 in (identity, conj, transpose, adjoint)
        @test op1(A1) == op1(B1)
        for op2 in (identity, conj, transpose, adjoint)
            @test op1(A1) * op2(A2) ≈ op1(B1) * op2(B2)
            for op3 in (identity, conj, transpose, adjoint)
                α = 2 + im
                β = 3 - im
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2), α, β)
                @test B3 ≈ op3(β) * A4 + op3(α * op1(A1) * op2(A2)) # op3 is its own inverse
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2), α, 0)
                @test B3 ≈ op3(α * op1(A1) * op2(A2)) # op3 is its own inverse
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2))
                @test B3 ≈ op3(op1(A1) * op2(A2)) # op3 is its own inverse
            end
        end
    end

    A = map(complex, rand(-100:100, (2, 0)), rand(-100:100, (2, 0)))
    B = map(complex, rand(-100:100, (0, 2)), rand(-100:100, (0, 2)))
    C = map(complex, rand(-100:100, (2, 2)), rand(-100:100, (2, 2)))
    α = complex(rand(-100:100), rand(-100:100))
    β = one(eltype(C))
    A1 = StridedView(copy(A))
    B1 = StridedView(copy(B))
    C1 = StridedView(copy(C))
    @test mul!(C, A, B, α, β) ≈ mul!(C1, A1, B1, α, β)
end

@testset "multiplication with StridedView: Rational{Int}" begin
    d = 103
    A1 = map(//, rand(-10:10, (d, d)), rand(1:10, (d, d)))
    A2 = map(//, rand(-10:10, (d, d)), rand(1:10, (d, d)))
    A3 = map(//, rand(-10:10, (d, d)), rand(1:10, (d, d)))
    A4 = map(//, rand(-10:10, (d, d)), rand(1:10, (d, d)))
    A1c = copy(A1)
    A2c = copy(A2)
    A3c = copy(A3)
    A4c = copy(A4)
    B1 = StridedView(A1c)
    B2 = StridedView(A2c)
    B3 = StridedView(A3c)
    B4 = StridedView(A4c)

    for op1 in (identity, conj, transpose, adjoint)
        @test op1(A1) == op1(B1)
        for op2 in (identity, conj, transpose, adjoint)
            @test op1(A1) * op2(A2) ≈ op1(B1) * op2(B2)
            for op3 in (identity, conj, transpose, adjoint)
                α = 1 // 2
                β = 3 // 2
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2), α, β)
                @test B3 ≈ op3(β) * A4 + op3(α * op1(A1) * op2(A2)) # op3 is its own inverse
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2), α, 1)
                @test B3 ≈ A4 + op3(α * op1(A1) * op2(A2)) # op3 is its own inverse
                copy!(B3, B4)
                mul!(op3(B3), op1(B1), op2(B2), 1, 1)
                @test B3 ≈ A4 + op3(op1(A1) * op2(A2)) # op3 is its own inverse
            end
        end
    end
end

@testset "fusing dimensions" begin
    # the parent indices visited by a layout, in iteration order
    visited(dims, strides) = vec([sum((Tuple(I) .- 1) .* strides; init = 0) for I in CartesianIndices(dims)])
    fuse(dims, strides...) = Strided._fusedims(dims, strides)
    @test fuse((1, 1, 3, 4), (5, 5, 1, 3)) == ((12, 1, 1, 1), ((1, 5, 1, 3),))
    @test fuse((3, 1, 4), (1, 99, 3)) == ((12, 1, 1), ((1, 99, 3),))
    @test fuse((1, 3, 4), (1, 2, 100)) == ((3, 1, 4), ((2, 2, 100),))
    @test fuse((1, 3, 1, 4), (1, 1, 7, 3), (0, 0, 9, 0)) == ((12, 1, 1, 1), ((1, 1, 7, 3), (0, 0, 9, 0)))
    @test fuse((1, 3, 1, 4), (1, 1, 7, 3), (0, 1, 9, 0)) == ((3, 1, 1, 4), ((1, 1, 7, 3), (1, 1, 9, 0)))
    @test fuse((1, 1), (4, 5)) == ((1, 1), ((4, 5),))
    @test fuse((), ()) == ((), ((),))
    for N in 1:6, _ in 1:500
        dims = ntuple(_ -> rand((1, 1, 2, 3)), N)
        allstrides = ntuple(_ -> ntuple(_ -> rand((0, 1, 2, 3, 6, -2)), N), rand(1:3))
        fdims, fstrides = @inferred Strided._fusedims(dims, allstrides)
        @test prod(fdims) == prod(dims)
        for (s, fs) in zip(allstrides, fstrides)
            @test visited(fdims, fs) == visited(dims, s)
        end
    end
    # through the pipeline, with size 1 dimensions in all positions
    for dims in ((1, 3, 4, 1), (1, 1, 5, 2), (2, 1, 1, 3), (1, 70, 1, 70)), p in ((1, 2, 3, 4), (2, 1, 3, 4), (4, 3, 2, 1), (3, 1, 4, 2))
        A = randn(dims)
        B = StridedView(zeros(size(A)[collect(p)]...))
        @test permutedims!(B, StridedView(A), p) == permutedims(A, p)
        C = StridedView(zeros(size(A)[collect(p)]...))
        @test copy!(C, permutedims(StridedView(A), p)) == permutedims(A, p)
        R = StridedView(randn(dims...))
        @test (StridedView(copy(A)) .+= R) ≈ A .+ R
    end
end

@testset "loop order of small inputs" begin
    sf = Strided._smallestfirst
    @test sf((4, 4), (1, 4))
    @test sf((4, 4), (2, 8)) # no unit stride, but the smallest one comes first
    @test !sf((4, 4), (4, 1))
    @test sf((4, 1, 4), (2, 1, 8)) # size 1 dimensions are ignored
    @test sf((4, 4), (2, 0)) # zero strides are ignored
    @test !sf((4, 4), (0, 1)) # stride zero along the first dimension does not count
    @test sf((4, 4), (-1, 4))
    @test sf((4, 4), (2, 2)) # ties count as smallest first
    step2(A) = A[ntuple(_ -> 1:2:size(A, 1), ndims(A))...]
    for n in (2, 3, 5), p in ((1, 2, 3, 4), (3, 4, 1, 2), (4, 3, 2, 1), (2, 1, 4, 3))
        A = randn(2n, 2n, 2n, 2n)
        for sA in (step2(StridedView(A)), StridedView(A)[1:n, 1:n, 1:n, 1:n])
            Ap = permutedims(Array(sA), p)
            # destination in the given loop order, or permuted so that neither array is
            for B in (step2(StridedView(zeros(2n, 2n, 2n, 2n))), permutedims(step2(StridedView(zeros(2n, 2n, 2n, 2n))), (4, 3, 2, 1)))
                if size(B) == size(Ap)
                    @test copy!(B, permutedims(sA, p)) == Ap
                end
            end
            @test permutedims!(step2(StridedView(zeros(2n, 2n, 2n, 2n))), sA, p) == Ap
            @test sum(sA) ≈ sum(Array(sA))
            for dims in ((1,), (2,), (1, 3), (2, 4))
                b = StridedView(zeros(ntuple(i -> i in dims ? 1 : n, 4)))
                @test Base.mapreducedim!(identity, +, b, sA) ≈ sum(Array(sA); dims)
            end
        end
    end
    # both arrays transposed: no array has its smallest stride first
    A = randn(16, 16)
    C = transpose(StridedView(zeros(16, 16)))
    @test copy!(C, transpose(StridedView(A))) == transpose(A)
end

@testset "blocked kernel with initop and negative output strides" begin
    # the planner does not split these dimensions for inputs of this size, so call the
    # blocked kernel directly with small blocks; every block of the output must be
    # initialized exactly once
    A = rand(1:9, 8, 6)
    for outview in (identity, v -> v[end:-1:1, :])
        out = rand(1:9, 8, 1)
        o = outview(StridedView(out))
        expected = 3 .* Array(o) .+ sum(A; dims = 2)
        arrays = Strided.promoteshape((8, 6), o, StridedView(A))
        Strided._mapreduce_kernel!(identity, +, x -> 3x, (2, 2), arrays)
        @test Array(o) == expected
    end
end

@testset "planning: negative strides and blocking" begin
    # inputs above `MAXNAIVELENGTH`, so that they are planned and blocked
    rev(A) = A[ntuple(i -> size(A, i):-1:1, ndims(A))...]
    A = randn(100, 90)
    for C in (StridedView(zeros(100, 90)), rev(StridedView(zeros(100, 90))))
        for X in (StridedView(A), rev(StridedView(A)))
            @test copy!(C, X) == Array(X)
            @test (C .= 2 .* X .+ X) ≈ 3 .* Array(X)
        end
        @test copy!(C, rev(transpose(StridedView(copy(A'))))) == rev(A)
    end
    B = randn(30, 40, 50) # above `MINTHREADLENGTH`
    for X in (StridedView(B), rev(StridedView(B))), p in ((3, 1, 2), (2, 3, 1))
        Xp = permutedims(Array(X), p)
        @test permutedims!(rev(StridedView(zeros(size(Xp)))), X, p) == Xp
        for dims in ((1,), (2,), (1, 3), (1, 2, 3))
            out = rev(StridedView(zeros(ntuple(i -> i in dims ? 1 : size(X, i), 3))))
            @test Base.mapreducedim!(identity, +, out, X) ≈ sum(Array(X); dims)
        end
        @test sum(X) ≈ sum(B)
    end
    M, N = randn(70, 80), randn(80, 90)
    C = rev(StridedView(zeros(70, 90)))
    @test mul!(C, rev(StridedView(M)), StridedView(N)) ≈ reverse(M; dims = (1, 2)) * N

    # blocking is only needed if some array visits cache lines again after the inner loops
    nb(dims, allstrides) = Strided._needsblocking(dims, map(s -> 8 .* abs.(s), allstrides), Strided.BLOCKMEMORYSIZE)
    @test !nb((1000, 1000), ((1, 1000), (1, 1024))) # strides increase along the loops
    @test nb((1000, 1000), ((1, 1000), (1000, 1))) # transposed
    @test nb((64, 64), ((1, 64), (64, 1))) # small, but strided reuse is always blocked
    @test !nb((1000, 1000), ((1, 1000), (0, 1))) # broadcast along the inner loop
    @test !nb((64, 64, 64), ((0, 1, 64), (1, 64, 4096))) # reduction, small reused output
    @test nb((10^5, 64), ((1, 0), (1, 10^5))) # reduction, large reused output
end

@testset "error messages" begin
    function message(f)
        try
            f()
        catch e
            return e
        end
        return nothing
    end
    e = message(() -> copy!(StridedView(zeros(2, 3)), StridedView(zeros(3, 2))))
    @test e isa DimensionMismatch
    @test e.msg == "dimensions must match: destination has size (2, 3), source has size (3, 2)"
    e = message(() -> map!(+, StridedView(zeros(2, 3)), StridedView(zeros(2, 3)), StridedView(zeros(2, 4))))
    @test e.msg == "dimensions must match: destination has size (2, 3), source has size (2, 4)"
    e = message(() -> Strided.promoteshape((2, 3), StridedView(zeros(4, 3))))
    @test e isa DimensionMismatch
    @test e.msg == "array of size (4, 3) can not be broadcast to destination of size (2, 3)"
    # sizes are reported as given, also when `C` is computed through its transpose
    for C in (StridedView(zeros(2, 3)), transpose(StridedView(zeros(3, 2))))
        e = message(() -> mul!(C, StridedView(zeros(2, 4)), StridedView(zeros(5, 3))))
        @test e isa DimensionMismatch
        @test e.msg == "incompatible sizes for `mul!(C, A, B)`: C has size (2, 3), A has size (2, 4), B has size (5, 3)"
    end
    e = message(() -> mul!(StridedView(zeros(2, 3)), StridedView(zeros(2, 0)), StridedView(zeros(1, 3))))
    @test e isa DimensionMismatch
    e = message(() -> permutedims!(StridedView(zeros(2, 3)), StridedView(zeros(3, 2)), (1, 1)))
    @test e isa ArgumentError
    @test occursin("permutation of length 2: (1, 1)", e.msg)
    @test message(() -> permutedims!(StridedView(zeros(2, 3)), StridedView(zeros(3, 2)), [2, 1])) === nothing
    e = message(() -> mapreduce(identity, (x, y) -> x - y, StridedView(rand(3))))
    @test e isa ArgumentError
    @test startswith(e.msg, "cannot determine a neutral element for the reduction operation")
end
