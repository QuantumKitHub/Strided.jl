@testset "MapPlan" begin
    dst = StridedView(ones(Int, 2, 3))
    src = permutedims(StridedView(zeros(Int, 3, 2)), (2, 1))
    plan = Strided.MapPlan(dst, src, dst)
    @test isbitstype(typeof(plan))
    for i in 1:3
        a = collect(1:12) .+ i
        b = fill(i, 12)
        expected = copy(b)
        expected[(i + 1):(i + 6)] .= vec(2 .* transpose(reshape(a[(2i + 1):(2i + 6)], 3, 2)) .- i)
        @test plan((x, y) -> 2x - y, (b, a, b), (i, 2i, i)) === b
        @test b == expected
    end
    @test_throws BoundsError plan(+, (parent(dst), parent(src), parent(dst)), (0, 1, 0))
    @test_throws DimensionMismatch Strided.MapPlan(dst, transpose(dst))
    for dims in ((), (0, 2), (1, 1))
        input = ones(dims)
        output = zeros(dims)
        Strided.MapPlan(StridedView(output), StridedView(input))(identity, (output, input), (0, 0))
        @test output == input
    end
    a = collect(1:8)
    reverseplan = Strided.MapPlan(StridedView(zeros(4)), StridedView(view(a, 4:-1:1)))
    @test reverseplan(identity, (zeros(4), a), (0, 6)) == a[7:-1:4]
    @test_throws BoundsError reverseplan(identity, (zeros(4), a), (0, 2))
    # A coefficient per column, broadcast along the first axis.
    coeffs = StridedView([2, 3, 4], (2, 3), (0, 1), 0)
    scale = Strided.MapPlan(dst, src, coeffs)
    out = zeros(Int, 6)
    scale(*, (out, a, [0, 2, 3, 4]), (0, 1, 1))
    @test reshape(out, 2, 3) == transpose(reshape(a[2:7], 3, 2)) .* [2 3 4]
    dst .= src .+ StridedView([1, 2])
    @test dst == [1 1 1; 2 2 2]
end

@testset "MapPlan from layout metadata" begin
    plan = Strided.MapPlan((2, 3), ((1, 2), (3, 1)))
    x = collect(1:8)
    y = fill(2, 8)
    @test plan(-, +, (y, x), (1, 2)) == [2, -1, -4, -2, -5, -3, -6, 2]
    @test_throws ArgumentError Strided.MapPlan((-2,), ((1,), (1,)))
    @test_throws BoundsError plan(identity, (y, x), (0, -1))
    scalar = Strided.MapPlan((), ((), ()))
    @test scalar(identity, +, ([1], [2]), (0, 0)) == [3]
    @test scalar(-, +, ([5, 4], [7, 8, 9]), (1, 2)) == [5, -5]
end

@testset "blocked map plans" begin
    for (m, n) in ((65, 64), (257, 131))
        plan = Strided.MapPlan((m, n), ((1, m), (-n, 1)))
        x = collect(1:(m * n + 2))
        y = fill(3, length(x))
        expected = reverse(transpose(reshape(x[2:(end - 1)], n, m)); dims = 1)
        plan(identity, +, (y, x), (1, 1 + (m - 1) * n))
        @test reshape(y[2:(end - 1)], m, n) == expected .+ 3
        @test first(y) == last(y) == 3
    end
end

@testset "rebind a blocked plan with a reversed destination" begin
    m, n = 128, 96
    plan = Strided.MapPlan((m, n), ((-1, m), (n, 1)); elsizes = (8, 8))
    @test plan.blocks != plan.dims
    @test !all(iszero, plan.shifts)
    for k in (0, 3)
        x = rand(m * n + k)
        y = zeros(m * n + k)
        plan(identity, (y, x), (m - 1 + k, k))
        @test reshape(y[(k + 1):end], m, n) == reverse(transpose(reshape(x[(k + 1):end], n, m)); dims = 1)
        @test_throws BoundsError plan(identity, (y, x), (m - 2, k))
    end
end
