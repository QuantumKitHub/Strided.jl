using Strided

# Keep sizes and permutations dynamic across the call boundary.
scaleadd(x, y) = 2x - y
Base.@noinline planned!(plan, dst, src) = @inbounds plan(
    scaleadd, (parent(dst), parent(src), parent(dst)),
    (Strided.offset(dst), Strided.offset(src), Strided.offset(dst))
)
Base.@noinline checked!(plan, dst, src) = plan(
    scaleadd, (parent(dst), parent(src), parent(dst)),
    (Strided.offset(dst), Strided.offset(src), Strided.offset(dst))
)
Base.@noinline direct!(dst, src) = map!(scaleadd, dst, src, dst)

function time_tiny(run, repeats = 20000)
    run(1)
    return minimum(1:7) do _
        start = time_ns()
        for i in 1:repeats
            run(1 + (i & 1))
        end
        (time_ns() - start) / repeats
    end
end

function bench_tiny(dims)
    p = (5, 4, 3, 2, 1)
    inputs = ntuple(i -> rand(dims..., 2), 2)
    outputs = ntuple(i -> zeros(reverse(dims)..., 2), 2)
    block(a, i) = StridedView(selectdim(a, 6, i))
    dst = ntuple(i -> block(outputs[i], i), 2)
    aligned = ntuple(i -> permutedims(block(inputs[i], i), p), 2)
    plan = Strided.MapPlan(dst[1], aligned[1], dst[1])
    direct = time_tiny(i -> direct!(dst[i], aligned[i]))
    checked = time_tiny(i -> checked!(plan, dst[i], aligned[i]))
    planned = time_tiny(i -> planned!(plan, dst[i], aligned[i]))
    return println(
        dims, "  map! ", round(direct; digits = 1), " ns  checked ",
        round(checked; digits = 1), " ns  @inbounds ",
        round(planned; digits = 1), " ns  ", Base.summarysize(plan), " bytes"
    )
end

foreach(
    bench_tiny, [
        (2, 1, 1, 1, 2), (3, 1, 2, 1, 1),
        (1, 3, 1, 1, 1), (1, 1, 1, 13, 1), (2, 1, 2, 1, 2), (4, 1, 1, 1, 4),
        (16, 1, 1, 1, 1), (2, 2, 2, 2, 2), (3, 1, 1, 1, 11), (4, 4, 4, 4, 4),
    ]
)
