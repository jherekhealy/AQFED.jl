include(joinpath(@__DIR__, "compare.jl"))
function runStep2simd!(f::F, sts::Vector{NT}, sc, model, pv, g, t) where {F,NT}
    logS = sc.logS
    @inbounds @simd for p in eachindex(sts)
        st, pays = f(sts[p], exp(logS[p, g]))
        sts[p] = st
        for (T, a) in pays
            pv[p] += a * dfScalar(model, sc, p, g, t, T)
        end
    end
    return nothing
end
function price2simd(prod::Prod2, model, nPaths::Integer; seed::Integer=1234)
    ds = [t for (t, _) in prod.steps]
    ng = length(ds)
    C = MCDSL.CHUNK
    sc = MCDSL.allocScenarios(model, C, ng)
    Z = zeros(C, ng, 3)
    pvs = Vector{Float64}(undef, nPaths)
    for c in 1:cld(nPaths, C)
        rng = Xoshiro(seed + 1_000_003 * c)
        randn!(rng, Z)
        MCDSL.generate!(model, sc, Z, ds)
        sts = [prod.init for _ in 1:C]
        pv = zeros(C)
        for (g, (t, f)) in enumerate(prod.steps)
            runStep2simd!(f, sts, sc, model, pv, g, t)
        end
        first = (c - 1) * C + 1
        last = min(c * C, nPaths)
        pvs[first:last] = pv[1:last-first+1]
    end
    return pvs
end
m = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
n = 100_000
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
p2 = autocall2(obs, coupon=0.05, barrier=1.0)
price2(p2, m, 1024); price2simd(p2, m, 1024)
t_plain = minimum([@elapsed price2(p2, m, n) for _ in 1:3])
t_simd = minimum([@elapsed price2simd(p2, m, n) for _ in 1:3])
println("option2 autocall plain: ", round(Int, 1e9*t_plain/n), " ns/path, simd: ", round(Int, 1e9*t_simd/n), " ns/path")
println("same result: ", price2(p2, m, 5000) == price2simd(p2, m, 5000))
