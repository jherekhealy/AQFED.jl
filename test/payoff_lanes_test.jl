# Evaluation on lanes (W paths at a time, date by date) against the per-path engine: the same values, bit for bit, on
# the library products and on several generators; @lanes for rules with branches; the fallback; prices and gradients.
module PayoffLanesTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
import AQFED.PathLib: Product, on, set, pay, terminate, above, @lanes, lanesOK, evalLanes!, evalPaths!, blockValues!
import AQFED.TermStructure: HestonModel, ConstantRateCurve, LocalVolatilityModel, SVISection, VarianceSurfaceBySection

flat(σ, s) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, s)], [1.0]), 0.02, 0.0)
corr3 = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0]
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.01))

# the values of every product of the book on one block, per path and on lanes (rows not a multiple of the width)
function drift(book, g, rows, cfg; seed=7, qmc=true)
    buf = newBlock(g, length(book.ds), rows)
    fillBook!(buf, g, book.ds, 0, rows, rows; seed=seed, qmc=qmc)
    out = []
    for (k, p) in enumerate(book.prods)
        ok = lanesOK(p, g.spots; cfg=cfg)
        a = blockValues!(zeros(rows), cfg, p, book.entries[k], g, buf, rows, false)
        b = ok ? blockValues!(zeros(rows), cfg, p, book.entries[k], g, buf, rows, true) : a
        push!(out, (ok, maximum(abs.(a .- b)), isequal(a, b)))
    end
    return out
end

@testset "Lanes give the per-path values exactly" begin
    single, basket = Book(singleAssetBook()), Book(basketBook())
    gens = [("lognormal", single, MC.blackPathGen([100.0], [0.2], 0.03, [0.01], ones(1, 1), single.ds)),
        ("lognormal, Hull-White rates", single, MC.blackPathGen([100.0], [0.2], 0.03, [0.01], ones(1, 1), single.ds;
            rate=MC.HullWhite1F(0.1, 0.015, ConstantRateCurve(0.03)), rateCorrelation=[0.4])),
        ("Heston DVSS2X (likelihood ratio weights)", single, hestonGen(hm, 100.0, single.ds; method=MC.DVSS2X())),
        ("3 lognormal assets", basket, MC.blackPathGen(fill(100.0, 3), [0.2, 0.25, 0.3], 0.03, zeros(3), corr3, basket.ds)),
        ("local vol basket", basket, lvGen([flat(0.2, 100.0), flat(0.25, 100.0), flat(0.3, 100.0)], fill(100.0, 3), corr3, basket.ds))]
    for (name, book, g) in gens, cfg in (Digital(), Logistic(0.01)), (rows, qmc) in ((1003, true), (517, false))
        res = drift(book, g, rows, cfg; qmc=qmc)
        nl = count(r -> r[1], res)
        println(rpad(name, 42), rpad(typeof(cfg), 10), " rows $rows: $nl of $(length(res)) products on lanes, max |lanes - per path| ",
            maximum(r -> r[2], res))
        @test nl == length(res)                     # every library product runs on lanes
        @test all(r -> r[3], res)                   # bit for bit
    end
end

# The accumulator with branches, three ways: `if` (per path only), the same rules under @lanes (masks), and without
# branches (above). All give the same values; the first falls back to the per-path engine.
K, B = 100.0, 110.0
accrual = collect(1:52) ./ 52
payDates = collect(1:12) ./ 12
accIf = Product(state=(Q=0.0,), rules=[
    on(accrual) do st, m
        if m.S >= K
            set(Q = st.Q + 1200)
        else
            set(Q = st.Q + 600)
        end
    end,
    on(accrual) do st, m
        if m.S >= B
            pay(m.payDate, st.Q * (m.S - K)), terminate(1.0)
        end
    end,
    on(payDates) do st, m
        set(Q = 0.0), pay(m.payDate, st.Q * (m.S - K))
    end])
accLanes = Product(state=(Q=0.0,), rules=@lanes [
    on(accrual) do st, m
        if m.S >= K
            set(Q = st.Q + 1200)
        else
            set(Q = st.Q + 600)
        end
    end,
    on(accrual) do st, m
        if m.S >= B
            pay(m.payDate, st.Q * (m.S - K)), terminate(1.0)
        end
    end,
    on(payDates) do st, m
        set(Q = 0.0), pay(m.payDate, st.Q * (m.S - K))
    end])
accAbove = Product(state=(Q=0.0,), rules=[
    on(accrual) do st, m
        set(Q = st.Q + 600 + 600 * above(m, m.S, K))
    end,
    on(accrual) do st, m
        out = above(m, m.S, B)
        pay(m.payDate, out * st.Q * (m.S - K)), terminate(out)
    end,
    on(payDates) do st, m
        set(Q = 0.0), pay(m.payDate, st.Q * (m.S - K))
    end])
# a ternary on a path value, a state tuple, an elseif chain and a branch that is left alone (it assigns)
memory = Product(state=(missed=0.0, hist=(0.0, 0.0)), rules=@lanes [on([0.25, 0.5, 0.75, 1.0]) do st, m
    if m.S >= 105.0
        pay(m.t, 2.0 * (1 + st.missed)), set(missed=0.0, hist=(st.hist[2], m.S))
    elseif m.S >= 95.0
        set(missed=st.missed + 1)
    else
        set(missed=st.missed + 1, hist=(st.hist[2], m.S >= 80.0 ? m.S : 80.0)), terminate(m.isLast ? 1.0 : 0.0)
    end
end])
assigns = Product(rules=@lanes [on(1.0) do st, m
    x = 0.0
    if m.S >= K
        x = m.S - K
    end
    pay(1.0, x)
end])

@testset "Rules with branches: if, @lanes, above" begin
    bk = Book([accIf, accLanes, accAbove, memory, assigns])
    g = MC.blackPathGen([100.0], [0.25], 0.03, [0.0], ones(1, 1), bk.ds)
    ok = [lanesOK(p, [100.0]) for p in bk.prods]
    @test ok == [false, true, true, true, false]
    rows = 2045
    buf = newBlock(g, length(bk.ds), rows)
    fillBook!(buf, g, bk.ds, 0, rows, rows; seed=3, qmc=true)
    v(k, lanes) = blockValues!(zeros(rows), Digital(), bk.prods[k], bk.entries[k], g, buf, rows, lanes)
    @test isequal(v(2, true), v(1, false))           # @lanes on lanes = the `if` rules per path
    @test isequal(v(2, false), v(1, false))          # @lanes per path = the `if` rules per path
    @test isequal(v(3, true), v(3, false))
    @test maximum(abs.(v(3, false) .- v(1, false))) < 1e-9 * maximum(abs.(v(1, false)))   # above: the same payoff
    @test isequal(v(4, true), v(4, false))
    m1, _ = priceBook(bk, g, 2^14; lanes=true)
    m0, _ = priceBook(bk, g, 2^14; lanes=false)
    @test isequal(m1, m0)                            # the fallback keeps the products that cannot run on lanes
    s1 = priceBookStats(bk, g, 2^14; lanes=true)
    s0 = priceBookStats(bk, g, 2^14; lanes=false)
    @test isequal(s1[1], s0[1]) && isequal(s1[2], s0[2])
end

@testset "Gradients on lanes" begin
    bk = Book([NL.asian(obs=collect(1:12) ./ 12, strike=100.0), accAbove])
    mk = θ -> MC.blackPathGen([θ[1]], [θ[2]], 0.03, [0.0], ones(1, 1), bk.ds)
    for cfg in (Digital(), Logistic(0.01))
        v1, g1, _ = bookGradient(mk, [100.0, 0.25], bk, 2^12; mode=:forward, cfg=cfg, lanes=true)
        v0, g0, _ = bookGradient(mk, [100.0, 0.25], bk, 2^12; mode=:forward, cfg=cfg, lanes=false)
        @test v1 == v0
        @test g1 == g0
        Base.get_extension(AQFED, :AQFEDEnzymeExt) === nothing && continue
        r1 = bookGradient(mk, [100.0, 0.25], bk, 2^12; mode=:reverse, cfg=cfg, lanes=true)
        @test r1[1] ≈ v0 rtol = 1e-14                  # blocks of 64 paths, not 1024: another order of the sums
        @test isapprox(r1[2], g0; rtol=1e-12)        # reverse on lanes = forward mode
    end
    # A rule that pays and sets the state with the smoothed indicator: Enzyme lost the derivative carried by the state
    # when the step of a rule was a call in the per-path loop, not inlined (the gradient was off by 50%).
    Base.get_extension(AQFED, :AQFEDEnzymeExt) === nothing && return
    twoDates = Book([Product(state=(a=1.0,), rules=[on([0.5, 1.0]) do st, m
        out = above(m, m.S, B)
        set(a = st.a * (1 - out)), pay(m.payDate, st.a * out * (m.S - K))
    end])])
    mk2 = θ -> MC.blackPathGen([θ[1]], [θ[2]], 0.03, [0.0], ones(1, 1), twoDates.ds)
    f = bookGradient(mk2, [100.0, 0.25], twoDates, 2^12; mode=:forward, cfg=Logistic(0.01))[2]
    @test isapprox(bookGradient(mk2, [100.0, 0.25], twoDates, 2^12; mode=:reverse, cfg=Logistic(0.01), lanes=true)[2], f; rtol=1e-12)
    @test isapprox(bookGradient(mk2, [100.0, 0.25], twoDates, 2^12; mode=:reverse, cfg=Logistic(0.01), lanes=false)[2], f; rtol=1e-12)
end
end
