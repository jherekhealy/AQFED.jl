# Evaluation on lanes against the per-path engine (library PathLib).
#   1. pure evaluation: a model that costs nothing (each worker fills one block once and evaluates it over and over),
#      1 thread and all threads
#   2. end to end (generation + evaluation, priceBookStats) on a cheap model (lognormal) and on Heston
#   3. gradients (ForwardDiff, Enzyme)
# Run: julia --project=prototypes/mc_dsl -t 14 prototypes/mc_dsl/lanes_bench.jl
using AQFED, Printf, Statistics, Enzyme
import AQFED.MonteCarlo as MC
import AQFED.PathLib as NL
using AQFED.PathLib: Product, on, set, pay, terminate, above, @lanes, Book, newBlock, fillBook!, blockValues!, lanesFlags,
    priceBookStats, bookGradient, hestonGen, singleAssetBook, basketBook, Digital, Logistic
import AQFED.TermStructure: HestonModel, ConstantRateCurve

const NT = Threads.nthreads()
const BLOCK = 4096

# the accumulator three ways
const K, B = 100.0, 110.0
const accrual = collect(1:52) ./ 52
const payDates = collect(1:12) ./ 12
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

# pure evaluation: nT workers, each with its own filled block, evaluate n paths in all (n / BLOCK blocks)
function pureEval(book, g, n, nT, lanes)
    flags = lanesFlags(book, g; mode=lanes)
    bufs = [newBlock(g, length(book.ds), BLOCK) for _ in 1:nT]
    for (i, b) in enumerate(bufs)
        fillBook!(b, g, book.ds, (i - 1) * BLOCK, BLOCK, nT * BLOCK; seed=1, qmc=false)
    end
    nb = cld(n, BLOCK)
    counter = Threads.Atomic{Int}(0)
    t = @elapsed @sync for i in 1:nT
        Threads.@spawn begin
            pv = zeros(BLOCK)
            s = 0.0
            while Threads.atomic_add!(counter, 1) < nb
                for k in eachindex(book.prods)
                    s += sum(blockValues!(pv, Digital(), book.prods[k], book.entries[k], g, bufs[i], BLOCK, flags[k]))
                end
            end
            s
        end
    end
    return t
end
best(f, r=7) = (f(); median([f() for _ in 1:r]))     # median: the timings with all threads are noisy

single = Book(singleAssetBook())
basket = Book(basketBook())
corr3 = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0]
gS = MC.blackPathGen([100.0], [0.2], 0.03, [0.01], ones(1, 1), single.ds)
gB = MC.blackPathGen(fill(100.0, 3), [0.2, 0.25, 0.3], 0.03, zeros(3), corr3, basket.ds)
accBooks = [(name, Book([p])) for (name, p) in (("accumulator, if", accIf), ("accumulator, @lanes", accLanes),
    ("accumulator, above", accAbove))]
gA = MC.blackPathGen([100.0], [0.25], 0.03, [0.0], ones(1, 1), accBooks[1][2].ds)
asianB = Book([NL.asian(obs=collect(1:12) ./ 12, strike=100.0)])
gAs = MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), asianB.ds)
cliqB = Book([NL.cliquet(obs=collect(1:12) ./ 12, localCap=0.05, localFloor=-0.05, cap=0.4, floor=0.0, strike=0.0)])
gC = MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), cliqB.ds)
autoB = Book([NL.autocall(obs=collect(1:24) ./ 12, coupon=0.05 / 12, barrier=1.0)])
gAu = MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), autoB.ds)

cases = [("Asian, 12 dates", asianB, gAs), ("cliquet, 12 dates", cliqB, gC), ("autocall, 24 dates", autoB, gAu),
    (accBooks[1]..., gA), (accBooks[2]..., gA), (accBooks[3]..., gA),
    ("32 one-asset products", single, gS), ("23 three-asset products", basket, gB)]

println("1. Pure evaluation (paths generated once), ns per path and product")
@printf("%-26s %7s %8s %8s %8s %9s %8s %8s\n", "", "lanes", "1 thr", "", "", "$NT thr", "", "")
@printf("%-26s %7s %8s %8s %8s %9s %8s %8s\n", "book", "", "path", "lanes", "gain", "path", "lanes", "gain")
for (name, book, g) in cases
    K_ = length(book.prods)
    nl = count(lanesFlags(book, g))
    n1 = 2^18 ÷ K_ * 4
    nn = n1 * NT
    r = [best(() -> pureEval(book, g, nT == 1 ? n1 : nn, nT, l)) / ((nT == 1 ? n1 : nn) * K_) for nT in (1, NT) for l in (false, true)]
    @printf("%-26s %3d/%-3d %8.2f %8.2f %7.2fx %9.3f %8.3f %7.2fx\n", name, nl, K_, 1e9r[1], 1e9r[2], r[1] / r[2],
        1e9r[3], 1e9r[4], r[3] / r[4])
end

println("\n2. End to end (priceBookStats: generation + evaluation), ns per path")
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.01))
e2e = [("32 one-asset, lognormal", single, gS), ("23 three-asset, lognormal", basket, gB),
    ("Asian, lognormal", asianB, gAs), ("accumulator above, lognormal", accBooks[3][2], gA),
    ("32 one-asset, Heston DVSS2X", single, hestonGen(hm, 100.0, single.ds; method=MC.DVSS2X()))]
@printf("%-30s %8s %8s %8s %8s %8s %8s\n", "book", "1 thr", "lanes", "gain", "$NT thr", "lanes", "gain")
for (name, book, g) in e2e
    n = 2^18
    f(nT, l) = best(() -> @elapsed(priceBookStats(book, g, n; nT=nT, lanes=l)), 3) / n
    r = [f(nT, l) for nT in (1, NT) for l in (false, true)]
    @printf("%-30s %8.1f %8.1f %7.2fx %8.1f %8.1f %7.2fx\n", name, 1e9r[1], 1e9r[2], r[1] / r[2], 1e9r[3], 1e9r[4], r[3] / r[4])
end

println("\n3. Gradients (Asian + accumulator above, 2 inputs, Logistic), ns per path")
gb = Book([NL.asian(obs=collect(1:12) ./ 12, strike=100.0), accAbove])
mk = θ -> MC.blackPathGen([θ[1]], [θ[2]], 0.03, [0.0], ones(1, 1), gb.ds)
@printf("%-22s %6s %4s %9s %9s %7s\n", "mode", "block", "nT", "path", "lanes", "gain")
for (mode, blk) in ((:forward, 1024), (:reverse, 64), (:reverse, 512), (:reverse, 4096)), nT in (1, NT)
    n = 2^16
    f(l) = best(() -> @elapsed(bookGradient(mk, [100.0, 0.25], gb, n; mode=mode, block=blk, nT=nT, cfg=Logistic(0.01), lanes=l)), 3) / n
    a, b = f(false), f(true)
    @printf("%-22s %6d %4d %9.1f %9.1f %6.2fx\n", mode, blk, nT, 1e9a, 1e9b, a / b)
end
