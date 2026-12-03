# Timing: block engine (price, threaded over chunks), buffered engine (priceFast) and the streaming engine, 1e6 paths.
include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using Statistics

obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
n = 1_000_000

function timeit(label, f)
    f()                                  # warm up (compilation)
    t = @elapsed mu = f()[1]
    println(rpad(label, 40), round(t, digits=2), " s   (", round(1e9 * t / n, digits=0), " ns per path)   mean ", round(mu, digits=4))
end

println("Gaussian, two assets, autocall, $n paths, threads: ", Threads.nthreads())
timeit("block engine price", () -> PL.price(PL.Digital(), ac, gm, n))
timeit("buffered engine priceFast", () -> PL.priceFast(PL.Digital(), ac, gm, n))
for (p, c) in ((4, 10), (7, 7), (10, 4))
    timeit("stream producers=$p consumers=$c", () -> PL.priceStream(PL.Digital(), ac, gm, n; nProducers=p, nConsumers=c))
end

println("Heston, one asset, autocall, $n paths")
ds, _ = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, ds)
for (p, c) in ((4, 10), (7, 7))
    timeit("stream producers=$p consumers=$c", () -> PL.priceStream(PL.Digital(), ac, hg, n; nProducers=p, nConsumers=c))
end
