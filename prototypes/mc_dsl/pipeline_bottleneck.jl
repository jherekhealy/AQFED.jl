# Where the streaming pipeline spends its time. Per-stage serial costs (generation, evaluation, garbage collection)
# for several block sizes, then the pipeline at the full thread count with a few task splits.
include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using Statistics
obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
hds, entries = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, hds)
n = 1_000_000
T = Threads.nthreads()

# serial cost of one block: generation, evaluation, and the garbage collection inside evaluation
function stages(src, block)
    ds, ents = PL.compileProduct(ac)
    ng = length(ds); na = length(src.spots); nk = na + 2
    buf = PL.PathBlock(block, ng, na, src isa PL.Model ? nk : 0; nv=PL.auxWidth(src))
    nb = cld(n ÷ 8, block)                      # sample 1/8 of the paths
    gen() = (for b in 1:nb
        PL.fillPaths!(buf, src, ds, (b - 1) * block, block; seed=1234, qmc=false, bridge=true, nTotal=n)
    end)
    ev() = (for b in 1:nb
        PL.evalBlock(PL.Digital(), ac, ents, src, buf, block)
    end)
    gen(); ev()
    tg = minimum(@elapsed(gen()) for _ in 1:2)
    te = minimum(@elapsed(ev()) for _ in 1:2)
    tev = @timed ev()
    return tg / (nb * block) * 1e9, te / (nb * block) * 1e9, tev.gctime / max(tev.time, 1e-12)
end

for (name, src) in (("Gaussian", gm), ("Heston", hg))
    for block in (1024, 4096, 16384, 65536)
        g, e, gcf = stages(src, block)
        println("serial $name block=$block  generate ", round(g, digits=0), " ns/path   evaluate ",
            round(e, digits=0), " ns/path   gc fraction ", round(gcf, digits=2))
        flush(stdout)
    end
end

# pipeline at T threads with block sizes and splits
for (name, src) in (("Gaussian", gm), ("Heston", hg))
    P0 = name == "Gaussian" ? max(1, T ÷ 4) : max(1, T ÷ 2)
    for block in (4096, 16384, 65536), P in unique([max(1, P0 ÷ 2), P0, max(1, T ÷ 2)])
        Q = max(1, T - P)
        PL.priceStream(PL.Digital(), ac, src, 50_000; block=block, nProducers=P, nConsumers=Q)
        t = minimum(@elapsed(PL.priceStream(PL.Digital(), ac, src, n; block=block, nProducers=P, nConsumers=Q)) for _ in 1:2)
        println("pipeline $name threads=$T block=$block producers=$P consumers=$Q  time ", round(t, digits=3), " s")
        flush(stdout)
    end
end
