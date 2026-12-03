# Naive parallel pricing: the paths are split into one range per thread, and each thread generates and evaluates its
# own blocks with its own buffer. Compared with the streaming engine (priceStream), same products, same path counts.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: HestonModel, ConstantRateCurve

function naivePrice(cfg, prod, src, nPaths; seed=1234, block=4 * PL.CHUNK)
    ds, entries = PL.compileProduct(prod)
    ng = length(ds); na = length(src.spots); nk = na + 2
    nT = Threads.nthreads()
    pvs = Vector{Float64}(undef, nPaths)
    Threads.@threads :static for t in 1:nT
        lo = (t - 1) * nPaths ÷ nT + 1
        hi = t * nPaths ÷ nT
        buf = PL.PathBlock(block, ng, na, src isa PL.Model ? nk : 0; nv=PL.auxWidth(src))
        s = lo - 1
        while s < hi
            rows = min(block, hi - s)
            PL.fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=false, bridge=true, nTotal=nPaths)
            pvs[s+1:s+rows] .= PL.evalBlock(cfg, prod, entries, src, buf, rows)
            s += rows
        end
    end
    return mean(pvs), pvs
end

obs = [0.25, 0.5, 0.75, 1.0]
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
ac = PL.autocall(obs=[0.25, 0.5, 0.75, 1.0], coupon=0.02, barrier=1.0)
wo = PL.worstOfAutocall(obs=collect(0.25:0.25:2.0), n=2, barrier=1.0, couponBarrier=0.9, coupon=0.04, protection=0.8)
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
hds, _ = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, hds)
n = 1_000_000
T = Threads.nthreads()
function timed(f)
    f()
    minimum(@elapsed(f()) for _ in 1:3)
end
tG_s = timed(() -> PL.priceStream(PL.Digital(), ac, gm, n))
tG_n = timed(() -> naivePrice(PL.Digital(), ac, gm, n))
println("threads=$T  Gaussian autocall 1e6:  stream ", round(tG_s, digits=3), " s   naive ", round(tG_n, digits=3), " s")
tW_s = timed(() -> PL.priceStream(PL.Digital(), wo, gm, n))
tW_n = timed(() -> naivePrice(PL.Digital(), wo, gm, n))
println("threads=$T  worst-of 1e6:            stream ", round(tW_s, digits=3), " s   naive ", round(tW_n, digits=3), " s")
tH_s = timed(() -> PL.priceStream(PL.Digital(), ac, hg, n))
tH_n = timed(() -> naivePrice(PL.Digital(), ac, hg, n))
println("threads=$T  Heston autocall 1e6:     stream ", round(tH_s, digits=3), " s   naive ", round(tH_n, digits=3), " s")
_, _, pS = PL.priceStream(PL.Digital(), ac, gm, n)
mN, pN = naivePrice(PL.Digital(), ac, gm, n)
println("check Gaussian: max path diff ", maximum(abs.(pS .- pN)))
_, _, pS2 = PL.priceStream(PL.Digital(), ac, hg, n)
mN2, pN2 = naivePrice(PL.Digital(), ac, hg, n)
println("check Heston: max path diff ", maximum(abs.(pS2 .- pN2)), "   means ", mS2, " ", mN2)
