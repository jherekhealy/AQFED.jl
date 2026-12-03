# Complex path-dependent exotics on the parallel pipeline: a two-asset worst-of autocall (Gaussian model) and a KIKO
# call (Heston). Checks: the streamed paths equal the serial and stored paths, and the timing at this thread count.
include(joinpath(@__DIR__, "heston_adapter.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
import AQFED.MonteCarlo as MCm
using Statistics

# ---- Gaussian: worst-of autocall, two assets, quarterly for two years
obsW = collect(0.25:0.25:2.0)
wo = PL.worstOfAutocall(obs=obsW, n=2, barrier=1.0, couponBarrier=0.9, coupon=0.04, protection=0.8)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
nW = 40_000
for qmc in (false, true)
    _, _, p0 = PL.price(PL.Digital(), wo, gm, nW; qmc=qmc, threaded=false)
    _, _, p1 = PL.priceStream(PL.Digital(), wo, gm, nW; qmc=qmc, block=2048)
    println("worst-of autocall qmc=$qmc: max |streamed - serial| per path = ", maximum(abs.(p0 .- p1)),
        "   mean ", round(mean(p1), digits=5))
end

# ---- Heston: KIKO call, quarterly for one year, down-and-in at 85, up-and-out at 115
obsK = collect(0.25:0.25:1.0)
kk = PL.kiko(obs=obsK, K=100.0, kiLevel=85.0, kiDir=:down, koLevel=115.0, koDir=:up, kind=:call)
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
dsK, _ = PL.compileProduct(kk)
hg = hestonGen(hm, 100.0, dsK)
nK = 40_000
seed = 1234
seq = PL.newSobolSeq(hg.nd, nK, seed)
S, V = MCm.observedPathsVariance(seq, hm, 100.0, dsK, 1 / 200, 0, nK)
stored = HestonMC([100.0], hm.discountCurve, dsK, log.(reshape(S, nK, length(dsK), 1)), reshape(V, nK, length(dsK), 1))
_, _, pStored = PL.priceScalar(PL.Digital(), kk, stored, nK)
_, _, pStream = PL.priceStream(PL.Digital(), kk, hg, nK; seed=seed, qmc=true, block=2048)
println("KIKO Heston Sobol: max |streamed - stored| per path = ", maximum(abs.(pStored .- pStream)), "   mean ", round(mean(pStream), digits=5))
mu, se, _ = PL.priceStream(PL.Digital(), kk, hg, nK; seed=7)
muS, seS, _ = PL.priceScalar(PL.Digital(), kk, hestonMC(hm, 100.0, dsK, nK), nK)
println("KIKO Heston pseudo: streamed ", round(mu, digits=4), " +- ", round(se, digits=4), "   stored ", round(muS, digits=4), " +- ", round(seS, digits=4),
    "   within 4 se: ", abs(mu - muS) < 4 * sqrt(se^2 + seS^2))

# ---- timing at this thread count
nT = 1_000_000
PL.priceStream(PL.Digital(), kk, hg, 20_000)
tK = @elapsed PL.priceStream(PL.Digital(), kk, hg, nT)
tW = @elapsed PL.priceStream(PL.Digital(), wo, gm, nT)
println("threads=", Threads.nthreads(), "  KIKO Heston 1e6 paths ", round(tK, digits=3), " s   worst-of Gaussian 1e6 paths ", round(tW, digits=3), " s")
