# Streaming engine (PL.priceStream) against the existing engines, path by path, for the Gaussian and Heston models.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: HestonModel, ConstantRateCurve

obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
bc = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0)
n = 40_000

println("-- Gaussian model, two assets")
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
for (name, prod) in (("autocall", ac), ("basket call", bc)), qmc in (false, true)
    mu0, se0, p0 = PL.price(PL.Digital(), prod, gm, n; qmc=qmc, threaded=false)
    mu1, se1, p1 = PL.priceStream(PL.Digital(), prod, gm, n; qmc=qmc, block=2048, nProducers=3, nConsumers=4)
    println(rpad("$name qmc=$qmc", 26), "max |diff| per path ", maximum(abs.(p0 .- p1)), "   mean ", round(mu1, digits=4), " vs ", round(mu0, digits=4))
end

println("-- Heston, one asset (stored paths vs streamed blocks)")
r = 0.03
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
ds, _ = PL.compileProduct(ac)
stored = hestonMC(hm, 100.0, ds, n)
mu0, se0, p0 = PL.priceScalar(PL.Digital(), ac, stored, n)
hg = hestonGen(hm, 100.0, ds)
mu1, se1, p1 = PL.priceStream(PL.Digital(), ac, hg, n; block=2048, nProducers=3, nConsumers=4)
println("autocall: stored ", round(mu0, digits=4), " +- ", round(se0, digits=4), "   streamed ", round(mu1, digits=4), " +- ", round(se1, digits=4), "   within 4 se: ", abs(mu0 - mu1) < 4 * sqrt(se0^2 + se1^2))
