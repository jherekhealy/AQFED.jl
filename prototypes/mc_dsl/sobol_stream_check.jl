# Scrambled Sobol: streamed Heston and LV paths against the stored paths of the same sequence, path by path.
include(joinpath(@__DIR__, "heston_adapter.jl"))
include(joinpath(@__DIR__, "lv_basket.jl"))
include(joinpath(@__DIR__, "curves.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve, LocalVolatilityModel, VarianceSurfaceBySection, SVISection
import AQFED.MonteCarlo as MCm
using Statistics

obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
n = 20_000
seed = 1234
ds, _ = PL.compileProduct(ac)

# Heston, one asset
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
hg = hestonGen(hm, 100.0, ds)
seqFull = PL.newSobolSeq(hg.nd, n, seed)
S, V = MCm.observedPathsVariance(seqFull, hm, 100.0, ds, 1 / 200, 0, n)
stored = HestonMC([100.0], hm.discountCurve, ds, log.(reshape(S, n, length(ds), 1)), reshape(V, n, length(ds), 1))
_, _, pStored = PL.priceScalar(PL.Digital(), ac, stored, n)
_, _, pStream = PL.priceStream(PL.Digital(), ac, hg, n; seed=seed, qmc=true, block=2048, nProducers=3, nConsumers=4)
println("Heston Sobol, streamed vs stored: max |diff| per path ", maximum(abs.(pStored .- pStream)))

# LV basket, two assets
spots = [100.0, 90.0]
corr = [1.0 0.5; 0.5 1.0]
flat(σ, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]),
    ConstantRateCurve(0.03), ConstantRateCurve(0.03))
models = [flat(0.2, 100.0), flat(0.25, 90.0)]
prod2 = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0)
ds2, _ = PL.compileProduct(prod2)
g = lvGen(models, spots, corr, ds2)
seqLV = PL.newSobolSeq(g.nd, n, seed)
obsLV = MCm.basketLVPaths(seqLV, models, spots, corr, ds2, 1 / 200, 0, n)
storedLV = PL.PayoffLib === nothing ? nothing : LVBasket(spots, models[1].discountCurve, ds2, log.(obsLV))
_, _, qStored = PL.priceScalar(PL.Digital(), prod2, storedLV, n)
_, _, qStream = PL.priceStream(PL.Digital(), prod2, g, n; seed=seed, qmc=true, block=2048, nProducers=3, nConsumers=4)
println("LV Sobol, streamed vs stored: max |diff| per path ", maximum(abs.(qStored .- qStream)))
