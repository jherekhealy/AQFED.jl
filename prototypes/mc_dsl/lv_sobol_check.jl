# Scrambled Sobol: streamed LV basket paths against the stored paths of the same sequence, path by path.
include(joinpath(@__DIR__, "lv_basket.jl"))      # also runs the LV checks
import AQFED.MonteCarlo as MCm
n = 20_000
seed = 1234
spots = [100.0, 90.0]
corr = [1.0 0.5; 0.5 1.0]
models = [flat(0.2, 0.03, 0.0, 100.0), flat(0.25, 0.03, 0.0, 90.0)]
prod2 = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0)
ds2, _ = PL.compileProduct(prod2)
g = lvGen(models, spots, corr, ds2)
seqLV = PL.newSobolSeq(g.nd, n, seed)
obsLV = MCm.basketLVPaths(seqLV, models, spots, corr, ds2, 1 / 200, 0, n)
storedLV = LVBasket(spots, models[1].discountCurve, ds2, log.(obsLV))
_, _, qStored = PL.priceScalar(PL.Digital(), prod2, storedLV, n)
_, _, qStream = PL.priceStream(PL.Digital(), prod2, g, n; seed=seed, qmc=true, block=2048, nProducers=3, nConsumers=4)
println("LV Sobol, streamed vs stored: max |diff| per path ", maximum(abs.(qStored .- qStream)))
