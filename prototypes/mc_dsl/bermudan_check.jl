# Bermudan basket: the one-date case equals the European basket, and the Bermudan is above the European.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: ConstantBlackModel

r, nPaths = 0.03, 40_000
spots, vols = [100.0, 90.0], [0.2, 0.25]
corr = [1.0 0.0 0.0; 0.0 1.0 0.5; 0.0 0.5 1.0]
model = PL.assetModel(spots, vols, r, 0.0, corr)   # flat lognormal basket
K = 95.0
# 1. One exercise date at T: the Bermudan value is the European basket on the second half of the same paths
eur = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=K)
bd1 = PL.bermudanBasket(exDates=[1.0], weights=[0.5, 0.5], strike=K)
pBer, seBer = PL.priceBermudan(bd1, model, nPaths)
_, _, pvs = PL.priceScalar(PL.Digital(), eur, model, nPaths)
println("European on the pricing half: ", round(mean(pvs[nPaths÷2+1:end]), digits=4), "   Bermudan with one date: ", round(pBer, digits=4), " +- ", round(seBer, digits=4))
# 2. Bermudan put with quarterly exercise, against AQFED's Longstaff-Schwartz on the same model
exDates = [0.25, 0.5, 0.75, 1.0]
bdP = PL.bermudanBasket(exDates=exDates, weights=[0.5, 0.5], strike=K, isCall=false)
pB, seB = PL.priceBermudan(bdP, model, nPaths)
eurP = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=K)
println("Bermudan basket put (4 dates): ", round(pB, digits=4), " +- ", round(seB, digits=4))
# European put (one date) and the AQFED Longstaff-Schwartz on the same flat model: the put is ConstantBlackModel(vol, r, 0)
eurPut, seEurPut = PL.priceBermudan(PL.bermudanBasket(exDates=[1.0], weights=[0.5, 0.5], strike=K, isCall=false), model, nPaths)
println("European basket put: ", round(eurPut, digits=4), " +- ", round(seEurPut, digits=4))
import AQFED.MonteCarlo: simulateLongstaffSchwartz, BermudanBasketOption
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
aqModels = [ConstantBlackModel(vols[1], r, 0.0), ConstantBlackModel(vols[2], r, 0.0)]
aqCorr = [1.0 0.5; 0.5 1.0]
aqPayoff = BermudanBasketOption(false, K, [0.5, 0.5], exDates; fixings=[1.0, 1.0])   # raw basket, as the DSL
aqPrice, aqErr = simulateLongstaffSchwartz(AbstractRNGSeq(Chacha8SIMD(), 4 * 2), aqModels, spots, aqCorr, aqPayoff, 8192, 2nPaths, 0.25)
println("AQFED Longstaff-Schwartz, same model and dates: ", round(aqPrice, digits=4), " +- ", round(aqErr, digits=4))
