# Names used by the benchmark scripts, from the payoff language AQFED.PathLib. Run with --project=prototypes/mc_dsl,
# whose environment has Enzyme (reverse mode is the package extension AQFEDEnzymeExt).
import AQFED
import AQFED.PathLib
import .PathLib as NL
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, DoubleHestonModel, Curve, discountFactor, SVISection, VarianceSurfaceBySection,
    LocalVolatilityModel, ConstantRateCurve
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, ScrambledSobolSeq, Owen, ScramblingRngAdapter
import Random: seed!, Xoshiro
import ForwardDiff, Enzyme
using Statistics
using AQFED.PathLib: GenBlock, FormulaDiscount, blockBookValue, bookGradient, compileAny, evalAny, Book, newBlock,
    evalProducts!, blockRange, priceBook, validateBook, priceBookStats, blockValues!, priceSeparate, bufBytes,
    singleAssetBook, basketBook, dslCliquet, dslCliquetPricer, calibrationSeq, hestonGen, lvGen, Digital, Logistic,
    fillBook!
# local volatility model of a flat volatility, rate r and dividend yield q
flat(σ, r, q, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]),
    ConstantRateCurve(r - q), ConstantRateCurve(r))
# lognormal assets with a Ho-Lee rate (Hull-White without mean reversion) on the dates ds; corr: (rate, assets...)
hoLeeGen(spots, vols, r0, σr, corr, ds) = MC.blackPathGen(Float64.(spots), Float64.(vols), r0, zeros(length(spots)),
    corr[2:end, 2:end], ds; rate=MC.HullWhite1F(0.0, σr, ConstantRateCurve(r0)), rateCorrelation=corr[1, 2:end])
fill!(buf, src, ds, s, rows, n; seed, qmc) = PathLib.fillBook!(buf, src, ds, s, rows, n; seed=seed, qmc=qmc)
