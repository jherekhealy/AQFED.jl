# Names used by the benchmark scripts, from the library modules AQFED.PayoffLib (broadcast grammar) and AQFED.PathLib
# (per-path grammar). Run with --project=prototypes/mc_dsl, whose environment has Enzyme (reverse mode is the package
# extension AQFEDEnzymeExt).
import AQFED
import AQFED.PayoffLib, AQFED.PathLib
import .PayoffLib as PL
import .PathLib as NL
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, DoubleHestonModel, Curve, discountFactor, SVISection, VarianceSurfaceBySection,
    LocalVolatilityModel, ConstantRateCurve
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, ScrambledSobolSeq, Owen, ScramblingRngAdapter
import Random: seed!
import ForwardDiff, Enzyme
using Statistics
using AQFED.PayoffLib: HestonMC, hestonMC, hestonPrice, hestonGen, rawAutocall, LVBasket, lvPaths, lvPrice, lvGen
using AQFED.PathLib: GenBlock, FormulaDiscount, blockBookValue, bookGradient, compileAny, evalAny, Book, newBlock,
    evalProducts!, blockRange, priceBook, validateBook, priceBookStats, blockValues!, priceSeparate, bufBytes,
    singleAssetBook, basketBook, dslCliquet, dslCliquetPricer, calibrationSeq
flat(σ, r, q, spot) = PL.flat(σ, r, q, spot)
fill!(buf, src, ds, s, rows, n; seed, qmc) = PathLib.fillBook!(buf, src, ds, s, rows, n; seed=seed, qmc=qmc)
