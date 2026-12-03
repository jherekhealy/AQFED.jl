using CharFuncPricing
import AQFED.Random: AbstractSeq, AbstractRNGSeq

# Vanilla option (or any payoff on its dates) under the CGMY model with rate r and dividend yield q: the exponential Levy
# generator of pathgen.jl, exact at the dates. `n`, the former number of steps per year, is not needed and ignored.
function simulate(rng, model::CGMYParams{T}, r::T, q::T, spot::T, payoff::MCPayoff, nSim::Int, n::Int=0) where {T}
    dates = specificTimes(payoff)
    g = levyPathGen(DefaultCharFunc(model), spot, dates; driftCurve=ConstantRateCurve(r - q),
        discountCurve=ConstantRateCurve(r))
    seq = rng isa AbstractSeq ? rng : AbstractRNGSeq(rng, pathDims(g))
    return _meanStdErr(_payoffValues(g, payoff, seq, 0, nSim, discountFactor(g.disc, dates[end])))
end
