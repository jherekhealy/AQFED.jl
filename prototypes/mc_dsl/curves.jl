# Piecewise-constant short rate curve for the MC scripts. breaks are the right ends of the pieces (the last one Inf),
# rates the rate on each piece. discountFactor(c, t) = exp(-∫_0^t r(s) ds), as for the AQFED curves.
import AQFED.TermStructure: Curve, discountFactor

struct PiecewiseRateCurve <: Curve
    breaks::Vector{Float64}
    rates::Vector{Float64}
end

function discountFactor(c::PiecewiseRateCurve, t::Real)
    x = 0.0
    a = 0.0
    for (k, b) in enumerate(c.breaks)
        if t <= b
            return exp(-(x + c.rates[k] * (t - a)))
        end
        x += c.rates[k] * (b - a)
        a = b
    end
    return exp(-x)
end
