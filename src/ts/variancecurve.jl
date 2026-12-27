export VarianceCurve, ConstantVarianceCurve, InterpolatedVarianceCurve, variance

"""
Forward variance as a function of time, for the rough volatility models: a curve `c` is called as a function, `c(t)`.
"""
abstract type VarianceCurve end

(c::VarianceCurve)(t) = variance(c, t)

struct ConstantVarianceCurve{T} <: VarianceCurve
    v0::T
end

variance(c::ConstantVarianceCurve, t) = c.v0

"""
    InterpolatedVarianceCurve(times, variances)

Monotone cubic interpolation of `variances`, positive between positive values, constant before the first and after the last time.
"""
struct InterpolatedVarianceCurve{TX,T} <: VarianceCurve
    pp::PPInterpolation.PP{3,T,TX}
end

InterpolatedVarianceCurve(times::AbstractVector, variances::AbstractVector) =
    InterpolatedVarianceCurve(makeCubicPP(times, variances, HuynRational()))

variance(c::InterpolatedVarianceCurve, t) = c.pp(clamp(t, c.pp.x[1], c.pp.x[end]))
