# Observed spot paths of Heston models, for payoffs that are evaluated outside AQFED: the spot at each specificTime, as an
# array of size nSim x length(specificTimes), a time of 0 filled with the spot. All by the scheme generator of pathgen.jl
# (without the Brownian bridge).
#
# observedPaths(rng, model, spot, times, timestepSize, start, nSim; method) dispatches on the model:
#   HestonModel        FullTruncation (default), QE, IVI, DVSS2X, Alfonsi2
#   DoubleHestonModel  full truncation

export hestonPaths, doubleHestonPaths, alfonsi2Paths, observedPaths, observedPathsVariance

function _positiveTimes(times::AbstractVector{<:Real})
    t = Float64.(times)
    issorted(t) || throw(ArgumentError("specificTimes must be sorted"))
    return t, filter(x -> x > 0.0, t)
end

function hestonPaths(
    rng,
    model::HestonModel,
    spot::Float64,
    specificTimes::AbstractVector{<:Real},
    timestepSize::Float64,
    start::Int,
    nSim::Int;
    method::PathGenerator=FullTruncation(),
)
    return observedPathsVariance(rng, model, spot, specificTimes, timestepSize, start, nSim; method=method)[1]
end

# Square root of the truncated variance. Zero without calling sqrt when v <= 0, so the derivative is zero there
# (sqrt(max(v, 0)) has an infinite derivative at zero that multiplies a zero partial, giving NaN under AD).
_sqrtpos(v) = v > 0 ? sqrt(v) : zero(v)

# Double Heston spot paths, full truncation: the scheme generator of pathgen.jl (without the bridge).
function doubleHestonPaths(rng, model::DoubleHestonModel, spot::Real, specificTimes::AbstractVector{<:Real},
    timestepSize::Float64, start::Int, nSim::Int)
    return _observed(rng, model, spot, specificTimes, timestepSize, start, nSim, FullTruncation())[1]
end

observedPaths(rng, model::HestonModel, spot::Real, times, timestepSize::Real, start::Int, nSim::Int; method::PathGenerator=FullTruncation()) =
    hestonPaths(rng, model, Float64(spot), times, Float64(timestepSize), start, nSim; method=method)

observedPaths(rng, model::DoubleHestonModel, spot::Real, times, timestepSize::Real, start::Int, nSim::Int; method::PathGenerator=FullTruncation()) =
    doubleHestonPaths(rng, model, spot, times, Float64(timestepSize), start, nSim)

# Alfonsi2 spot paths on specificTimes. The loop and the random number layout are those of the simulate method for
# GridConfig{Alfonsi2}: two dimensions per step, a Gaussian for the log spot and a uniform for the variance.
function alfonsi2PathsVariance(rng, model::HestonModel, spot::Float64, specificTimes::AbstractVector{<:Real},
    timestepSize::Float64, start::Int, nSim::Int)
    return _observed(rng, model, spot, specificTimes, timestepSize, start, nSim, Alfonsi2())
end

alfonsi2Paths(args...) = alfonsi2PathsVariance(args...)[1]

# Heston spot and variance paths at specificTimes for any path generator: FullTruncation, QE, IVI, DVSS2X (by the
# scheme generator of pathgen.jl, without the Brownian bridge) and Alfonsi2 (own loop). Two nSim x nTimes matrices.
observedPathsVariance(rng, model::HestonModel, spot::Real, specificTimes, timestepSize::Real, start::Int, nSim::Int;
    method::PathGenerator=FullTruncation()) =
    _observed(rng, model, spot, specificTimes, Float64(timestepSize), start, nSim, method)

# spot and auxiliary paths of the scheme generator (without the bridge) on specificTimes
function _observed(rng, model, spot::Real, specificTimes, timestepSize::Float64, start::Int, nSim::Int, method)
    times, positive = _positiveTimes(specificTimes)
    v0 = _v0s(model)
    if isempty(positive)
        return fill(Float64(spot), nSim, length(times)), fill(Float64(v0[1]), nSim, length(times))
    end
    g = schemePathGen(model, Float64(spot), times; dt=timestepSize, method=method, withBB=false)
    buf = pathBuffer(g, nSim)
    fillPaths!(buf, g, pathWorkspace(g), rng, start, nSim)
    return buf.S[:, :, 1], buf.V[:, :, 1]
end
