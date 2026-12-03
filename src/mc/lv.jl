import AQFED.Math: norminv
import Random: rand!, randn!, rand, randn
using Statistics
import AQFED.TermStructure:
	LocalVolatilityModel, VarianceSurfaceBySection, localVarianceByLogmoneyness, discountFactor, logForward

function ndims(model::LocalVolatilityModel, specificTimes::Vector{Float64}, timestepSize::Float64)
	genTimes = pathgenTimes(model, specificTimes, timestepSize)
	return (length(genTimes) - 1) #0.0 does not count
end

# Price of a payoff under local volatility, by the generator of pathgen.jl (one asset, with or without the bridge).
function simulate(
	rng,
	model::LocalVolatilityModel{S},
	spot::Float64,
	payoff::MCPayoff,
	start::Int,
	nSim::Int,
	timestepSize::Float64;
	withBB = false,
) where {S}
	specTimes = specificTimes(payoff)
	df = discountFactor(model, specTimes[end])
	g = lvPathGen([model], [spot], ones(1, 1), specTimes; dt = timestepSize, withBB = withBB)
	buf = pathBuffer(g, nSim)
	fillPaths!(buf, g, pathWorkspace(g), rng, start, nSim)
	payoffValues = [evaluatePayoffOnPath(payoff, @view(buf.S[p, :, 1]), df) for p in 1:nSim]
	payoffMean = mean(payoffValues)
	return payoffMean, stdm(payoffValues, payoffMean) / sqrt(length(payoffValues))
end
