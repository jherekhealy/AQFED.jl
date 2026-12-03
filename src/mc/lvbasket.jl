# Basket local volatility Monte Carlo.
#
# Asset i follows dS_i/S_i = (r - q_i - sigma_i(t,S_i)^2/2) dt + sigma_i(t,S_i) dW_i, where the local variance comes
# from the surface of its own LocalVolatilityModel. The Brownian increments are correlated by the Cholesky factor
# of the correlation matrix. The scheme is the log-Euler scheme of the one-asset engine (simulate in lv.jl), applied
# to each asset with the correlated normals of the same step. The random numbers of asset i at step dim are the
# dimension (dim - 1) * nAssets + i of the sequence, so the dimension of the sequence is nAssets times the number of steps.

using LinearAlgebra

export basketLVPaths, simulateBasketLV

function ndims(models::AbstractVector{<:LocalVolatilityModel}, specificTimes::Vector{Float64}, timestepSize::Float64)
    genTimes = pathgenTimes(models[1], filter(>(0), specificTimes), timestepSize)
    return length(models) * (length(genTimes) - 1)
end

# Spot paths of the basket at the specificTimes: an array of size nSim x nTimes x nAssets, by the local volatility
# generator of pathgen.jl. specificTimes must be sorted. A time of 0 is recorded as the spot itself.
function basketLVPaths(
    rng,
    models::AbstractVector{<:LocalVolatilityModel},
    spots::AbstractVector{<:Real},
    correlation::AbstractMatrix{<:Real},
    specificTimes::AbstractVector{<:Real},
    timestepSize::Float64,
    start::Int,
    nSim::Int,
)
    g = lvPathGen(models, Float64.(spots), correlation, specificTimes; dt=timestepSize)
    buf = pathBuffer(g, nSim)
    fillPaths!(buf, g, pathWorkspace(g), rng, start, nSim)
    return buf.S
end

# x += dlnf - lv h / 2 + sqrt(lv) zc, with lv the local variance over [t0, t1] at the log-moneyness x - lnforward.
function lvStep!(x::AbstractVector, surface, lnforward, dlnf, t0, t1, h, zc::AbstractVector)
    @inbounds for p in eachindex(x, zc)
        lv = localVarianceByLogmoneyness(surface, x[p] - lnforward, t0, t1)
        x[p] += dlnf - lv / 2 * h + sqrt(lv) * zc[p]
    end
    return x
end

# Price of a basket payoff under the local volatility basket. The payoff must observe at a single time.
function simulateBasketLV(
    rng,
    models::AbstractVector{<:LocalVolatilityModel},
    spots::AbstractVector{<:Real},
    correlation::AbstractMatrix{<:Real},
    payoff::MCPayoff,
    start::Int,
    nSim::Int,
    timestepSize::Float64,
)
    specTimes = specificTimes(payoff)
    tte = specTimes[end]
    df = discountFactor(models[1], tte)
    obs = basketLVPaths(rng, models, spots, correlation, specTimes, timestepSize, start, nSim)
    payoffValues = [evaluatePayoffOnPath(payoff, @view(obs[p, end, :]), df) for p in 1:nSim]
    payoffMean = mean(payoffValues)
    return payoffMean, stdm(payoffValues, payoffMean) / sqrt(nSim)
end
