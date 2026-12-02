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
    genTimes = pathgenTimes(models[1], specificTimes, timestepSize)
    return length(models) * (length(genTimes) - 1)
end

# Spot paths of the basket at the specificTimes: an array of size nSim x nTimes x nAssets.
# specificTimes must be sorted. A time of 0 is recorded as the spot itself.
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
    nd = length(models)
    length(spots) == nd || throw(ArgumentError("one spot per model is needed"))
    size(correlation) == (nd, nd) || throw(ArgumentError("the correlation matrix must be nAssets x nAssets"))
    specTimes = Float64.(specificTimes)
    genTimes = pathgenTimes(models[1], specTimes, timestepSize)
    L = Matrix(cholesky(Symmetric(Float64.(correlation))).L)
    obs = Array{Float64,3}(undef, nSim, length(specTimes), nd)
    t0 = genTimes[1]
    lnspot = log.(Float64.(spots))
    lnf0 = [logForward(models[i], lnspot[i], t0) for i in 1:nd]
    lnforward = copy(lnf0)
    x = [fill(lnf0[i], nSim) for i in 1:nd]
    z = Matrix{Float64}(undef, nSim, nd)
    iObs = 1
    while iObs <= length(specTimes) && abs(specTimes[iObs] - t0) < 1e-8
        for i in 1:nd
            @views obs[:, iObs, i] .= exp.(x[i])
        end
        iObs += 1
    end
    for (dim, t1) in enumerate(genTimes[2:end])
        h = t1 - t0
        sqrth = sqrt(h)
        # independent normals, one dimension per asset and step, then correlated
        for i in 1:nd
            zi = @view z[:, i]
            d = (dim - 1) * nd + i
            skipTo!(rng, d, start, nSim)
            nextn!(rng, d, zi)
        end
        zc = z * transpose(L)
        zc .*= sqrth
        for i in 1:nd
            lnf1 = logForward(models[i], lnspot[i], t1)
            lnforward[i] += lnf1 - lnf0[i]
            logmoneyness = x[i] .- lnforward[i]
            lv = localVarianceByLogmoneyness(models[i].surface, logmoneyness, t0, t1)
            @. x[i] += lnf1 - lnf0[i] - lv / 2 * h + sqrt(lv) * zc[:, i]
            lnf0[i] = lnf1
        end
        while iObs <= length(specTimes) && abs(specTimes[iObs] - t1) < 1e-8
            for i in 1:nd
                @views obs[:, iObs, i] .= exp.(x[i])
            end
            iObs += 1
        end
        t0 = t1
    end
    return obs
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
