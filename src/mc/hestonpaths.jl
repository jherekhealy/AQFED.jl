# Observed spot paths of Heston models, for payoffs that are evaluated outside AQFED.
#
# The scheme and the random number layout are those of simulateScheme (single asset) and simulateFullTruncation
# (double Heston). The payoff is not evaluated: the functions return the spot at each specificTime, as an array of
# size nSim x length(specificTimes). A time of 0 is filled with the spot itself.
#
# observedPaths(rng, model, spot, times, timestepSize, start, nSim; method) dispatches on the model:
#   HestonModel        FullTruncation (default), QE, IVI, DVSS2X (scheme state), Alfonsi2 (own loop)
#   DoubleHestonModel  full truncation, the scheme of simulateFullTruncation

export hestonPaths, doubleHestonPaths, alfonsi2Paths, observedPaths, hestonPathsVariance, observedPathsVariance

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
    method isa Alfonsi2 && return alfonsi2Paths(rng, model, spot, specificTimes, timestepSize, start, nSim)
    times, positive = _positiveTimes(specificTimes)
    out = Matrix{Float64}(undef, nSim, length(times))
    for (j, t) in enumerate(times)
        t == 0.0 && (out[:, j] .= spot)
    end
    isempty(positive) && return out
    config = GridConfig(model, positive, timestepSize, method)
    payoff = VanillaOption(true, spot, BulletCashFlow(positive[end], positive[end], false, 0.0), 0.0)
    common = _common_sim_data(model, spot, payoff, config)
    precalc = precompute_scheme(method, model, common)
    st = init_scheme_state(method, Float64, payoff, nSim, common.nObs)
    reset_state!(st, model, common.lnf[1])
    _evolve_scheme!(st, rng, start, method, model, common, precalc, false, 0)
    j = 1
    for (k, t) in enumerate(times)
        t == 0.0 && continue
        out[:, k] .= st.obsPath[:, j]
        j += 1
    end
    return out
end

function doubleHestonPaths(
    rng,
    model::DoubleHestonModel{T},
    spot::Float64,
    specificTimes::AbstractVector{<:Real},
    timestepSize::Float64,
    start::Int,
    nSim::Int,
) where {T}
    times, positive = _positiveTimes(specificTimes)
    out = Matrix{Float64}(undef, nSim, length(times))
    for (j, t) in enumerate(times)
        t == 0.0 && (out[:, j] .= spot)
    end
    isempty(positive) && return out
    genTimes = pathgenTimes(model, positive, timestepSize)
    u = Array{Float64}(undef, (nSim, 4))
    u1 = @view u[:, 1]
    u2 = @view u[:, 2]
    u3 = @view u[:, 3]
    u4 = @view u[:, 4]
    v1 = Vector{T}(undef, nSim)
    v2 = Vector{T}(undef, nSim)
    sqrtmv1 = Vector{T}(undef, nSim)
    sqrtmv2 = Vector{T}(undef, nSim)
    logp = Vector{T}(undef, nSim)
    t0 = genTimes[1]
    lnspot = log(spot)
    lnf0 = logForward(model, lnspot, t0)
    logp .= lnf0
    v1 .= model.params.heston1.v0
    v2 .= model.params.heston2.v0
    ρ1Bar = sqrt(1 - model.params.heston1.ρ^2)
    ρ2Bar = sqrt(1 - model.params.heston2.ρ^2)
    jObs = 1
    while jObs <= length(positive) && abs(positive[jObs] - t0) < 1e-8
        jObs += 1
    end
    for (dim, t1) in enumerate(genTimes[2:end])
        h = t1 - t0
        d = 4 * (dim - 1) + 1   # four dimensions per step, no overlap between steps
        skipTo!(rng, d, start, length(u1))
        nextn!(rng, d, u1)
        skipTo!(rng, d + 1, start, length(u2))
        nextn!(rng, d + 1, u2)
        skipTo!(rng, d + 2, start, length(u3))
        nextn!(rng, d + 2, u3)
        skipTo!(rng, d + 3, start, length(u4))
        nextn!(rng, d + 3, u4)
        u1 .*= sqrt(h)
        u2 .*= sqrt(h)
        u3 .*= sqrt(h)
        u4 .*= sqrt(h)
        lnf1 = logForward(model, lnspot, t1)
        @. sqrtmv1 = sqrt(max(v1, 0))
        @. sqrtmv2 = sqrt(max(v2, 0))
        @. logp += lnf1 - lnf0 - (0.5 * (sqrtmv1^2 + sqrtmv2^2)) * h + sqrtmv1 * (u1 * ρ1Bar + u3 * model.params.heston1.ρ) + sqrtmv2 * (u2 * ρ2Bar + u4 * model.params.heston2.ρ)
        @. v1 += model.params.heston1.κ * (model.params.heston1.θ - sqrtmv1^2) * h + model.params.heston1.σ * sqrtmv1 * u3
        @. v2 += model.params.heston2.κ * (model.params.heston2.θ - sqrtmv2^2) * h + model.params.heston2.σ * sqrtmv2 * u4
        while jObs <= length(positive) && abs(positive[jObs] - t1) < 1e-8
            out[:, findfirst(==(positive[jObs]), times)] .= exp.(logp)
            jObs += 1
        end
        t0 = t1
        lnf0 = lnf1
    end
    return out
end

observedPaths(rng, model::HestonModel, spot::Real, times, timestepSize::Real, start::Int, nSim::Int; method::PathGenerator=FullTruncation()) =
    hestonPaths(rng, model, Float64(spot), times, Float64(timestepSize), start, nSim; method=method)

observedPaths(rng, model::DoubleHestonModel, spot::Real, times, timestepSize::Real, start::Int, nSim::Int; method::PathGenerator=FullTruncation()) =
    doubleHestonPaths(rng, model, Float64(spot), times, Float64(timestepSize), start, nSim)

# Alfonsi2 spot paths on specificTimes. The loop and the random number layout are those of the simulate method for
# GridConfig{Alfonsi2}: two dimensions per step, a Gaussian for the log spot and a uniform for the variance.
function alfonsi2PathsVariance(
    rng,
    model::HestonModel{T},
    spot::Float64,
    specificTimes::AbstractVector{<:Real},
    timestepSize::Float64,
    start::Int,
    nSim::Int,
) where {T}
    times, positive = _positiveTimes(specificTimes)
    out = Matrix{Float64}(undef, nSim, length(times))
    outV = Matrix{Float64}(undef, nSim, length(times))
    for (j, t) in enumerate(times)
        if t == 0.0
            out[:, j] .= spot
            outV[:, j] .= model.v0
        end
    end
    isempty(positive) && return out, outV
    genTimes = GridConfig(model, positive, timestepSize, Alfonsi2()).genTimes
    ndimsh = length(genTimes) - 1
    κ, θ, σ, ρ = model.κ, model.θ, model.σ, model.ρ
    ρBar = sqrt(1 - ρ^2)
    ekappadt = Vector{Float64}(undef, ndimsh)
    K2 = zeros(ndimsh)
    lastTime = genTimes[1]
    for (i, time) in enumerate(genTimes[2:end])
        dt = time - lastTime
        ekdt = exp(-κ * dt)
        ekappadt[i] = ekdt
        if σ^2 > 4 * κ * θ
            ψ = (1 - sqrt(ekdt)) / κ
            ekhalf = sqrt(1.0 / ekdt)
            term = sqrt(ekhalf * (σ^2 / 4 - θ * κ) * ψ) + σ * 0.5 * sqrt(3 * dt)
            K2[i] = ekhalf * ((σ^2 / 4 - θ * κ) * ψ + term * term)
        end
        lastTime = time
    end
    w = Vector{Float64}(undef, nSim)
    u2 = Vector{Float64}(undef, nSim)
    v = Vector{T}(undef, nSim)
    logp = Vector{T}(undef, nSim)
    t0 = genTimes[1]
    lnspot = log(spot)
    lnf0 = logForward(model, lnspot, t0)
    logp .= lnf0
    v .= model.v0
    jObs = 1
    while jObs <= length(positive) && abs(positive[jObs] - t0) < 1e-8
        jObs += 1
    end
    for (dim, t1) in enumerate(genTimes[2:end])
        dt = t1 - t0
        ekdt = ekappadt[dim]
        d = 2 * dim - 1
        skipTo!(rng, d, start, nSim)
        nextn!(rng, d, w)
        w .*= sqrt(dt)
        skipTo!(rng, d + 1, start, nSim)
        next!(rng, d + 1, u2)
        lnf1 = logForward(model, lnspot, t1)
        @inbounds for j in eachindex(v)
            vOld = v[j]
            uv = u2[j]
            vNew = vOld
            if vOld >= K2[dim]
                y = 0.0
                sixu = 6 * uv
                if sixu < 1.0
                    y = sqrt(3.0)
                elseif sixu < 2.0
                    y = -sqrt(3.0)
                end
                ψ = (1 - sqrt(ekdt)) / κ
                term = sqrt((κ * θ - σ^2 * 0.25) * ψ + sqrt(ekdt) * vOld) + σ * 0.5 * sqrt(dt) * y
                vNew = sqrt(ekdt) * term * term + (κ * θ - σ^2 * 0.25) * ψ
            else
                m = θ + (vOld - θ) * ekdt
                s2 = vOld * σ^2 * ekdt / κ * (1 - ekdt) + (θ * σ^2) / (2 * κ) * (1 - ekdt) * (1 - ekdt)
                u2mom = s2 + m * m
                π = 0.5 - 0.5 * sqrt(1 - m * m / u2mom)
                vNew = uv <= π ? m / (2 * π) : m / (2 * (1 - π))
            end
            vIntegral = 0.5 * (vNew + vOld)
            logp[j] += (lnf1 - lnf0) + ρ / σ * (vNew - vOld - κ * θ * dt) + (κ * ρ / σ - 0.5) * vIntegral * dt + ρBar * sqrt(vIntegral) * w[j]
            v[j] = vNew
        end
        while jObs <= length(positive) && abs(positive[jObs] - t1) < 1e-8
            k = findfirst(==(positive[jObs]), times)
            out[:, k] .= exp.(logp)
            outV[:, k] .= v
            jObs += 1
        end
        t0 = t1
        lnf0 = lnf1
    end
    return out, outV
end

alfonsi2Paths(args...) = alfonsi2PathsVariance(args...)[1]

# Heston spot and variance paths at specificTimes for any path generator: FullTruncation, QE, IVI, DVSS2X (scheme
# state, variance recorded by _evolve_scheme!) and Alfonsi2 (own loop). Returns two nSim x nTimes matrices.
function observedPathsVariance(rng, model::HestonModel, spot::Real, specificTimes, timestepSize::Real, start::Int, nSim::Int;
    method::PathGenerator=FullTruncation())
    spot = Float64(spot)
    method isa Alfonsi2 && return alfonsi2PathsVariance(rng, model, spot, specificTimes, Float64(timestepSize), start, nSim)
    times, positive = _positiveTimes(specificTimes)
    S = Matrix{Float64}(undef, nSim, length(times))
    V = Matrix{Float64}(undef, nSim, length(times))
    for (j, t) in enumerate(times)
        if t == 0.0
            S[:, j] .= spot
            V[:, j] .= model.v0
        end
    end
    isempty(positive) && return S, V
    config = GridConfig(model, positive, Float64(timestepSize), method)
    payoff = VanillaOption(true, spot, BulletCashFlow(positive[end], positive[end], false, 0.0), 0.0)
    common = _common_sim_data(model, spot, payoff, config)
    precalc = precompute_scheme(method, model, common)
    st = init_scheme_state(method, Float64, payoff, nSim, common.nObs)
    reset_state!(st, model, common.lnf[1])
    obsVar = Matrix{Float64}(undef, nSim, common.nObs)
    _evolve_scheme!(st, rng, start, method, model, common, precalc, false, 0; obsVar=obsVar)
    j = 1
    for (k, t) in enumerate(times)
        t == 0.0 && continue
        S[:, k] .= st.obsPath[:, j]
        V[:, k] .= obsVar[:, j]
        j += 1
    end
    return S, V
end

# Single-asset Heston full truncation, returning the spot and the variance at specificTimes (nSim x nTimes each).
# Same scheme and random number layout as the double Heston loop: two normals per step, one for the log spot and one
# for the variance. Use it when the variance is a regression variable of a Bermudan.
function hestonPathsVariance(
    rng,
    model::HestonModel,
    spot::Float64,
    specificTimes::AbstractVector{<:Real},
    timestepSize::Float64,
    start::Int,
    nSim::Int,
)
    times, positive = _positiveTimes(specificTimes)
    S = Matrix{Float64}(undef, nSim, length(times))
    V = Matrix{Float64}(undef, nSim, length(times))
    for (j, t) in enumerate(times)
        if t == 0.0
            S[:, j] .= spot
            V[:, j] .= model.v0
        end
    end
    isempty(positive) && return S, V
    genTimes = pathgenTimes(model, positive, timestepSize)
    u1 = Vector{Float64}(undef, nSim)
    u2 = Vector{Float64}(undef, nSim)
    v = fill(Float64(model.v0), nSim)
    logp = Vector{Float64}(undef, nSim)
    t0 = genTimes[1]
    lnspot = log(spot)
    lnf0 = logForward(model, lnspot, t0)
    logp .= lnf0
    ρBar = sqrt(1 - model.ρ^2)
    jObs = 1
    while jObs <= length(positive) && abs(positive[jObs] - t0) < 1e-8
        jObs += 1
    end
    for (dim, t1) in enumerate(genTimes[2:end])
        h = t1 - t0
        d = 2 * dim - 1
        skipTo!(rng, d, start, nSim)
        nextn!(rng, d, u1)
        skipTo!(rng, d + 1, start, nSim)
        nextn!(rng, d + 1, u2)
        u1 .*= sqrt(h)
        u2 .*= sqrt(h)
        lnf1 = logForward(model, lnspot, t1)
        sq = sqrt.(max.(v, 0.0))
        @. logp += lnf1 - lnf0 - 0.5 * sq^2 * h + sq * (u1 * ρBar + u2 * model.ρ)
        @. v += model.κ * (model.θ - sq^2) * h + model.σ * sq * u2
        while jObs <= length(positive) && abs(positive[jObs] - t1) < 1e-8
            k = findfirst(==(positive[jObs]), times)
            S[:, k] .= exp.(logp)
            V[:, k] .= v
            jObs += 1
        end
        t0 = t1
        lnf0 = lnf1
    end
    return S, V
end
