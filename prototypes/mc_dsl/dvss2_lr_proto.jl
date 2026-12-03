# Prototype: pathwise derivative of the DVSS2X Heston scheme with a likelihood-ratio weight on the discrete variance draw.
# Each step picks one of three variances with probabilities p(θ). The path is weighted by L = Π q/value(q), q the
# probability of the branch taken: L = 1, and its derivative is the score Σ ∂ log q, the term pathwise AD misses.
using ForwardDiff, Random
import AQFED.MonteCarlo: dvss2_case1, dvss2_case2

detach(x::Real) = x
detach(x::ForwardDiff.Dual) = ForwardDiff.value(x)

# the DVSS2X law in the y = v/σ^2 units: (y, probability of the branch taken)
function dvss2Branch(vTmp, u, h)
    if vTmp > 1.896 * h
        delta = (21.0 / 4 * h + 12 * vTmp) * h
        sd = sqrt(delta); s = 1.5 * h
        twovh = 2 * vTmp * h / sd
        p1 = twovh / (sd - s); p2 = twovh / (sd + s)
        y1 = vTmp + (s - sd) / 2
        u < p1 ? (y1, p1) : u > 1 - p2 ? (y1 + sd, p2) : (vTmp, 1 - p1 - p2)
    else
        denom = 2 * vTmp + h
        s = denom + (5 * vTmp + 2 * h) * h / denom
        sd = sqrt(h * (((16 * vTmp + 33 * h) * vTmp + 18 * h^2) * vTmp + 3 * h^3)) / denom
        p1 = vTmp * (2 * (vTmp + h) - s - sd) / (sd * (sd - s))
        p2 = vTmp * (2 * (vTmp + h) - s + sd) / (sd * (sd + s))
        y1 = (s - sd) / 2
        u < p1 ? (y1, p1) : u > 1 - p2 ? (y1 + sd, p2) : (zero(vTmp), 1 - p1 - p2)
    end
end

# sum of 10 cliquets (monthly returns, local cap c, floor 0 on the sum), Heston DVSS2X weekly steps
function cliquets(x, Z, U, W; lr=true, v0=0.04, θ=0.04, T=1.0, nMonths=12, stepsPerMonth=4)
    σ, ρ, κ = x
    caps = (0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04)
    h = T / (nMonths * stepsPerMonth)
    ek = exp(-κ * h / 2)
    c0 = θ * h / 4; c1 = (ek - 1) / (2κ); c2 = θ * (1 - ek); ρBar = sqrt(1 - ρ^2)
    n = size(Z, 1)
    total = zero(σ * ρ * κ)
    for p in 1:n
        lnS = zero(total); v = v0 + zero(total); L = one(total)
        tot = MVector10(zero(total))
        Sprev = one(total)
        k = 0
        for m in 1:nMonths
            for _ in 1:stepsPerMonth
                k += 1
                vTmp = (v * ek + c2) / σ^2
                y, q = dvss2Branch(vTmp, U[p, k], h)
                lr && (L *= q / detach(q))
                lnS += -c0 + c1 * (v - θ) + σ * (ρBar * Z[p, k] * sqrt((vTmp + y) / 2) + ρ * (y - vTmp)) - c0 + c1 * (σ^2 * y - θ)
                v = σ^2 * y * ek + c2
            end
            S = exp(lnS)
            r = S / Sprev - 1
            tot = tot .+ map(c -> clamp(r, -1.0, c), caps)
            Sprev = S
        end
        total += L * sum(max.(tot, 0.0))
    end
    return total / n
end
MVector10(x) = ntuple(_ -> x, 10)

function lrCheck(; n=100_000, seed=1, hs=(0.05, 0.05, 0.3))
    rng = MersenneTwister(seed)
    K = 48
    Z = randn(rng, n, K); U = rand(rng, n, K)
    x = [1.0, -0.7, 3.0]
    gPath = ForwardDiff.gradient(y -> cliquets(y, Z, U, nothing; lr=false), x)
    gLR = ForwardDiff.gradient(y -> cliquets(y, Z, U, nothing; lr=true), x)
    fd = map(1:3) do i
        e = zeros(3); e[i] = hs[i]
        (cliquets(x .+ e, Z, U, nothing; lr=false) - cliquets(x .- e, Z, U, nothing; lr=false)) / (2hs[i])
    end
    return gPath, gLR, fd
end
