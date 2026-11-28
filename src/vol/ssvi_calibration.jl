using Optim
import AQFED.TermStructure: XSSVISection, varianceByLogmoneyness, VarianceSurfaceBySection, theta
export calibrateXSSVISection, calibrateXSSVISurface, interpolateTotalVariance

# ------------------------------------------------------------------
# 1. Section Calibration
# ------------------------------------------------------------------

ψplus(ρ, kstar, θstar) = -2 * ρ * kstar / (1 + abs(ρ)) + sqrt(4 * (ρ * kstar)^2 / (1 + abs(ρ))^2 + 4 * θstar / (1 + abs(ρ)))

function findZeroClosestIndex(ys)
    kstarbracket = searchsorted(ys, 0.0)
    if kstarbracket.start > length(ys)
        return length(ys) - 1
    elseif abs(ys[kstarbracket.start]) < abs(ys[kstarbracket.stop])
        return min(length(ys) - 1, max(2, kstarbracket.start))
    else
        return min(length(ys) - 1, max(2, kstarbracket.stop))
    end
end

# Fixed outer signature forwarding
calibrateXSSVISection(tte, forward, xs, vols, weights; kwargs...) =
    calibrateXSSVISection(tte, forward, zeros(LogmoneynessAxisTransformation, length(xs)), xs, vols, weights; kwargs...)

"""
    interpolateTotalVariance(ys, ws, y)

Total variance at the log-moneyness `y`, from the total variances `ws` quoted at the increasing log-moneyness `ys`: the parabola
through the two quotes bracketing `y` and the closer of their outer neighbours (linear with two quotes). Flat beyond the quotes.
"""
function interpolateTotalVariance(ys, ws, y)
    n = length(ys)
    y <= ys[1] && return ws[1]
    y >= ys[n] && return ws[n]
    j = min(searchsortedlast(ys, y), n - 1)
    if n < 3
        u = (y - ys[j]) / (ys[j+1] - ys[j])
        return (1 - u) * ws[j] + u * ws[j+1]
    end
    i = j == 1 ? 1 : j + 1 == n ? j - 1 : (y - ys[j-1] < ys[j+2] - y ? j - 1 : j)
    y1, y2, y3 = ys[i], ys[i+1], ys[i+2]
    return ws[i] * (y - y2) * (y - y3) / ((y1 - y2) * (y1 - y3)) + ws[i+1] * (y - y1) * (y - y3) / ((y2 - y1) * (y2 - y3)) +
           ws[i+2] * (y - y1) * (y - y2) / ((y3 - y1) * (y3 - y2))
end

"""
    calibrateXSSVISection(tte, forward, axisTransforms, xs, vols, weights; prevSection, nextSection, samplingLength=11, nLevel=6)

xSSVI slice anchored at the forward, y* = 0 and θ* = `interpolateTotalVariance` at y = 0 (`anchor=:forward`), or at the quote closest to the forward, (y*, θ*) = (yⱼ, σⱼ²T) (`anchor=:quote`), by the algorithm of Corbetta et al. (2019):
sample `samplingLength` values of ρ in [-0.99, 0.99]; for each ρ, minimize the weighted sum of squared volatility errors in ψ by
Brent's method over the interval of the no-arbitrage bounds; keep the best ρ and repeat on ±one grid step around it, `nLevel` times.

Butterfly bounds: 0 < ψ < min(ψ⁺(ρ, y*, θ*), 4/(1+|ρ|)), and ψ < θ*/(ρy*) if ρy* > 0 (θ > 0).
Calendar bounds with a previous slice (forward in time): ψ ≥ ψᵢ₋₁(1∓ρᵢ₋₁)/(1∓ρ) and θ = θ* - ρψy* ≥ θᵢ₋₁.
With a next slice (backward in time, for the shortest expiries): ψ ≤ ψᵢ₊₁(1∓ρᵢ₊₁)/(1∓ρ) and θ ≤ θᵢ₊₁.
A value of ρ whose interval in ψ is empty is skipped. An error is thrown when no ρ is feasible. With the anchor at the forward,
θ = θ* and the calendar condition on θ does not depend on (ρ, ψ): θ* is then raised to θᵢ₋₁ (lowered to θᵢ₊₁) when the market
at-the-money total variance violates it.
"""
function calibrateXSSVISection(
    tte, forward, axisTransforms::Vector{U}, xs, vols, weights;
    prevSection=nothing, nextSection=nothing, samplingLength=11, nLevel=6, anchor::Symbol=:forward
) where {U<:AxisTransformation}
    ys = map((trans, x, vol) -> convertToLogmoneyness(trans, x, vol), axisTransforms, xs, vols)
    if anchor == :forward && length(ys) >= 2
        ystar = zero(ys[1])
        perm = sortperm(ys)
        θstar = interpolateTotalVariance(ys[perm], vols[perm] .^ 2 .* tte, ystar)
        prevSection !== nothing && (θstar = max(θstar, theta(prevSection)))
        nextSection !== nothing && (θstar = min(θstar, theta(nextSection)))
    else
        kstarIndex = argmin(abs.(ys))
        ystar = ys[kstarIndex]
        θstar = vols[kstarIndex]^2 * tte
    end

    function bounds(ρ)
        lower = 1e-7
        upper = min(ψplus(ρ, ystar, θstar), 4 / (1 + abs(ρ)))
        ρ * ystar > 0 && (upper = min(upper, θstar / (ρ * ystar)))
        # θ* - ρψy* ≥ θₚ (previous slice) or ≤ θₙ (next slice), as a bound on ψ
        function thetaBound(θb, isLowerθ)
            ρy = ρ * ystar
            if ρy == 0
                (isLowerθ ? θstar < θb : θstar > θb) && (upper = -Inf)
            elseif (ρy > 0) == isLowerθ
                upper = min(upper, (θstar - θb) / ρy)
            else
                lower = max(lower, (θstar - θb) / ρy)
            end
        end
        if prevSection !== nothing
            lower = max(lower, prevSection.ψ * (1 - prevSection.ρ) / (1 - ρ), prevSection.ψ * (1 + prevSection.ρ) / (1 + ρ))
            thetaBound(theta(prevSection), true)
        end
        if nextSection !== nothing
            upper = min(upper, nextSection.ψ * (1 - nextSection.ρ) / (1 - ρ), nextSection.ψ * (1 + nextSection.ρ) / (1 + ρ))
            thetaBound(theta(nextSection), false)
        end
        return lower, upper
    end

    function obj(ρ, ψ)
        section = XSSVISection(ystar, θstar, ρ, ψ, tte, forward)
        sum_err = zero(vols[1])
        for (k, vol, w, trans) in zip(xs, vols, weights, axisTransforms)
            y = solveLogmoneyness(trans, k, z -> varianceByLogmoneyness(section, z))
            sum_err += w * (sqrt(varianceByLogmoneyness(section, y)) - vol)^2
        end
        return sum_err
    end

    currentObj = Inf
    ψ = NaN
    ρ = NaN
    minRho, maxRho = -0.99, 0.99
    for _ in 1:nLevel
        rhos = range(minRho, stop=maxRho, length=samplingLength)
        for rho in rhos
            lower, upper = bounds(rho)
            lower < upper || continue
            res = Optim.optimize(ψv -> obj(rho, ψv), lower, upper)
            if res.minimum < currentObj
                currentObj = res.minimum
                ψ = res.minimizer
                ρ = rho
            end
        end
        isnan(ρ) && throw(DomainError(tte, "no xSSVI slice satisfies the arbitrage constraints"))
        rhoWidth = step(rhos)
        minRho = max(-0.99, ρ - rhoWidth)
        maxRho = min(0.99, ρ + rhoWidth)
    end
    return XSSVISection(ystar, θstar, ρ, ψ, tte, forward)
end

"""
    calibrateXSSVISurface(ts, forwards, ys, vols, weights; startIndex=1, kwargs...)

xSSVI slices free of calendar spread arbitrage: calibrate the slice `startIndex` alone, the next ones forward in time under the
constraints of the previous slice, and the shorter ones backward in time under the constraints of the next slice.
`ys[i]`, `vols[i]`, `weights[i]` are the log-moneyness, volatilities and weights of the expiry `ts[i]`.
"""
function calibrateXSSVISurface(ts, forwards, ys, vols, weights; startIndex=1, kwargs...)
    sections = Vector{XSSVISection}(undef, length(ts))
    sections[startIndex] = calibrateXSSVISection(ts[startIndex], forwards[startIndex], ys[startIndex], vols[startIndex], weights[startIndex]; kwargs...)
    for i in startIndex+1:length(ts)
        sections[i] = calibrateXSSVISection(ts[i], forwards[i], ys[i], vols[i], weights[i]; prevSection=sections[i-1], kwargs...)
    end
    for i in startIndex-1:-1:1
        sections[i] = calibrateXSSVISection(ts[i], forwards[i], ys[i], vols[i], weights[i]; nextSection=sections[i+1], kwargs...)
    end
    return VarianceSurfaceBySection{XSSVISection}(sections, ts)
end

# ------------------------------------------------------------------
# 2. Surface Parameter Surface Methods
# ------------------------------------------------------------------
export calibrateXSSVISection, ShortEndExtrapolation, FlatShapeExtrapolation, LinearPsiExtrapolation, PowerLawPsiExtrapolation

# Define Short-end Extrapolation Strategies
abstract type ShortEndExtrapolation end
struct FlatShapeExtrapolation <: ShortEndExtrapolation end  # Option A: Preserves smile shape as t -> 0
struct LinearPsiExtrapolation <: ShortEndExtrapolation end  # Option B: Flattens smile as t -> 0

# ------------------------------------------------------------------
# 1. Surface Evaluation Overloads
# ------------------------------------------------------------------

varianceByLogmoneyness(
    s::VarianceSurfaceBySection{XSSVISection},
    y::Real,
    t::Real,
    indexTime::Int = 0;
    shortEndStrategy::ShortEndExtrapolation = LinearPsiExtrapolation()
) = varianceByLogmoneynessParametric(s, y, t, indexTime, shortEndStrategy)

function varianceByLogmoneynessParametric(
    s::VarianceSurfaceBySection{XSSVISection},
    y::Real,
    t::Real,
    indexTime::Int,
    strategy::FlatShapeExtrapolation
)::Real
    n = length(s.expiries)

    # ------------------------------------------------------------------
    # 1. Short-end Extrapolation (t <= t_1) — Option A (Flat Shape)
    # Scaled total variance θ*(t) = θ*_1 * (t / T1), fixed shape (ρ, ψ, y*)
    # ------------------------------------------------------------------
    if t <= s.expiries[1]
        sec1 = s.sections[1]
        λ = max(1e-8, t / s.expiries[1])
        θstar_t = sec1.θstar * λ
        
        # Keep shape parameters identical to slice 1
        sec_t = XSSVISection(sec1.ystar, θstar_t, sec1.ρ, sec1.ψ, t, sec1.f)
        return varianceByLogmoneyness(sec_t, y)

    # ------------------------------------------------------------------
    # 2. Long-end Extrapolation (t >= t_N)
    # Slope-constrained linear extrapolation matching arXiv:1804.04924 §5.3
    # ------------------------------------------------------------------
    elseif t >= s.expiries[end]
        secN_prev = s.sections[end-1]
        secN = s.sections[end]
        tN_prev = s.expiries[end-1]
        tN = s.expiries[end]

        dt = tN - tN_prev
        w = (t - tN) / dt

        # Monotonic non-decreasing slope for total variance
        dθstar = (secN.θstar - secN_prev.θstar) / dt
        θstar_t = secN.θstar + max(0.0, dθstar) * (t - tN)

        # Extrapolate shape parameters with bounds clamping
        ρ_t = clamp(secN.ρ + w * (secN.ρ - secN_prev.ρ), -0.999, 0.999)
        ψ_t = max(1e-7, secN.ψ + w * (secN.ψ - secN_prev.ψ))
        ystar_t = secN.ystar + w * (secN.ystar - secN_prev.ystar)

        sec_t = XSSVISection(ystar_t, θstar_t, ρ_t, ψ_t, t, secN.f)
        return varianceByLogmoneyness(sec_t, y)

    # ------------------------------------------------------------------
    # 3. Intermediate Interpolation (t_1 < t < t_N)
    # Linear parameter interpolation across adjacent slices
    # ------------------------------------------------------------------
    else
        if indexTime == 0
            indexTime = searchsortedlast(s.expiries, t)
        end

        t0 = s.expiries[indexTime]
        t1 = s.expiries[indexTime+1]
        sec0 = s.sections[indexTime]
        sec1 = s.sections[indexTime+1]

        α = (t - t0) / (t1 - t0)

        θstar_t = (1.0 - α) * sec0.θstar + α * sec1.θstar
        ρ_t     = (1.0 - α) * sec0.ρ     + α * sec1.ρ
        ψ_t     = (1.0 - α) * sec0.ψ     + α * sec1.ψ
        ystar_t = (1.0 - α) * sec0.ystar + α * sec1.ystar
        fwd_t   = (1.0 - α) * sec0.f     + α * sec1.f

        sec_t = XSSVISection(ystar_t, θstar_t, ρ_t, ψ_t, t, fwd_t)
        return varianceByLogmoneyness(sec_t, y)
    end
end

# Implementation for Option B (Linear ψ Scaling)
function varianceByLogmoneynessParametric(
    s::VarianceSurfaceBySection{XSSVISection},
    y::Real,
    t::Real,
    indexTime::Int,
    strategy::LinearPsiExtrapolation
)::Real
    if t <= s.expiries[1]
        sec1 = s.sections[1]
        λ = max(1e-8, t / s.expiries[1])
        θstar_t = sec1.θstar * λ
        ψ_t = sec1.ψ * λ
        
        sec_t = XSSVISection(sec1.ystar, θstar_t, sec1.ρ, ψ_t, t, sec1.f)
        return varianceByLogmoneyness(sec_t, y)
    else
        return varianceByLogmoneynessParametric(s, y, t, indexTime, FlatShapeExtrapolation())
    end
end

struct PowerLawPsiExtrapolation <: ShortEndExtrapolation
    γ::Float64
    PowerLawPsiExtrapolation(γ=0.75) = new(γ)
end

function varianceByLogmoneynessParametric(
    s::VarianceSurfaceBySection{XSSVISection},
    y::Real,
    t::Real,
    indexTime::Int,
    strategy::PowerLawPsiExtrapolation
)::Real
    if t <= s.expiries[1]
        sec1 = s.sections[1]
        λ = max(1e-8, t / s.expiries[1])
        θstar_t = sec1.θstar * λ
        

        # Scaling ψ with exponent γ dampens skew gradient as t -> 0
        ψ_t = sec1.ψ * (λ^strategy.γ)
        #note: if theta = C1*t= C2*lambda, psi= theta^gamma
        
        
        sec_t = XSSVISection(sec1.ystar, θstar_t, sec1.ρ, ψ_t, t, sec1.f)
        return varianceByLogmoneyness(sec_t, y)
    else
        return varianceByLogmoneynessParametric(s, y, t, indexTime, FlatShapeExtrapolation())
    end
end