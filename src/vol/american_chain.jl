#Implied forwards, rates and volatilities of a whole chain of listed American options (several maturities).
#The early exercise premium is removed from the put-call parity with a model price: at each strike, the volatility σ_K of the
#out-of-the-money option prices both options, and
#   F_K = K + (C - P - [A_C(σ_K) - A_P(σ_K) - B (F - K)]) / B,   B the discount factor, F the current forward,
#is the forward implied by this strike. No European price is needed, so that discrete dividends are allowed. The forward of the
#maturity is a robust mean of the F_K, and the premium is updated until it does not move.
#The discount rate r and the growth rate μ are separate: r is given (curve), fitted (flat), or tied to μ (known borrow cost).
import AQFED.American: AndersenLakeRepresentation
import AQFED.Black: blackScholesFormula
import AQFED.TermStructure: ConstantBlackModel
import AQFED.FDM: AmericanFDPricer

export AndersenLakePricer, AmericanForward, AmericanChainCalibration, impliedAmericanForwards, calibrateAmericanChain

"Andersen-Lake method with the generic pricer interface priceAmerican(pricer, market, isCall, strike, τ, σ), without discrete dividends."
Base.@kwdef struct AndersenLakePricer
    atol::Float64 = 1e-8
    nC::Int = 7
    nIter::Int = 8
    nTS1::Int = 15
    nTS2::Int = 31
end
Base.similar(p::AndersenLakePricer) = p

function priceAmerican(p::AndersenLakePricer, market::DiscreteDividendMarket{Float64}, isCall::Bool, strike::Float64, τ::Float64, σ::Float64)
    any(d -> d.exDate <= τ, market.dividends) && throw(DomainError(τ, "Andersen-Lake does not support discrete dividends before the maturity"))
    r, q = market.r, market.r - market.μ
    european = blackScholesFormula(isCall, strike, market.spot * exp(market.μ * τ), σ^2 * τ, 1.0, exp(-r * τ))
    #the call is a put where r and q are exchanged
    a, b = isCall ? (q, r) : (r, q)
    if a <= 1e-6
        b < min(a, 0.0) - 1e-12 && throw(DomainError((r, q), "two exercise boundaries, not supported"))
        return european #never exercised early
    end
    rep = AndersenLakeRepresentation(ConstantBlackModel(σ, r, q), τ, p.atol, p.nC, p.nIter, p.nTS1, p.nTS2, isCall = isCall)
    return max(european, priceAmerican(rep, strike, market.spot))
end

"Forward of a maturity: `market` has the implied growth rate, `stderr` is the standard error of the forward from the dispersion of the
strikes, `rejected` the strikes without weight (outliers), `dfSlope` the discount factor from the slope of the corrected parity."
struct AmericanForward{T}
    τ::T
    market::DiscreteDividendMarket{T}
    forward::T
    stderr::T
    strikes::Vector{T}
    vols::Vector{T}
    rejected::Vector{T}
    dfSlope::T
    dfSlopeError::T
end

struct AmericanChainCalibration{T}
    spot::T
    forwards::Vector{AmericanForward{T}}
    vols::Vector{Vector{AmericanImpliedVolQuote{T}}}
    iterations::Int
    converged::Bool
end

isTwoSided(q::AmericanOptionQuote) = 0 < q.callBid < q.callAsk && 0 < q.putBid < q.putAsk

function weightedMedian(x::AbstractVector{T}, w::AbstractVector{T}) where {T}
    p = sortperm(x)
    c = cumsum(w[p])
    return x[p[searchsortedfirst(c, c[end] / 2)]]
end

#robust line z ≈ a - b x (b is fixed when `slope` is given), weights w, Tukey's biweight started from the weighted median.
#Returns a, b, standard errors of a (at x=0, for the given slope) and b, and the final weights.
function robustParity(x::AbstractVector{T}, z::AbstractVector{T}, w::AbstractVector{T}, slope::T; robust = true, fitSlope = false) where {T}
    b = slope
    a = weightedMedian(z .+ b .* x, w)
    ω = copy(w)
    s = one(T)
    for _ = 1:(robust ? 30 : 1)
        if robust
            ρ = abs.(z .- a .+ b .* x) .* sqrt.(w)
            #scale of the residuals in units of the spread, at least 2% of it
            s = max(T(1.4826) * weightedMedian(ρ, ones(T, length(ρ))), T(0.02))
            @. ω = w * max(0, 1 - (ρ / (T(4.685) * s))^2)^2
        end
        sw = sum(ω)
        xm, zm = sum(ω .* x) / sw, sum(ω .* z) / sw
        bNew = fitSlope ? -sum(ω .* (x .- xm) .* (z .- zm)) / sum(ω .* (x .- xm) .^ 2) : b
        aNew = zm + bNew * xm
        done = abs(aNew - a) <= 1e-12 * (1 + abs(a)) && abs(bNew - b) <= 1e-12
        a, b = aNew, bNew
        done && break
    end
    sw = sum(ω)
    xm = sum(ω .* x) / sw
    n = max(count(>(0), ω) - (fitSlope ? 2 : 1), 1)
    v = max(sum(ω .* (z .- a .+ b .* x) .^ 2) / n, T(0.02)^2)
    return a, b, sqrt(v / sw), sqrt(v / sum(ω .* (x .- xm) .^ 2)), ω
end

#growth rate μ such that the forward of the market is f.
function impliedGrowthRate(market::DiscreteDividendMarket{T}, f::T, τ::T) where {T}
    μ = log(f / market.spot) / τ
    for _ = 1:50
        g = forward(withGrowthRate(market, μ), τ)
        h = T(1e-6)
        δ = (f - g) / ((forward(withGrowthRate(market, μ + h), τ) - g) / h)
        μ += δ
        abs(δ) * τ < 1e-14 && break
    end
    return μ
end

"""
    impliedAmericanForwards(sections, market; discount=nothing, borrow=nothing, spot=market.spot, ...)

Forwards and rates implied by the calls and puts of the maturities `sections` (`AmericanOptionSection`). `market` gives the known
discrete dividends, and its rate `r` is the first guess. The discount rate is
- the function `discount(τ)` (zero rate) when there is a curve, which is the best choice,
- the growth rate plus `borrow` (cost to borrow the stock plus continuous yield, for example 0.0) when this is given,
- otherwise a single rate fitted to the slopes of the corrected parity of all the maturities, each weighted by its precision.
The growth rate is free at each maturity. With `spot=nothing`, the spot is the discounted forward of the first maturity, which avoids a
spot recorded at another time than the options.

The strikes are those with a bid and an ask on both options, within max(5%, `window`·σ√τ) of the forward, at most `maxStrikes`, weighted by
the inverse of their squared spreads. `robust` removes the influence of the outliers. The default pricer is Andersen-Lake, or
`AmericanFDPricer` if there are discrete dividends before the last maturity.
Returns the vector of `AmericanForward`, the spot, the number of iterations and the convergence.
"""
function impliedAmericanForwards(sections::AbstractVector{AmericanOptionSection{T}}, market::DiscreteDividendMarket{T};
    discount = nothing, borrow = nothing, spot::Union{Nothing,T} = market.spot, pricer = nothing, window::T = T(0.5), maxStrikes::Int = 41,
    robust::Bool = true, tol::T = T(1e-8), maxIter::Int = 50, freeze::Int = 8, nThreads::Int = Threads.nthreads()) where {T}
    discount !== nothing && borrow !== nothing && throw(ArgumentError("discount and borrow cannot both be given"))
    issorted(sections, by = s -> s.τ) || throw(ArgumentError("the sections must be sorted by maturity"))
    p0 = pricer === nothing ? (any(d -> d.exDate <= sections[end].τ, market.dividends) ? AmericanFDPricer() : AndersenLakePricer()) : pricer
    pricers = makePricers(p0, nThreads)
    n = length(sections)
    τ = [s.τ for s in sections]
    quotes = [filter(isTwoSided, s.quotes) for s in sections]
    any(q -> length(q) < 3, quotes) && throw(DomainError(minimum(length, quotes), "at least three strikes with two-sided calls and puts are required at each maturity"))
    r = discount === nothing ? fill(market.r, n) : [T(discount(t)) for t in τ]
    #first guess: European parity at the strike where the call and the put are closest, and its strikes. They are then fixed.
    f = zeros(T, n)
    for i = 1:n
        q = quotes[i][argmin(abs.(callMid.(quotes[i]) .- putMid.(quotes[i])))]
        f[i] = q.strike + (callMid(q) - putMid(q)) * exp(r[i] * τ[i])
        σ = americanGuessVol(q, f[i], τ[i], r[i])
        d = abs.([x.strike for x in quotes[i]] ./ f[i] .- 1)
        order = sortperm(d)
        m = clamp(count(<=(max(T(0.05), window * σ * sqrt(τ[i]))), d), min(5, length(d)), maxStrikes)
        quotes[i] = quotes[i][sort(order[1:min(m, length(d))])]
    end
    vols = [[americanGuessVol(q, f[i], τ[i], r[i]) for q in quotes[i]] for i = 1:n]
    baseMarket(s, ri, μ) = DiscreteDividendMarket(s, ri, μ, market.dividends)
    spotOf(rate) = spot !== nothing ? spot : #solves for the spot, the forward is linear in it
                   (g = τ[1]; f1 = forward(baseMarket(one(T), rate, rate), g); f2 = forward(baseMarket(T(2), rate, rate), g); 1 + (f[1] - f1) / (f2 - f1))
    out = Vector{AmericanForward{T}}(undef, n)
    #the outliers and the side of each strike are frozen after some iterations, so that the iterations cannot cycle
    side = [[q.strike >= f[i] for q in quotes[i]] for i = 1:n]
    ω0, ω1 = [T[] for _ = 1:n], [T[] for _ = 1:n]
    s = spotOf(r[1])
    iterations, converged = 0, false
    for iter = 1:maxIter
        iterations = iter
        change = zero(T)
        for i = 1:n
            K = [q.strike for q in quotes[i]]
            iter <= freeze && (side[i] = K .>= f[i])
            μ = impliedGrowthRate(baseMarket(s, r[i], r[i]), f[i], τ[i])
            m = baseMarket(s, r[i], μ)
            B = discountFactor(m, τ[i])
            z = zeros(T, length(K)) #European call minus put
            tmap!(z, length(K), pricers) do p, j
                q = quotes[i][j]
                isCall = side[i][j]
                v = americanImpliedVolatility(p, m, isCall, isCall ? callMid(q) : putMid(q), K[j], τ[i], guess = vols[i][j], xtol = T(1e-8), bracketFactor = iter < 3 ? T(1.1) : T(1.001))
                isfinite(v) && (vols[i][j] = v)
                v = vols[i][j]
                a = priceAmerican(p, m, true, K[j], τ[i], v) - priceAmerican(p, m, false, K[j], τ[i], v)
                callMid(q) - putMid(q) - (a - B * (f[i] - K[j]))
            end
            w = [1 / ((q.callAsk - q.callBid)^2 + (q.putAsk - q.putBid)^2) for q in quotes[i]]
            x = K .- f[i]
            frozen = iter > freeze
            a, _, ea, _, ω = robustParity(x, z, frozen ? ω0[i] : w, B, robust = robust && !frozen)
            _, b, _, eb, ωb = robustParity(x, z, frozen ? ω1[i] : w, B, robust = robust && !frozen, fitSlope = true)
            ω0[i], ω1[i] = ω, ωb
            fNew = f[i] + a / B
            change = max(change, abs(fNew / f[i] - 1))
            f[i] = fNew
            out[i] = AmericanForward(τ[i], m, fNew, ea / B, K, copy(vols[i]), K[ω.<=0], b, eb)
        end
        #rates: given, tied to the growth rate, or fitted to the slopes
        rOld = copy(r)
        if discount === nothing
            if borrow === nothing
                #precision of ln b / τ; the slopes of short maturities say little on the rate
                g = [(o.dfSlope / o.dfSlopeError)^2 for o in out]
                r .= -sum(g .* τ .* log.(max.([o.dfSlope for o in out], T(1e-3)))) / sum(g .* τ .^ 2)
            else
                if spot === nothing #growth rate averaged over the maturities, without the discrete dividends
                    average = sum(τ[i]^2 * impliedGrowthRate(baseMarket(s, r[i], r[i]), f[i], τ[i]) for i = 1:n) / sum(abs2, τ)
                    s = spotOf(average)
                end
                for i = 1:n
                    r[i] = impliedGrowthRate(baseMarket(s, r[i], r[i]), f[i], τ[i]) + T(borrow)
                end
            end
        end
        borrow === nothing && (s = spotOf(r[1]))
        change = max(change, maximum(abs.(r .- rOld) .* τ))
        if change < tol
            converged = true
            break
        end
    end
    #final growth rates, consistent with the forwards returned
    for (i, o) in enumerate(out)
        m = baseMarket(s, r[i], impliedGrowthRate(baseMarket(s, r[i], r[i]), f[i], τ[i]))
        out[i] = AmericanForward(o.τ, m, f[i], o.stderr, o.strikes, o.vols, o.rejected, o.dfSlope, o.dfSlopeError)
    end
    return (forwards = out, spot = s, iterations = iterations, converged = converged)
end

function americanGuessVol(q::AmericanOptionQuote{T}, f::T, τ::T, r::T) where {T}
    isCall = q.strike >= f
    σ = try
        impliedVolatility(isCall, isCall ? callMid(q) : putMid(q), f, q.strike, τ, exp(-r * τ))
    catch
        T(NaN)
    end
    return isfinite(σ) && σ > 0 ? σ : T(0.3)
end

"""
    calibrateAmericanChain(sections, market; quoteFilter, xtol, kwargs...)

Forwards of `impliedAmericanForwards` (which describes the keyword arguments) and American implied volatilities of the bid, mid and ask prices
of the options kept by `quoteFilter`. `otmVolatility(v, forward)` selects the out-of-the-money volatility of a strike.
"""
function calibrateAmericanChain(sections::AbstractVector{AmericanOptionSection{T}}, market::DiscreteDividendMarket{T};
    pricer = nothing, quoteFilter = q -> callMid(q) > 0 || putMid(q) > 0, xtol::T = T(1e-8), nThreads::Int = Threads.nthreads(), kwargs...) where {T}
    c = impliedAmericanForwards(sections, market; pricer = pricer, nThreads = nThreads, kwargs...)
    vols = map(sections, c.forwards) do section, o
        p = pricer !== nothing ? pricer : any(d -> d.exDate <= section.τ, market.dividends) ? AmericanFDPricer() : AndersenLakePricer()
        #the exercise value uses the spot of the calibrated market
        americanImpliedVolatilities(p, AmericanOptionSection(c.spot, section.τ, section.quotes), o.market, nThreads = nThreads, xtol = xtol, quoteFilter = quoteFilter)
    end
    return AmericanChainCalibration(c.spot, c.forwards, vols, c.iterations, c.converged)
end
