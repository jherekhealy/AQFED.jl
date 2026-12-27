using AQFED, Test, Random
using AQFED.TermStructure, AQFED.American, AQFED.VolatilityModels
import AQFED.American: priceAmerican
import AQFED.FDM: AmericanFDPricer
#already loaded when the whole suite is run
isdefined(@__MODULE__, :loadAmericanSection) || include("american_calibration_data.jl")

#chain of American options priced with the smile vol(y, τ), quotes of half spread h(price) and an error on the mid of `noise` half spreads
function syntheticAmericanChain(pricer, market, τs, vol; noise = 0.0, rng = MersenneTwister(1), strikes = 60.0:5.0:150.0, bad = false)
    map(τs) do τ
        f = forward(market, τ)
        m = DiscreteDividendMarket(market.spot, market.r, market.μ, market.dividends)
        k0 = argmin(abs.(strikes .- f))
        AmericanOptionSection(market.spot, τ, map(eachindex(strikes)) do i
            K = strikes[i]
            q = map((true, false)) do isCall
                p = priceAmerican(pricer, m, isCall, K, τ, vol(log(K / f), τ))
                h = 0.02 + 0.01p
                p += noise * h * (2rand(rng) - 1)
                bad && isCall && i == k0 && (p *= 1.1)
                (max(p - h, 0.0), p + h)
            end
            AmericanOptionQuote(K, q[1]..., 1.0, q[2]..., 1.0)
        end)
    end
end
const chainSmile = (y, τ) -> 0.3 - 0.1y / sqrt(1 + τ) + 0.05y^2
const chainExpiries = [0.1, 0.5, 1.0, 2.0]

@testset "american-chain-andersen-lake" begin
    p = AndersenLakePricer()
    m = DiscreteDividendMarket(100.0, 0.04, 0.03)
    ref = priceAmerican(AndersenLakeRepresentation(ConstantBlackModel(0.3, 0.04, 0.01), 1.0, 1e-13, 24, 24, 61, 101, isCall = false), 100.0, 100.0)
    @test isapprox(priceAmerican(p, m, false, 100.0, 1.0, 0.3), ref, atol = 1e-5)
    #no early exercise of a call without yield, nor of a put without rate
    @test priceAmerican(p, DiscreteDividendMarket(100.0, 0.04, 0.05), true, 100.0, 1.0, 0.3) == AQFED.Black.blackScholesFormula(true, 100.0, 100exp(0.05), 0.09, 1.0, exp(-0.04))
    @test_throws DomainError priceAmerican(p, DiscreteDividendMarket(100.0, 0.04, 0.03, [Dividend(1.0, 0.5, 0.5, false, false)]), false, 100.0, 1.0, 0.3)
    @test_throws DomainError priceAmerican(p, DiscreteDividendMarket(100.0, -0.01, 0.01), false, 100.0, 1.0, 0.3)
end

@testset "american-chain-rates" begin
    p = AndersenLakePricer()
    m = DiscreteDividendMarket(100.0, 0.04, 0.03)
    guess = DiscreteDividendMarket(100.0, 0.02, 0.02)
    sections = syntheticAmericanChain(p, m, chainExpiries, chainSmile)
    #known discount curve, fitted rate, and spot implied from the first maturity (r = μ before it)
    for (kw, tolr) in (((; discount = τ -> 0.04), 1e-12), ((;), 1e-5))
        c = calibrateAmericanChain(sections, guess; kw...)
        @test c.converged
        for (o, v) in zip(c.forwards, c.vols)
            @test isapprox(o.forward, forward(m, o.τ), rtol = 1e-5)
            @test isapprox(o.market.r, 0.04, atol = tolr)
            @test isapprox(o.market.μ, 0.03, atol = 1e-4)
            otm = [otmVolatility(q, o.forward)[1] - chainSmile(log(q.strike / o.forward), o.τ) for q in v if isfinite(q.strike > o.forward ? q.callBid : q.putBid)] #the mid is exact when the bid is not cut at zero
            @test maximum(abs, otm) < 2e-5
        end
    end
    #no dividend: the growth of the forwards gives the rate, the slope of the parity is not used
    m0 = DiscreteDividendMarket(100.0, 0.04, 0.04)
    c = impliedAmericanForwards(syntheticAmericanChain(p, m0, chainExpiries, chainSmile), guess; borrow = 0.0, spot = nothing)
    @test c.converged && isapprox(c.spot, 100.0, rtol = 2e-5)
    @test all(isapprox(o.market.r, 0.04, atol = 5e-4) && o.market.r ≈ o.market.μ for o in c.forwards)
    @test_throws ArgumentError impliedAmericanForwards(sections, guess; borrow = 0.0, discount = τ -> 0.04)
end

@testset "american-chain-noise" begin
    p = AndersenLakePricer()
    m = DiscreteDividendMarket(100.0, 0.04, 0.03)
    guess = DiscreteDividendMarket(100.0, 0.02, 0.02)
    #one call 10% too high at the money: the robust mean ignores it
    sections = syntheticAmericanChain(p, m, chainExpiries, chainSmile, noise = 0.2, bad = true)
    err(c) = maximum(abs(o.forward / forward(m, o.τ) - 1) for o in c.forwards)
    r = impliedAmericanForwards(sections, guess; discount = τ -> 0.04)
    @test all(o -> length(o.rejected) >= 1, r.forwards)
    @test err(r) < 1e-3
    @test err(r) < err(impliedAmericanForwards(sections, guess; discount = τ -> 0.04, robust = false)) / 2
end

@testset "american-chain-cash-dividends" begin
    p = AmericanFDPricer(nS = 201, nT = 101)
    divs = [Dividend(1.5, t, t, false, true) for t in (0.2, 0.7, 1.2)]
    m = DiscreteDividendMarket(100.0, 0.04, 0.035, divs)
    sections = syntheticAmericanChain(p, m, [0.5, 1.0], chainSmile, strikes = 80.0:5.0:120.0)
    c = impliedAmericanForwards(sections, DiscreteDividendMarket(100.0, 0.02, 0.02, divs); discount = τ -> 0.04, pricer = p)
    @test c.converged
    @test all(isapprox(o.forward, forward(m, o.τ), rtol = 1e-5) && isapprox(o.market.μ, 0.035, atol = 1e-4) for o in c.forwards)
end

@testset "american-chain-proportional-dividends" begin
    #discount rate fitted to the slopes and spot implied from the first maturity, as for an ETF
    p = AmericanFDPricer(nS = 201, nT = 101)
    divs = [Dividend(0.004, t, t, true, true) for t in (0.2, 0.45, 0.7, 0.95)]
    m = DiscreteDividendMarket(100.0, 0.04, 0.04, divs)
    sections = syntheticAmericanChain(p, m, [0.1, 0.5, 1.0], chainSmile, strikes = 80.0:5.0:120.0)
    c = impliedAmericanForwards(sections, DiscreteDividendMarket(100.0, 0.02, 0.02, divs); spot = nothing, pricer = p)
    @test c.converged && isapprox(c.spot, 100.0, rtol = 1e-5)
    @test all(isapprox(o.forward, forward(m, o.τ), rtol = 1e-5) && isapprox(o.market.r, 0.04, atol = 1e-4) && isapprox(o.market.μ, 0.04, atol = 3e-4) for o in c.forwards)
    #known borrow cost: the growth of the forwards gives a discount curve
    c = impliedAmericanForwards(sections, DiscreteDividendMarket(100.0, 0.02, 0.02, divs); borrow = 0.0, spot = nothing, pricer = p)
    @test c.converged && isapprox(c.spot, 100.0, rtol = 1e-5)
    @test all(isapprox(o.forward, forward(m, o.τ), rtol = 1e-5) && o.market.r ≈ o.market.μ && isapprox(o.market.r, 0.04, atol = 1e-4) for o in c.forwards)
end

@testset "american-chain-aapl" begin
    #two listed maturities, known proportional dividends: the forwards agree with the calibration of three strikes
    dir = joinpath(@__DIR__, "data", "american")
    sections = [loadAmericanSection(joinpath(dir, f))[1] for f in ("aapl_20160212_20160304.csv", "aapl_20160212_20180119.csv")]
    market = DiscreteDividendMarket(93.7, 0.0114, 0.0114, aaplDividends(Date(2016, 2, 12), 93.7))
    c = impliedAmericanForwards(sections, market; discount = τ -> 0.0114, pricer = AmericanFDPricer(nS = 201, nT = 101))
    @test c.converged
    cal = calibrateAmericanSection(sections[2], market, pricer = AmericanFDPricer(nS = 201, nT = 101))
    @test isapprox(c.forwards[2].forward, forward(cal.market, cal.τ), rtol = 3e-3)
end
