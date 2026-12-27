## American Option Pricing
An implementation of Andersen-Lake technique for the integral equation of a vanilla American option is available in the [American](https://github.com/jherekhealy/AQFED.jl/tree/master/src/american) Julia module.
Example to price an American put option of maturity τ=0.75 year, and strike 100, on an asset of spot price 80, with volatility σ=30%, paying no dividend, and with interest rate r=4%. The settings nC=7 collocation points, nIter=8 iterations, nTS1=15 first quadrature points, nTS2=31 second quadrature points lead to very accurate prices and good performance in general.

```julia
using AQFED; using AQFED.American
import AQFED.TermStructure: ConstantBlackModel
strike = 100.0; spot = 80.0; σ = 0.3; τ = 0.75; q = 0.0; r = 0.04
model = ConstantBlackModel(σ, r, q)
pricer = AndersenLakeRepresentation(model, τ, 1e-8, 7, 8, 15, 31, isCall=false)
price = priceAmerican(pricer, strike, spot)
```
The output is 21.086135735070997

# Negative Rates
The implementation supports negative interest rates through the `AndersenLakeNRepresentation`, which may also be used for positive rates.

```julia
using AQFED; using AQFED.American
import AQFED.TermStructure: ConstantBlackModel
strike = 100.0; spot = 80.0; σ = 0.3; τ = 0.75; q = -0.01; r = -0.005
model = ConstantBlackModel(σ, r, q)
pricer = AndersenLakeNRepresentation(model, τ, 1e-8, 7, 8, 15, 201, isCall=false)
price = priceAmerican(pricer, strike, spot)
```
The output is 22.372978113275483

# Runge-Kutta-Legendre (RKL) finite difference scheme
An example implementation of the RKL scheme for American options is available through `makeFDMPriceInterpolation`.
It returns a piecewise polynomial based on the finite difference grid points, and may be evaluated at any point.
# Discrete dividends and calibration to listed option prices
`AmericanFDPricer` (in the `FDM` module) prices vanilla American options under Black-Scholes with discrete dividends
(proportional or cash) with TR-BDF2 on a log-uniform grid and a Brennan-Schwartz projection. It is a preallocated workspace
meant to be called many times, e.g. within a calibration: a price on the default 501x365 grid takes about 3ms.

```julia
using AQFED, AQFED.FDM, AQFED.TermStructure
import AQFED.American: priceAmerican
#spot, discount rate, growth rate, dividends (amount, ex-date, pay date, isProportional, isKnown)
market = DiscreteDividendMarket(93.7, 0.0114, 0.0114, [Dividend(0.0055, 0.2266, 0.2457, true, false), Dividend(0.0055, 0.4786, 0.4978, true, false)])
pricer = AmericanFDPricer(nS = 501, nT = 365)
price = priceAmerican(pricer, market, false, 95.0, 0.75, 0.3) #put of strike 95, maturity 0.75, volatility 30%
```

The `VolatilityModels` module calibrates a section of listed American options (single maturity, bid/ask quotes of calls and puts):
1. the forward from put-call parity (an approximation for American options, used as a starting point),
2. the carry (the common amount of the dividends going ex before the maturity, or the growth rate when there is none)
   jointly with the ATM volatilities, such that calls and puts of a same strike share the same volatility,
3. the American implied volatilities of the mid, bid and ask prices of each quoted strike (TOMS748 root finding), in parallel.

```julia
using AQFED.VolatilityModels
quotes = [AmericanOptionQuote(strike, callBid, callAsk, callVolume, putBid, putAsk, putVolume) for ...]
section = AmericanOptionSection(spot, τ, quotes)
cal = calibrateAmericanSection(section, DiscreteDividendMarket(spot, r, r, dividends), pricer = AmericanFDPricer())
cal.market          #calibrated market: dividend amount or growth rate
cal.vols            #AmericanImpliedVolQuote per strike: callMid, callBid, callAsk, putMid, putBid, putAsk
otmVolatility(cal.vols[1], AQFED.TermStructure.forward(cal.market, τ)) #(vol, volume) of the out-of-the-money option, e.g. for a smile fit
```
The pricer is generic: any type implementing `priceAmerican(p, market, isCall, strike, τ, σ)` and `similar(p)` may be used,
for example `JuZhongPricer()` for the carry calibration when no dividend goes ex before the maturity (`carryPricer` keyword).
A full example on AAPL option chains is in `test/american_calibration_test.jl`.

# Forwards, rates and volatilities of a whole chain
`calibrateAmericanChain` (in `VolatilityModels`) removes the early exercise premium from the put-call parity, over several maturities. At each strike K,
the volatility of the out-of-the-money option prices both options, and gives the forward implied by this strike

    F_K = K + (C - P - [A_C - A_P - B (F - K)]) / B

with C, P the mid prices, A_C, A_P the American model prices, B the discount factor and F the current forward. The forward is a robust mean of the F_K
(weights 1/spread², outliers removed by Tukey's biweight), over the strikes within half a standard deviation. The premium is updated until F does not move.
This needs no European price, so that discrete dividends are allowed. The premium of an option assumes a constant volatility.

The discount rate and the growth rate are separate. The growth rate is free at each maturity, and the discount rate is
- given by a curve: `discount = τ -> zeroRate(τ)`, the best choice,
- tied to the growth rate: `borrow = 0.0` for a stock whose dividends are all in the market and without borrow cost: this gives a discount curve,
- or fitted to the slopes of the parity, one rate for the chain (default). The slopes of short maturities are noisy, and each is weighted by its precision.

Example on two maturities of AAPL, with known proportional dividends (run from the `test` directory):
```julia
using AQFED, AQFED.TermStructure, AQFED.VolatilityModels
include("american_calibration_data.jl") #loadAmericanSection, aaplDividends
files = ("aapl_20160212_20160304.csv", "aapl_20160212_20180119.csv")
sections = [loadAmericanSection(joinpath("data", "american", f))[1] for f in files]
market = DiscreteDividendMarket(93.7, 0.0114, 0.0114, aaplDividends(Date(2016, 2, 12), 93.7))
chain = calibrateAmericanChain(sections, market, discount = τ -> 0.0114)
for (o, vols) in zip(chain.forwards, chain.vols)
    println("τ=", round(o.τ, digits = 3), " F=", round(o.forward, digits = 3), " ± ", round(o.stderr, digits = 3), " μ=", round(100o.market.μ, digits = 2), "% rejected ", o.rejected)
    smile = [(v.strike, otmVolatility(v, o.forward)[1]) for v in vols] #out-of-the-money volatilities of the mid prices
end
```
Example on a chain without discrete dividends, priced here with r=4% and μ=3%. The rate is fitted, and the pricer is Andersen-Lake (`AndersenLakePricer`):
```julia
import AQFED.American: priceAmerican
model = DiscreteDividendMarket(100.0, 0.04, 0.03)
quoted(isCall, K, τ) = (p = priceAmerican(AndersenLakePricer(), model, isCall, K, τ, 0.3 - 0.1log(K / 100)); (p - 0.05, p + 0.05))
sections = [AmericanOptionSection(100.0, τ, [AmericanOptionQuote(K, quoted(true, K, τ)..., 1.0, quoted(false, K, τ)..., 1.0) for K in 80.0:5.0:125.0]) for τ in (0.5, 1.0, 2.0)]
chain = calibrateAmericanChain(sections, DiscreteDividendMarket(100.0, 0.02, 0.02))
[(o.forward, o.market.r, o.market.μ) for o in chain.forwards] #r=0.04, μ=0.03
```
Use `spot = nothing` when the spot was not recorded at the same time as the options: it is then the discounted forward of the first maturity.

## Figure

![American put (Ju-Zhong approximation) and European put on a ](../../resources/images/american_put_prices.png)

*American put (Ju-Zhong approximation) and European put on a stock without dividends, σ = 30%, r = 5%, K = 100. The gap is the early-exercise premium.*

Code that generates the figure (run from the repository root with CairoMakie installed):

```julia
using AQFED, CairoMakie
import AQFED.American: priceAmerican, JuZhongPricer
import AQFED.TermStructure: DiscreteDividendMarket, Dividend
import AQFED.Black

# American put on a stock without dividends (Ju-Zhong approximation) vs European put
strike = 100.0; tte = 1.0; vol = 0.3; r = 0.05
spots = collect(range(60.0, 140.0, length=81))
market(spot) = DiscreteDividendMarket(spot, r, r, Dividend{Float64}[])
americanPut = [priceAmerican(JuZhongPricer(), market(s), false, strike, tte, vol) for s in spots]
europeanPut = [Black.blackScholesFormula(false, strike, s * exp(r * tte), vol^2 * tte, 1.0, exp(-r * tte)) for s in spots]

fig = Figure(size=(800, 450))
ax = Axis(fig[1, 1], xlabel="spot", ylabel="put price", title="American vs European put (σ = 30%, r = 5%, K = 100)")
lines!(ax, spots, europeanPut, label="European")
lines!(ax, spots, americanPut, label="American (Ju-Zhong)")
lines!(ax, spots, max.(strike .- spots, 0.0), linestyle=:dash, color=:gray, label="intrinsic value")
axislegend(ax, position=:rt)
save("resources/images/american_put_prices.png", fig, px_per_unit=2)
```
