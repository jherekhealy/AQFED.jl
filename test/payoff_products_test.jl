# Products of the payoff language against exact values, on lognormal paths with deterministic or Ho-Lee rates.
module PayoffProductsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
using AQFED.PathLib: Product, on, pay
import AQFED.TermStructure: ConstantRateCurve
import Distributions: Normal, cdf

const n = 2^17
const obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
# generators on the dates of a book: one asset, flat rate r0, or a Ho-Lee rate (volatility σr, correlation ρ)
flat1(r0=0.0) = ds -> MC.blackPathGen([100.0], [0.2], r0, [0.0], ones(1, 1), ds)
const m0, m0r = flat1(0.0), flat1(0.03)
const mL = ds -> MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), ds;
    rate=MC.HullWhite1F(0.0, 0.01, ConstantRateCurve(0.03)), rateCorrelation=[0.6])
basket(S0, vols, corr, r0=0.0) = ds -> MC.blackPathGen(S0, vols, r0, zeros(length(S0)), corr, ds)
function price(p, mk, n=n)
    bk = Book([p])
    m, se, _ = priceBookStats(bk, mk(bk.ds), n)
    return m[1], se[1]
end
# path values of two products on the same paths (one book, so one grid)
function pathValues(a, b, mk; rows=2^13)
    bk = Book([a, b])
    g = mk(bk.ds)
    buf = newBlock(g, length(bk.ds), rows)
    fillBook!(buf, g, bk.ds, 0, rows, rows; seed=7, qmc=true)
    return [NL.evalAny(Digital(), bk.prods[k], bk.entries[k], g, buf, rows) for k in 1:2]
end
within(x, exact) = abs(x[1] - exact) < 4 * x[2] + 1e-12

@testset "Payoff products: KIKO, variance, volatility, geometric Asian, corridor" begin
    T, σ = obs[end], 0.2
    dt = diff([0.0; obs])
    # KIKO knocked in at once, never out, is the vanilla call on the same paths
    k1 = NL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:down, koLevel=1e9, koDir=:up, type=1)
    v1 = Product(rules=[on(T) do st, m
        pay(m.payDate, max(m.S - 100.0, 0.0))
    end])
    a, b = pathValues(k1, v1, mL)
    @test maximum(abs.(a .- b)) < 1e-12
    @test price(NL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:up, koLevel=0.0, koDir=:up, type=1), mL, 2^12)[1] == 0
    # variance swap, exact mean
    ann = 1 / T
    Es2 = sum(σ^2 .* dt .+ (σ^2 .* dt ./ 2) .^ 2)
    @test within(price(NL.varSwap(obs=[0.0; obs], K=0.04, annual=ann), m0), ann * Es2 - 0.04)
    # geometric Asian, closed form
    nA = length(obs)
    mu = log(100.0) - σ^2 / (2 * nA) * sum(obs)
    vG = σ^2 / nA^2 * sum(min(obs[i], obs[j]) for i in 1:nA, j in 1:nA)
    d1 = (mu + vG - log(100.0)) / sqrt(vG)
    @test within(price(NL.geometricAsian(obs=obs, strike=100.0), m0),
        exp(mu + vG / 2) * cdf(Normal(), d1) - 100.0 * cdf(Normal(), d1 - sqrt(vG)))
    # volatility swap below the square root of the variance (Jensen)
    @test price(NL.volSwap(obs=[0.0; obs], K=0.0, u=1.0), m0)[1] < sqrt(Es2)
    # corridor variance without knock-out, full corridor: linear in the realized variance
    cv = NL.corridorVarKO(obs=[0.0; obs], vega1=1000.0, K1=20.0, vega2=0.0, K2=20.0, lowerPct=0.0, upperPct=1e9, koPct=1e9)
    @test within(price(cv, m0), 1000.0 / 40 * (1.0e4 * 252 * Es2 / nA - 400.0))
end

@testset "Payoff products: return swaps, spread and dividend swaps" begin
    r0, s = 0.03, 0.01
    @test within(price(NL.totalReturnSwap(T=1.0), mL), 0.0)
    @test within(price(NL.totalReturnSwap(T=1.0, spread=s), m0r), -s * exp(-r0))
    @test within(price(NL.totalReturnSwap(T=1.0, dividends=[(0.5, 0.02)]), m0r), 0.02)
    @test within(price(NL.priceReturnSwap(T=1.0), mL), 0.0)
    dates = [0.0, 0.5, 1.0]
    @test within(price(NL.indexReturnSwap(dates=dates, spread=s), m0r),
        -s * 100.0 * sum((dates[k] - dates[k-1]) * exp(-r0 * (dates[k] - dates[k-1])) for k in 2:3))
    @test within(price(NL.indexReturnSwap(dates=dates, spread=0.0), mL), 0.0)
    m2 = basket([100.0, 90.0], [0.2, 0.25], [1.0 0.4; 0.4 1.0])
    @test within(price(NL.spreadSwap(T=1.0, weights=[2.0, -1.0], constant=0.0), m2), 110.0)
    q, K = 0.01, 4.0
    qo = [0.25, 0.5, 0.75, 1.0]
    @test within(price(NL.dividendSwap(obs=qo, yields=fill(q, 4), strike=K), m0r),
        sum(q * 100.0 * exp(-r0 * (1.0 - t)) for t in qo) - K * exp(-r0))
end

@testset "Payoff products: elevator, lookback, dispersion, worst-of" begin
    @test within(price(NL.elevatorNote(obs=[0.0, 1.0], notional=1.0), m0), 2 * cdf(Normal(), 0.1) - 1)
    obsL = collect(range(1 / 12, stop=1.0, step=1 / 12))
    @test price(NL.lookbackMaxCall(obs=obsL, strike=100.0), m0)[1] > 7.97      # above the European call
    m3r = basket([100.0, 90.0, 110.0], [0.2, 0.25, 0.3], [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
    qo = collect(range(0.25, stop=1.0, step=0.25))
    @test abs(price(NL.dispersionCall(obs=qo, n=1, K=0.0), m0, 2^12)[1]) < 1e-12
    d0 = price(NL.dispersionCall(obs=qo, n=3, K=0.0), m3r)
    @test d0[1] > 0 && price(NL.dispersionCall(obs=qo, n=3, K=0.24), m3r)[1] < d0[1]
    @test within(price(NL.worstOfAutocall(obs=qo, n=1, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m0), 1.0)
    w0 = price(NL.worstOfAutocall(obs=qo, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=0.0), m3r)
    @test abs(w0[1] - 1) < 1e-12
    w3 = price(NL.worstOfAutocall(obs=qo, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m3r)
    @test 0 < w3[1] < 1
end
end # module
