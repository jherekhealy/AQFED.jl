# Products of the broadcast grammar (AQFED.PayoffLib) against exact values under Ho-Lee and lognormal models, and the
# block engine against the scalar reference path by path.
module PayoffProductsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
using AQFED.PayoffLib: @rule, on, set, pay
import Distributions: Normal, cdf

const n = 200_000
const obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
const mL = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)             # stochastic rates and correlation
const m0 = PL.HoLee(100.0, 0.2, 0.0, 0.0, 0.0)               # no rates: exact checks
price(p, m, n=n) = PL.price(PL.Digital(), p, m, n; threaded=false)
# largest difference relative to the largest value
function blockVsScalar(p, m)
    a = PL.price(PL.Logistic(0.5), p, m, 2000; threaded=false)[3]
    b = PL.priceScalar(PL.Logistic(0.5), p, m, 2000)[3]
    return maximum(abs.(a .- b)) / max(1.0, maximum(abs.(b)))
end

@testset "Payoff products: KIKO, variance, volatility, geometric Asian, corridor" begin
    T, σ = obs[end], 0.2
    dt = diff([0.0; obs])
    # KIKO knocked in at once, never out, is the vanilla call on the same paths (same grid)
    k1 = PL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:down, koLevel=1e9, koDir=:up, type=1)
    v1 = PL.Product(state=(;), rules=[(@rule on(obs) do st, m
            set()
        end), (@rule on(T) do st, m
            pay(m.payDate, max.(m.S .- 100.0, 0.0))
        end)])
    @test maximum(abs.(price(k1, mL)[3] .- price(v1, mL)[3])) < 1e-12
    @test price(PL.kiko(obs=obs, K=100.0, kiLevel=1e9, kiDir=:up, koLevel=0.0, koDir=:up, type=1), mL, 10_000)[1] == 0
    # variance swap, exact mean
    ann = 1 / T
    Es2 = sum(σ^2 .* dt .+ (σ^2 .* dt ./ 2) .^ 2)
    vs = PL.varSwap(obs=[0.0; obs], K=0.04, annual=ann)
    r = price(vs, m0)
    @test abs(r[1] - (ann * Es2 - 0.04)) < 4 * r[2]
    # geometric Asian, closed form
    nA = length(obs)
    mu = log(100.0) - σ^2 / (2 * nA) * sum(obs)
    vG = σ^2 / nA^2 * sum(min(obs[i], obs[j]) for i in 1:nA, j in 1:nA)
    d1 = (mu + vG - log(100.0)) / sqrt(vG)
    exactG = exp(mu + vG / 2) * cdf(Normal(), d1) - 100.0 * cdf(Normal(), d1 - sqrt(vG))
    g = price(PL.geometricAsian(obs=obs, strike=100.0), m0)
    @test abs(g[1] - exactG) < 4 * g[2]
    # volatility swap below the square root of the variance (Jensen)
    @test price(PL.volSwap(obs=[0.0; obs], K=0.0, u=1.0), m0)[1] < sqrt(Es2)
    # corridor variance without knock-out, full corridor: linear in the realized variance
    cv = PL.corridorVarKO(obs=[0.0; obs], vega1=1000.0, K1=20.0, vega2=0.0, K2=20.0, lowerPct=0.0, upperPct=1e9, koPct=1e9)
    cr = price(cv, m0)
    @test abs(cr[1] - 1000.0 / 40 * (1.0e4 * 252 * Es2 / nA - 400.0)) < 4 * cr[2]
    for (p, m) in ((k1, mL), (vs, m0), (PL.geometricAsian(obs=obs, strike=100.0), mL),
        (PL.corridorVarKO(obs=[0.0; obs], vega1=1000.0, K1=20.0, vega2=500.0, K2=25.0, koPct=1.1), mL))
        @test blockVsScalar(p, m) < 1e-10
    end
end

@testset "Payoff products: return swaps, spread and dividend swaps" begin
    r0, s = 0.03, 0.01
    m0r = PL.HoLee(100.0, 0.2, 0.0, r0, 0.0)
    within(x, exact) = abs(x[1] - exact) < 4 * x[2] + 1e-12
    @test within(price(PL.totalReturnSwap(T=1.0), mL), 0.0)
    trs1 = PL.totalReturnSwap(T=1.0, spread=s)
    @test within(price(trs1, m0r), -s * exp(-r0))
    @test within(price(PL.totalReturnSwap(T=1.0, dividends=[(0.5, 0.02)]), m0r), 0.02)
    @test within(price(PL.priceReturnSwap(T=1.0), mL), 0.0)
    dates = [0.0, 0.5, 1.0]
    @test within(price(PL.indexReturnSwap(dates=dates, spread=s), m0r),
        -s * 100.0 * sum((dates[k] - dates[k-1]) * exp(-r0 * (dates[k] - dates[k-1])) for k in 2:3))
    @test within(price(PL.indexReturnSwap(dates=dates, spread=0.0), mL), 0.0)
    m2 = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.0, 0.0, [1.0 0.0 0.0; 0.0 1.0 0.4; 0.0 0.4 1.0])
    @test within(price(PL.spreadSwap(T=1.0, weights=[2.0, -1.0], constant=0.0), m2), 110.0)
    q, K = 0.01, 4.0
    qo = [0.25, 0.5, 0.75, 1.0]
    ds = PL.dividendSwap(obs=qo, yields=fill(q, 4), strike=K)
    @test within(price(ds, m0r), sum(q * 100.0 * exp(-r0 * (1.0 - t)) for t in qo) - K * exp(-r0))
    for (p, m) in ((trs1, m0r), (PL.indexReturnSwap(dates=dates, spread=s), m0r), (ds, m0r),
        (PL.spreadSwap(T=1.0, weights=[2.0, -1.0]), m2))
        @test blockVsScalar(p, m) < 1e-10
    end
end

@testset "Payoff products: elevator, lookback, dispersion, worst-of" begin
    e = price(PL.elevatorNote(obs=[0.0, 1.0], notional=1.0), m0)
    @test abs(e[1] - (2 * cdf(Normal(), 0.1) - 1)) < 4 * e[2]
    obsL = collect(range(1 / 12, stop=1.0, step=1 / 12))
    @test price(PL.lookbackMaxCall(obs=obsL, strike=100.0), m0)[1] > 7.97      # above the European call
    S0, vols = [100.0, 90.0, 110.0], [0.2, 0.25, 0.3]
    C = [1.0 0.0 0.0 0.0; 0.0 1.0 0.5 0.3; 0.0 0.5 1.0 0.4; 0.0 0.3 0.4 1.0]
    m3r = PL.assetModel(S0, vols, 0.0, 0.0, C)
    mL3 = PL.assetModel(S0, vols, 0.03, 0.01, C)
    qo = collect(range(0.25, stop=1.0, step=0.25))
    @test abs(price(PL.dispersionCall(obs=qo, n=1, K=0.0), m0, 10_000)[1]) < 1e-12
    d0 = price(PL.dispersionCall(obs=qo, n=3, K=0.0), m3r)
    @test d0[1] > 0 && price(PL.dispersionCall(obs=qo, n=3, K=0.24), m3r)[1] < d0[1]
    w1 = price(PL.worstOfAutocall(obs=qo, n=1, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m0)
    @test abs(w1[1] - 1) < 4 * w1[2]
    w0 = price(PL.worstOfAutocall(obs=qo, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=0.0), m3r)
    @test abs(w0[1] - 1) < 1e-12
    w3 = price(PL.worstOfAutocall(obs=qo, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m3r)
    @test 0 < w3[1] < 1
    for (p, m) in ((PL.elevatorNote(obs=[0.0, 0.5, 1.0]), mL), (PL.lookbackMaxCall(obs=obsL, strike=100.0), mL),
        (PL.dispersionCall(obs=qo, n=3, K=0.24), mL3),
        (PL.worstOfAutocall(obs=qo, n=3, barrier=1.0, couponBarrier=0.9, coupon=0.05, protection=0.6), mL3))
        @test blockVsScalar(p, m) < 1e-10
    end
end
end # module
