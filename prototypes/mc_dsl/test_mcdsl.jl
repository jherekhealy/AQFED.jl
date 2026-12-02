using Test, Random, Statistics
using AQFED
include(joinpath(@__DIR__, "mcdsl.jl"))
using .MCDSL
import AQFED.Black: blackScholesFormula

# Path-by-path reference for the products, with the same normals as the engine.
# For each chunk the normals are drawn exactly as in `simulate`, and each path is then evaluated
# with scalar code. Any difference from the vectorized engine is a bug in the event semantics.
function blockwise(payoffPath, script, model, nPaths; seed=1234)
    ds = groupDates(script)
    ng = length(ds)
    Z = zeros(MCDSL.CHUNK, ng, 3)
    sc = MCDSL.allocScenarios(model, MCDSL.CHUNK, ng)
    out = Float64[]
    for c in 1:cld(nPaths, MCDSL.CHUNK)
        n = min(c * MCDSL.CHUNK, nPaths) - (c - 1) * MCDSL.CHUNK
        rng = Xoshiro(seed + 1_000_003 * c)
        randn!(rng, Z)
        MCDSL.generate!(model, sc, Z, ds)
        for p in 1:n
            push!(out, payoffPath(ds, sc.aux.W[p, :], sc.aux.IW[p, :], sc.logS[p, :]))
        end
    end
    return out
end

function refAutocall(model, obsTimes, coupon, barrier)
    T = obsTimes[end]
    return (ds, W, IW, logS) -> begin
        S0 = model.spot
        ko = false
        pv = -1.0
        for (g, t) in enumerate(ds)
            S = exp(logS[g])
            if t == 0.0
                S0 = S
            elseif t < T
                if !ko && S >= barrier * S0
                    pv += coupon * MCDSL.discountFactor(model, t, W[g], IW[g], t)
                    ko = true
                end
            else
                if !ko
                    pv += MCDSL.discountFactor(model, t, W[g], IW[g], t)
                end
            end
        end
        pv
    end
end

function refAccumulator(model, times, strike, barrier, lag, payEvery)
    return (ds, W, IW, logS) -> begin
        Q = 0.0
        ko = false
        pv = 0.0
        for (i, t) in enumerate(times)
            g = i
            S = exp(logS[g])
            if !ko
                Q += S > strike ? 1200.0 : 600.0
            end
            if !ko && S >= barrier
                pv += Q * (S - strike) * MCDSL.discountFactor(model, t, W[g], IW[g], t + lag)
                ko = true
            end
            if i % payEvery == 0
                if !ko
                    pv += Q * (S - strike) * MCDSL.discountFactor(model, t, W[g], IW[g], t)
                    Q = 0.0
                end
            end
        end
        pv
    end
end

detModel = HoLeeEquity(100.0, 0.2, 0.0, 0.03, 0.0)
flatModel = FlatRateEquity(100.0, 0.2, 0.03)
stoModel = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
N = 400_000

@testset "deterministic rates, European call vs Black" begin
    K, T = 105.0, 1.0
    r, sig = detModel.r0, detModel.sigmaS
    F = detModel.spot * exp(r * T)
    bs = exp(-r * T) * blackScholesFormula(true, K, F, sig^2 * T, 1.0, 1.0)
    mc, se = price(vanilla(strike=K, T=T), detModel, N)
    @test abs(mc - bs) < 4se
end

@testset "delayed payment is discounted from the pay date" begin
    K, T, lag = 105.0, 1.0, 0.5
    r, sig = detModel.r0, detModel.sigmaS
    F = detModel.spot * exp(r * T)
    bs = exp(-r * (T + lag)) * blackScholesFormula(true, K, F, sig^2 * T, 1.0, 1.0)
    mc, se = price(vanilla(strike=K, T=T, payDelay=lag), detModel, N)
    @test abs(mc - bs) < 4se
end

@testset "zero-coupon bond under stochastic rates" begin
    # E[P(t,T)/B(t)] = P(0,T) = exp(-r0 T) for the Ho-Lee model with flat curve
    t, T = 1.0, 3.0
    s = Script((;), [Pay(t, T, (v, S) -> 1.0)])
    mc, se = price(s, stoModel, N)
    @test abs(mc - exp(-stoModel.r0 * T)) < 4se
end

@testset "discounted stock is a martingale under correlated stochastic rates" begin
    T = 2.0
    s = Script((;), [Pay(T, T, (v, S) -> S)])
    mc, se = price(s, stoModel, N)
    @test abs(mc - stoModel.spot) < 4se
end

@testset "flat rate model agrees with Ho-Lee with zero rate volatility (statistically)" begin
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    s = autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
    m1, se1 = price(s, flatModel, N)
    m2, se2 = price(s, detModel, N)
    @test abs(m1 - m2) < 4 * sqrt(se1^2 + se2^2)
end

@testset "block size does not change the result" begin
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    s = autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
    a = MCDSL.simulate(s, stoModel, 10_000)
    b = MCDSL.simulate(s, stoModel, 10_000; blockSize=37)
    @test a == b
end

@testset "vectorized engine vs path-wise reference: autocall" begin
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    s = autocall(obsTimes=obs, coupon=0.05, barrier=1.0)
    pvDSL = MCDSL.simulate(s, stoModel, 5_000)
    pvRef = blockwise(refAutocall(stoModel, obs, 0.05, 1.0), s, stoModel, 5_000)
    @test maximum(abs.(pvDSL .- pvRef)) < 1e-12
end

@testset "vectorized engine vs path-wise reference: accumulator with payment lag" begin
    times = collect(range(1 / 12, stop=1.0, step=1 / 12))
    s = accumulator(times=times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)
    pvDSL = MCDSL.simulate(s, stoModel, 5_000)
    pvRef = blockwise(refAccumulator(stoModel, times, 100.0, 110.0, 1 / 12, 3), s, stoModel, 5_000)
    @test maximum(abs.(pvDSL .- pvRef)) < 1e-9 * maximum(abs.(pvRef))
end

@testset "one-period cliquet is the vanilla on the return" begin
    # payoff max(S_T/S0 - 1 - K, 0) = vanilla with strike (1+K) S0, divided by S0
    K, T = 0.02, 1.0
    s = cliquet(obsTimes=[T], localCap=Inf, localFloor=-Inf, cap=Inf, floor=0.0, strike=K)
    mc, se = price(s, flatModel, N)
    bs, _ = price(vanilla(strike=(1 + K) * flatModel.spot, T=T), flatModel, N)
    @test abs(mc - bs / flatModel.spot) < 4 * se + 1e-3 * bs / flatModel.spot
end

@testset "Asian with one fixing is the vanilla" begin
    K, T = 100.0, 1.0
    a, se = price(asian(obsTimes=[T], strike=K), flatModel, N)
    v, _ = price(vanilla(strike=K, T=T), flatModel, N)
    @test abs(a - v) < 4se
end

@testset "payments visitor" begin
    times = collect(range(1 / 12, stop=1.0, step=1 / 12))
    s = accumulator(times=times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)
    pays = payments(s)
    @test length(pays) == 12 + 4 # one knock-out pay per date, one periodic pay per quarter
    @test all(p -> p[2] >= p[1], pays)
end
