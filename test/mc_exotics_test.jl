# Discretely monitored exotics written as scripts of the payoff language, on the paths of the local volatility generator
# (a flat surface, so Black-Scholes), against analytic prices. The payoff objects of AQFED.MonteCarlo are checked
# against the scripts path by path.
module MCExoticsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
using AQFED.PathLib: Product, on, set, pay, terminate, above, discretize
import AQFED.TermStructure: SVISection, VarianceSurfaceBySection, LocalVolatilityModel
import AQFED.Random: ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import AQFED.Black: AnalyticBarrierEngine, BarrierPayoff, calculate, calculateOneTouch, DownIn, UpIn, DownOut, UpOut
import AQFED.Math: normcdf

const n = 1 << 16
flatModel(σ, r, q, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]), r, q)
stats(v) = (mean(v), std(v) / sqrt(length(v)))

# discounted value of each script on each path (columns: scripts), and the paths
function scriptValues(scripts, model, spot; dtmax=1.0 / 52)
    bk = Book(scripts)
    g = lvGen([model], [spot], ones(1, 1), bk.ds; dtmax=dtmax)
    buf = newBlock(g, length(bk.ds), n)
    fillBook!(buf, g, bk.ds, 0, n, n; seed=7, qmc=true)
    return [copy(NL.evalAny(Digital(), bk.prods[k], bk.entries[k], g, buf, n)) for k in eachindex(scripts)], bk.ds, buf
end
# the values of a payoff object on the same paths
function payoffValues(payoff, ds, buf, df)
    cols = [findfirst(==(t), ds) for t in MC.specificTimes(payoff)]
    return [MC.evaluatePayoffOnPath(payoff, @view(buf.S[p, cols, 1]), df) for p in 1:n]
end
maxDiff(a, b) = maximum(abs.(a .- b))

# ---- the scripts ----

vanilla(isCall, strike, T) = Product(rules=[on(T) do st, m
    pay(m.payDate, max(isCall ? m.S - strike : strike - m.S, 0.0))
end])

function discreteBarrier(isCall, strike, level, isUp, isIn, barrierTimes, T)
    Product(state=(hit=0.0,), rules=[
        on(barrierTimes) do st, m
            crossed = isUp ? above(m, m.S, level) : above(m, level, m.S)
            set(hit = st.hit + (1 - st.hit) * crossed)
        end,
        on(T) do st, m
            alive = isIn ? st.hit : 1 - st.hit
            pay(m.payDate, alive * max(isCall ? m.S - strike : strike - m.S, 0.0))
        end])
end

# called at coupons[k] on the first date above levels[k]*reference, else 1 at maturity, or the performance if it is
# below the protection
function protectedAutocall(obs, levels, coupons; reference, protection=0.0)
    Product(rules=[
        on(obs) do st, m
            called = above(m, m.S, levels[m.k] * reference)
            pay(m.payDate, called * coupons[m.k]), terminate(called)
        end,
        on(obs[end]) do st, m
            x = m.S / reference
            safe = above(m, x, protection)
            pay(m.payDate, safe + (1 - safe) * x)
        end])
end

@testset "Discrete barrier options" begin
    σ, r, q, spot, T, nObs = 0.25, 0.03, 0.01, 100.0, 1.0, 52
    model, df = flatModel(σ, r, q, spot), exp(-r * T)
    barrierTimes = collect(range(T / nObs, T, length=nObs))
    β = 0.5826 * σ * sqrt(T / nObs) #Broadie-Glasserman-Kou continuity correction of the barrier
    an = AnalyticBarrierEngine(spot, σ^2 * T, exp(-(r - q) * T), df, df)
    for (level, isUp, kinds) in ((130.0, true, (UpOut, UpIn)), (80.0, false, (DownOut, DownIn))), isCall in (true, false)
        scripts = [vanilla(isCall, 100.0, T), discreteBarrier(isCall, 100.0, level, isUp, false, barrierTimes, T),
            discreteBarrier(isCall, 100.0, level, isUp, true, barrierTimes, T)]
        (van, out, in), ds, buf = scriptValues(scripts, model, spot)
        @test maxDiff(out .+ in, van) < 1e-12 #in-out parity on each path
        for (kind, v) in zip(kinds, (out, in))
            p, stderr = stats(v)
            shifted = isUp ? level * exp(β) : level * exp(-β)
            #the continuity correction is an approximation of order O(Δt)
            @test abs(p - calculate(an, BarrierPayoff(isCall, 100.0, shifted, 0.0, kind))) < 3 * stderr + 0.02
            @test maxDiff(v, payoffValues(MC.DiscreteBarrierOption(isCall, 100.0, level, kind, barrierTimes, T), ds, buf, df)) < 1e-11
        end
    end
end

@testset "Discrete one-touch" begin
    σ, spot, T, nObs = 0.25, 100.0, 1.0, 52
    model = flatModel(σ, 0.0, 0.0, spot) #with zero rates, the payment at maturity is equivalent to the payment at hit
    barrierTimes = collect(range(T / nObs, T, length=nObs))
    β = 0.5826 * σ * sqrt(T / nObs)
    an = AnalyticBarrierEngine(spot, σ^2 * T, 1.0, 1.0, 1.0)
    for (isDown, level) in ((true, 85.0), (false, 115.0))
        #the continuously monitored product of the library, on the barrier times
        script = discretize(NL.oneTouch(T=T, level=level, dir=isDown ? :down : :up, atHit=false), barrierTimes)
        (v,), ds, buf = scriptValues([script], model, spot)
        p, stderr = stats(v)
        @test abs(p - calculateOneTouch(an, isDown, isDown ? level * exp(-β) : level * exp(β), 1.0)) < 3 * stderr
        payoff(; kw...) = payoffValues(MC.DiscreteOneTouch(isDown, level, barrierTimes, 1.0; kw...), ds, buf, 1.0)
        @test maxDiff(v, payoff()) == 0
        #the smoothed one touch is close for a small width, and larger with the uniform kernel than with the Epanechnikov kernel
        pE, pU = mean(payoff(width=2.0, kernel=MC.EpanechnikovKernel())), mean(payoff(width=2.0))
        @test abs(pE - p) < 3 * stderr
        @test pU >= pE
    end
end

@testset "Autocall note" begin
    σ, r, q, spot, T = 0.25, 0.03, 0.01, 100.0, 1.0
    model = flatModel(σ, r, q, spot)
    df, F = exp(-r * T), spot * exp((r - q) * T)
    #single observation with the capital protection at the autocall level: a digital call and a share below the level
    level, coupon = 1.05, 1.08
    d1 = (log(F / (level * spot)) + σ^2 * T / 2) / (σ * sqrt(T))
    d2 = d1 - σ * sqrt(T)
    (v,), ds, buf = scriptValues([protectedAutocall([T], [level], [coupon]; reference=spot, protection=level)], model, spot)
    p, stderr = stats(v)
    @test abs(p - df * (coupon * normcdf(d2) + F / spot * normcdf(-d1))) < 3 * stderr
    #quarterly observations: called at the first date, never called, and two autocall levels
    times = [0.25, 0.5, 0.75, 1.0]
    coupons = [1.02, 1.04, 1.06, 1.08]
    dfs = exp.(-r .* times)
    cases = [(zeros(4), 0.0), (fill(Inf, 4), 0.0), (fill(1.0, 4), 0.7), (fill(1.1, 4), 0.7)]
    values, ds, buf = scriptValues([protectedAutocall(times, l, coupons; reference=spot, protection=b) for (l, b) in cases], model, spot)
    @test maxDiff(values[1], coupons[1] * dfs[1]) < 1e-14
    @test maxDiff(values[2], df) < 1e-14
    @test mean(values[3]) > mean(values[4]) #the price decreases with the autocall level
    for (v, (l, b)) in zip(values, cases)
        @test maxDiff(v, payoffValues(MC.AutocallNote(times, l, coupons, dfs; reference=spot, protectionLevel=b), ds, buf, df)) < 1e-14
    end
    @test_throws DimensionMismatch MC.AutocallNote(times, fill(1.0, 3), coupons, dfs)
end

#a payoff object under local volatility: MC.simulate draws its paths from the same generator
@testset "Payoff object under local volatility" begin
    σ, r, q, spot, T = 0.25, 0.03, 0.01, 100.0, 1.0
    model, df = flatModel(σ, r, q, spot), exp(-r * T)
    payoff = MC.DiscreteBarrierOption(true, 100.0, 130.0, UpOut, [0.25, 0.5, 0.75, 1.0], T)
    nd = MC.ndims(model, MC.specificTimes(payoff), 1.0 / 52)
    p, stderr = MC.simulate(ScrambledSobolSeq(nd, n, Owen(30, ScramblingRngAdapter(Blabla8()))), model, spot, payoff, 0, n, 1.0 / 52)
    (v,), = scriptValues([discreteBarrier(true, 100.0, 130.0, true, false, [0.25, 0.5, 0.75, 1.0], T)], model, spot)
    @test abs(p - mean(v)) < 3 * hypot(stderr, stats(v)[2])
end
end
