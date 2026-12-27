# The backward pricer PathPDE.priceBackward: closed forms, Monte Carlo on the same products, touch rules, matrix scripts.
module PathPDETest
using AQFED, Test, AQFED.PathPDE, AQFED.TermStructure
import AQFED.PathLib as PL
import AQFED.MonteCarlo as MC
import AQFED.FDM
import AQFED.Black: blackScholesFormula, AnalyticBarrierEngine, calculateOneTouch, calculateUpInDownOutEnd
import CharFuncPricing as CF
using AQFED.PathLib: Product, on, touch, choice, set, pay, terminate, above, bermudan, exercise, seasoned

const S0, T = 100.0, 1.0
black = ConstantBlackModel(0.25, 0.03, 0.01)
smile = VarianceSurfaceBySection([SVISection(0.04, 0.1, -0.7, 1.0, 0.0, 0.3, 100.0)], [1.0])
lv = LocalVolatilityModel(smile, 0.03, 0.01)
hp = CF.HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
heston = HestonModel(hp, 0.03, 0.01)
F, df = 100 * exp(0.02), exp(-0.03)
call(K) = PL.basketCall(T=T, weights=[1.0], strike=K)
noDividend = CapitalizedDividend{Float64}[]

@testset "Backward pricer PathPDE" begin
@testset "Vanilla options under Black, local volatility and Heston" begin
    cos = CF.makeCosCharFuncPricer(CF.DefaultCharFunc(hp), T, 4096, 16)
    for K in (80.0, 100.0, 120.0)
        bs(v) = blackScholesFormula(true, K, S0, v * T, exp(-0.02), df)
        for scheme in (:TRBDF2, :RKG2)
            @test priceBackward(call(K), black, S0; points=[K], scheme=scheme).price ≈ bs(0.0625) atol = 3e-3
            @test priceBackward(call(K), lv, S0; points=[K], scheme=scheme).price ≈ bs(varianceByLogmoneyness(smile, log(K / F), T)) atol = 4e-3
        end
        @test priceBackward(call(K), heston, S0; points=[K]).price ≈ CF.priceEuropean(cos, true, K, F, T, df) atol = 6e-3
    end
    # the one-dimensional solvers of FDM use the local volatility too, and not the at-the-money one
    ref = blackScholesFormula(true, 130.0, S0, varianceByLogmoneyness(smile, log(130 / F), T), exp(-0.02), df)
    for pricer in (FDM.priceTRBDF2, FDM.priceRKG2, FDM.priceRKL2)
        @test pricer(FDM.VanillaEuropean(true, 130.0, T), S0, lv, noDividend; M=401, N=201)(S0) ≈ ref atol = 2e-3
    end
end

@testset "Stages of the explicit schemes after a short first step" begin
    script = FDM.BackwardScript(FDM.on((V, S, Q, k) -> (V .= max.(S .- 100.0, 0.0)), T), FDM.on((V, S, Q, k) -> nothing, [0.9995]);
        nonSmoothPoints=[100.0])
    ref = blackScholesFormula(true, 100.0, S0, 0.0625, exp(-0.02), df)
    # the error of RKC2 is 3e-3 without the short step as well
    for (pricer, tol) in ((FDM.priceRKG2, 2e-3), (FDM.priceRKL2, 2e-3), (FDM.priceRKC2, 5e-3))
        @test pricer(script, S0, black, noDividend; M=401, N=51)(S0) ≈ ref atol = tol
    end
end

# the same product objects in both engines, tolerance: Monte Carlo error (Sobol, below the naive one) plus grid error
@testset "Path dependent products against Monte Carlo" begin
    monthly, weekly, quarterly = collect(1:12) ./ 12, collect(1:52) ./ 52, collect(1:4) ./ 4
    products = [
        "accumulator" => PL.accumulator(times=weekly, periodic=monthly, strike=100.0, barrier=110.0, lag=0.0),
        "cliquet" => PL.cliquet(obs=monthly, localCap=0.05, localFloor=-0.05, cap=0.4, floor=0.0, strike=0.0, notional=100.0),
        "geared cliquet" => PL.gearedCliquet(obs=quarterly, cap=0.04, multiplier=0.97, premium=0.01, notional=100.0),
        "TARF" => PL.tarf(obs=monthly, strike=100.0, target=20.0),
        "leveraged TARF" => PL.leveragedTarf(obs=monthly, strike=98.0, target=20.0, last=:full),
        "memory express" => PL.memoryExpress(obs=quarterly, coupon=0.02, barrier=0.85, callLevel=1.05, notional=100.0),
        "Asian" => PL.asian(obs=monthly, strike=100.0),
        "lookback" => PL.lookbackMaxCall(obs=monthly, strike=100.0),
        "volatility swap" => PL.volSwap(obs=vcat(0.0, monthly), K=0.0, u=100.0),
        "KIKO" => PL.kiko(obs=monthly, K=100.0, kiLevel=85.0, koLevel=125.0, kind=:put),
        "elevator" => PL.elevatorNote(obs=quarterly, notional=100.0),
        "autocall" => PL.autocall(obs=quarterly, coupon=1.05, barrier=1.0)]
    book = PL.Book(last.(products))
    sources = [("Black", black, MC.blackPathGen([S0], [0.25], 0.03, [0.01], ones(1, 1), book.ds)),
        ("local volatility", lv, PL.lvGen([lv], [S0], ones(1, 1), book.ds; dtmax=1 / 200)),
        ("Heston", heston, PL.hestonGen(heston, S0, book.ds; dt=1 / 100, method=MC.DVSS2X()))]
    for (name, model, g) in sources
        mc, se, _ = PL.priceBookStats(book, g, 2^16)
        for (k, (product, p)) in enumerate(products)
            r = priceBackward(p, model, S0)
            abs(r.price - mc[k]) < 2.5 * se[k] || println(name, " ", product, " PDE ", r.price, " MC ", mc[k], " ± ", se[k])
            @test abs(r.price - mc[k]) < 2.5 * se[k]
        end
    end
    # the previous fixing is removed when the model is homogeneous, with the same price as on its grid
    p = products[2][2]
    reduced, full = priceBackward(p, black, S0), priceBackward(p, black, S0; similarity=false, nS=401)
    @test reduced.reduced === :Sprev && full.reduced === nothing && priceBackward(p, lv, S0).reduced === nothing
    @test reduced.price ≈ full.price rtol = 5e-3
    # an accumulator is affine in Q: two points are enough
    a = products[1][2]
    @test priceBackward(a, black, S0; states=(Q=2,)).price ≈ priceBackward(a, black, S0).price rtol = 1e-8
end

@testset "Touch rules" begin
    m = ConstantBlackModel(0.2, 0.0, 0.0)
    engine = AnalyticBarrierEngine(S0, 0.04, 1.0, 1.0, 1.0)
    @test priceBackward(PL.oneTouch(T=T, level=120.0, dir=:up), m, S0).price ≈ calculateOneTouch(engine, false, 120.0, 1.0) atol = 2e-5
    kiko(type) = PL.kikoTouch(T=T, K=80.0, kiLevel=120.0, kiDir=:up, koLevel=90.0, koDir=:down, type=type)
    @test priceBackward(kiko(2), m, S0; points=[80.0]).price ≈ calculateUpInDownOutEnd(engine, true, 80.0, 90.0, 120.0) atol = 1e-3
    @test priceBackward(kiko(1), m, S0; points=[80.0]).price < priceBackward(kiko(2), m, S0; points=[80.0]).price
    for model in (black, lv, heston)
        # paid at maturity, a double touch and a double no-touch make a bond
        p1 = priceBackward(PL.noTouch(T=T, lower=80.0, upper=120.0), model, S0).price
        p2 = priceBackward(PL.doubleTouch(T=T, lower=80.0, upper=120.0, atHit=false), model, S0).price
        @test p1 + p2 ≈ df atol = 1e-6
        # knock-in plus knock-out is the vanilla (knock-in: a kiko whose knock-out is out of reach)
        out = Product(rules=[touch((st, m) -> terminate(1.0), 85.0; dir=:down, to=T), on((st, m) -> pay(T, max(100.0 - m.S, 0.0)), T)])
        in = PL.kikoTouch(T=T, K=100.0, kiLevel=85.0, koLevel=1e4, kind=:put)
        put = Product(rules=[on((st, m) -> pay(T, max(100.0 - m.S, 0.0)), T)])
        opts = (points=[100.0], nS=301)
        @test priceBackward(out, model, S0; opts...).price + priceBackward(in, model, S0; opts...).price ≈
              priceBackward(put, model, S0; opts...).price atol = 5e-3
    end
    # several payments at the hit: with a lag after the hit, at the maturity with a lag
    lag = 2 / 52
    hit(f) = Product(rules=[touch((st, m) -> (f(m)..., terminate(1.0)), 120.0; dir=:up, to=T), on((st, m) -> pay(T, 0.0), T)])
    for model in (black, lv, heston)
        value(f) = priceBackward(hit(f), model, S0).price
        atHit, atEnd = value(m -> (pay(m.t, 1.0),)), value(m -> (pay(T, 1.0),))
        @test value(m -> (pay(m.t + lag, 3.0), pay(T + lag, 2.0))) ≈ (3atHit + 2atEnd) * exp(-0.03 * lag) rtol = 1e-12
    end
    # double knock-out against the solver of FDM, under local volatility
    dko = FDM.ContinuousDKO(FDM.VanillaEuropean(true, 100.0, T), 120.0, 80.0, 0.0, 0.0, T)
    ref = FDM.priceTRBDF2(dko, S0, lv, noDividend; M=801, N=401, grid=FDM.SmoothlyDeformedGrid(FDM.UniformGrid(false)))(S0)
    knock(level, dir) = touch((st, m) -> terminate(1.0), level; dir=dir, to=T)
    p = Product(rules=[knock(120.0, :up), knock(80.0, :down), on((st, m) -> pay(T, max(m.S - 100, 0.0)), T)])
    @test priceBackward(p, lv, S0; points=[100.0]).price ≈ ref atol = 3e-4
    # monitored on dates: the Monte Carlo price, and more than the continuous one
    window = PL.oneTouch(T=T, level=115.0, dir=:up, from=0.25, to=0.5)
    onDates = PL.discretize(window, 0.25:0.01:0.5)
    bk = PL.Book([onDates])
    mc, se, _ = PL.priceBookStats(bk, MC.blackPathGen([S0], [0.25], 0.03, [0.01], ones(1, 1), bk.ds), 2^16)
    r = priceBackward(onDates, black, S0; nS=401).price
    @test abs(r - mc[1]) < 2.5 * se[1]
    @test r < priceBackward(window, black, S0).price
    @test_throws ErrorException PL.Book([window])
    @test_throws ErrorException priceBackward(window, black, S0; scheme=:TRBDF2)
end

@testset "Matrix scripts, early exercise, dividends, seasoned products" begin
    # a matrix script and the rules of the same Asian option
    monthly = collect(1:12) ./ 12
    script = FDM.asianScript(true, 100.0, monthly, collect(range(0.0, 300.0, length=201)))
    for model in (black, lv, heston), scheme in (model === heston ? (:RKG2,) : (:TRBDF2, :RKG2))
        @test priceBackward(script, model, S0; scheme=scheme).price ≈ priceBackward(PL.asian(obs=monthly, strike=100.0), model, S0).price atol = 1.5e-2
    end
    # Bermudan put under Heston: the values of fdm_heston_bermudan_test
    h = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
    put(n) = bermudan(exercise=exercise((st, m) -> (max(100.0 - m.S, 0.0), (1.0,)), collect(1:n) ./ n))
    @test priceBackward(put(1), h, S0; points=[100.0]).price ≈ 5.8387 atol = 0.01
    @test priceBackward(put(100), h, S0; points=[100.0]).price ≈ 6.1292 atol = 0.012
    # cash and proportional dividends, also on the date of a rule
    for prop in (false, true), date in (0.4, 1.0)
        ds = [CapitalizedDividend(Dividend(prop ? 0.05 : 5.0, date, date, prop, true), 1.0)]
        ref = FDM.priceTRBDF2(FDM.VanillaEuropean(true, 100.0, T), S0, black, ds; M=1001, N=401)(S0)
        @test priceBackward(call(100.0), black, S0; dividends=ds, points=[100.0], nS=401).price ≈ ref atol = 5e-3
    end
    cash = [CapitalizedDividend(Dividend(5.0, 0.4, 0.4, false, true), 1.0)]
    @test_throws ErrorException priceBackward(call(100.0), lv, S0; dividends=cash)
    # seasoned Asian option, against Monte Carlo
    p = seasoned(PL.asian(obs=monthly, strike=100.0), 0.3, Dict(0.0 => 100.0, 1 / 12 => 102.0, 2 / 12 => 98.0, 3 / 12 => 105.0))
    bk = PL.Book([p])
    mc, se, _ = PL.priceBookStats(bk, MC.blackPathGen([104.0], [0.25], 0.03, [0.01], ones(1, 1), bk.ds), 2^16)
    @test abs(priceBackward(p, black, 104.0).price - mc[1]) < 2.5 * se[1]
    # a rule on the variance: E[v_T] is known
    v = Product(rules=[on((st, m) -> pay(T, m.aux[1]), T)])
    expected = df * (0.04 + (0.09 - 0.04) * exp(-1.5))
    @test priceBackward(v, HestonModel(0.09, 1.5, 0.04, -0.7, 0.5, 0.03, 0.01), S0).price ≈ expected rtol = 2e-3
    # the delta is the one of a bumped spot
    r = priceBackward(call(100.0), heston, S0; points=[100.0])
    bump(x) = priceBackward(call(100.0), heston, x; points=[100.0]).price
    @test r.delta ≈ (bump(101.0) - bump(99.0)) / 2 atol = 2e-3
end

@testset "Seasoned touch rules, lags and payment dates" begin
    τ, lag = 0.4, 0.05
    fix = Dict(0.0 => 100.0, 0.1 => 104.0, 0.3 => 97.0)
    price(p, m=black, S=S0; kw...) = priceBackward(p, m, S; kw...).price
    # nothing hit yet: the touch option of the remaining life
    for m in (black, heston), atHit in (true, false)
        old = seasoned(PL.oneTouch(T=T, level=120.0, dir=:up, atHit=atHit, lag=lag), τ, fix)
        @test price(old, m, 105.0) ≈ price(PL.oneTouch(T=T - τ, level=120.0, dir=:up, atHit=atHit, lag=lag), m, 105.0) rtol = 1e-10
    end
    # hit: only the pending payment is left, or nothing when it is paid
    late, atEnd = PL.oneTouch(T=T, level=120.0, dir=:up, lag=lag), PL.oneTouch(T=T, level=120.0, dir=:up, atHit=false, lag=lag)
    @test price(seasoned(late, τ, fix; hits=[120.0 => 0.38])) ≈ exp(-0.03 * (0.38 + lag - τ)) rtol = 1e-10
    @test price(seasoned(late, τ, fix; hits=[120.0 => 0.2])) == 0
    @test price(seasoned(atEnd, τ, fix; hits=[120.0 => 0.2])) ≈ exp(-0.03 * (T + lag - τ)) rtol = 1e-10
    # the window closes before today, or opens later
    window(from, to) = PL.oneTouch(T=T, level=120.0, dir=:up, from=from, to=to)
    @test price(seasoned(window(0.0, 0.3), τ, fix)) == 0
    @test price(seasoned(window(0.6, 0.8), τ, fix)) ≈
          price(PL.oneTouch(T=T - τ, level=120.0, dir=:up, from=0.6 - τ, to=0.8 - τ)) rtol = 1e-10
    # knocked in: a knock-out option is left. In the third type the knock-out is then off, and a vanilla is left
    kiko(type) = PL.kikoTouch(T=T, K=100.0, kiLevel=85.0, koLevel=125.0, type=type, kind=:put, rebate=3.0, lag=lag)
    ko = Product(rules=[touch((st, m) -> (pay(m.payDate, 3.0), terminate(1.0)), 125.0; dir=:up, to=T - τ, lag=lag),
        on((st, m) -> pay(m.payDate, max(100.0 - m.S, 0.0)), T - τ; lag=lag)])
    vanilla = Product(rules=[on((st, m) -> pay(m.payDate, max(100.0 - m.S, 0.0)), T - τ; lag=lag)])
    for m in (black, heston)
        @test price(seasoned(kiko(2), τ, fix; hits=[85.0 => 0.2]), m) ≈ price(ko, m) rtol = 1e-6
        @test price(seasoned(kiko(3), τ, fix; hits=[85.0 => 0.2]), m; points=[100.0], nS=401) ≈ price(vanilla, m; points=[100.0], nS=401) atol = 5e-3
    end
    # the order of the hits: a knock-out before the knock-in has no effect in the second type
    @test price(seasoned(kiko(2), τ, fix; hits=[85.0 => 0.2, 125.0 => 0.1])) ≈ price(ko) rtol = 1e-6
    @test price(seasoned(kiko(2), τ, fix; hits=[85.0 => 0.2, 125.0 => 0.3])) == 0          # the rebate was paid at 0.35
    # a hit is missing when a fixing is beyond a level, also between the dates of the rules
    @test_throws ErrorException seasoned(late, τ, Dict(0.0 => 100.0, 0.2 => 121.0))
    @test price(seasoned(late, τ, Dict(0.0 => 100.0, 0.2 => 121.0); hits=[120.0 => 0.19])) == 0
    seasoned(kiko(2), τ, Dict(0.0 => 100.0, 0.2 => 126.0))                                 # not knocked in: no effect
    @test_throws ErrorException seasoned(late, τ, fix; hits=[110.0 => 0.2])                # not a level
    @test_throws ErrorException seasoned(late, τ, fix; hits=[120.0 => 0.5])                # in the future
    @test_throws ErrorException seasoned(PL.asian(obs=[0.5, 1.0], strike=100.0), τ, fix; hits=[120.0 => 0.2])
    # monitored on dates, in both engines
    onDates = PL.discretize(seasoned(kiko(1), τ, fix; hits=[85.0 => 0.2]), collect(1:30) ./ 50)
    bk = PL.Book([onDates])
    mc, se, _ = PL.priceBookStats(bk, MC.blackPathGen([S0], [0.25], 0.03, [0.01], ones(1, 1), bk.ds), 2^16)
    @test abs(price(onDates; nS=401) - mc[1]) < 2.5 * se[1]
    # payments before their event
    @test_throws ErrorException price(Product(rules=[on((st, m) -> pay(0.5, m.S), [0.25, 1.0])]))
    @test_throws ErrorException PL.validate(Product(rules=[on((st, m) -> pay(0.5, m.S), [0.25, 1.0])]), S0)
    @test_throws ErrorException price(Product(rules=[touch((st, m) -> (pay(0.5, 1.0), terminate(1.0)), 120.0; dir=:up, to=T), on((st, m) -> pay(T, 0.0), T)]))
end

@testset "ADI steps for Heston, with touch rules" begin
    monthly = collect(1:12) ./ 12
    kiko(type) = PL.kikoTouch(T=T, K=100.0, kiLevel=85.0, koLevel=125.0, type=type, rebate=2.0)
    average = on((st, m) -> set(A = st.A + (m.S - st.A) / m.k), monthly)
    # 41 states, marched by groups. With the knock-in, the states need those of the other half first
    asianKO = Product(state=(A=0.0,), rules=[touch((st, m) -> (pay(m.t, 2.0), terminate(1.0)), 130.0; dir=:up, to=T), average,
        on((st, m) -> pay(T, max(st.A - 100, 0.0)), T)])
    asianKI = Product(state=(A=0.0, ki=0.0), rules=[touch((st, m) -> set(ki = 1.0), 88.0; dir=:down, to=T), average,
        on((st, m) -> pay(T, st.ki * max(100 - st.A, 0.0)), T)])
    # each state gives values to the other one: solved by the explicit scheme
    flip = Product(state=(a=0.0,), rules=[touch((st, m) -> set(a = 1.0), 110.0; dir=:up, to=T),
        touch((st, m) -> set(a = 0.0), 92.0; dir=:down, to=T), on((st, m) -> pay(T, st.a), T)])
    for (p, nState) in ((kiko(1), 41), (kiko(2), 41), (kiko(3), 41), (asianKO, 41), (asianKI, 11), (flip, 2))
        a, b = (priceBackward(p, heston, S0; scheme=s, nS=101, nV=31, nState=nState) for s in (:RKG2, :HV))
        @test a.price ≈ b.price atol = 5e-4
        @test a.gamma ≈ b.gamma atol = 5e-5
    end
    # no oscillation of the gamma after a discontinuity
    d = Product(rules=[on((st, m) -> pay(T, above(m, m.S, 100.0)), T)])
    gamma(r) = [2 * ((r.values[k+1] - r.values[k]) / (r.S[k+1] - r.S[k]) - (r.values[k] - r.values[k-1]) / (r.S[k] - r.S[k-1])) / (r.S[k+1] - r.S[k-1])
                for k in 2:length(r.S)-1 if 60 < r.S[k] < 150]
    a, b = priceBackward(d, heston, S0; scheme=:RKG2), priceBackward(d, heston, S0; nT=50)
    @test maximum(abs, gamma(a) .- gamma(b)) < 0.01 * maximum(abs, gamma(a))
    @test_throws ErrorException priceBackward(d, black, S0; scheme=:HV)
    @test_throws ErrorException priceBackward(d, heston, S0; scheme=:TRBDF2)
end

@testset "Step barriers" begin
    ends(k) = collect(1:k) ./ k
    # 115 then 130, zero rates: the reference integrates the absorbed density and the closed form of the second half
    p = Product(rules=[touch((st, m) -> terminate(1.0), [115.0, 130.0]; dir=:up, to=[0.5, 1.0]), on((st, m) -> pay(T, max(m.S - 100, 0.0)), T)])
    flat = ConstantBlackModel(0.2, 0.0, 0.0)
    @test priceBackward(p, flat, S0; points=[100.0]).price ≈ 1.8318128660 atol = 1e-3
    @test priceBackward(p, flat, S0; points=[100.0], nS=401, nT=400).price ≈ 1.8318128660 atol = 2.5e-4
    # the same with one rule by period
    q = Product(rules=[touch((st, m) -> terminate(1.0), 115.0; dir=:up, to=0.5), touch((st, m) -> terminate(1.0), 130.0; dir=:up, from=0.5, to=1.0), p.rules[2]])
    @test priceBackward(q, flat, S0; points=[100.0]).price ≈ priceBackward(p, flat, S0; points=[100.0]).price rtol = 1e-3
    # many levels, most of them between the nodes: a corridor that widens every week
    corridor(k) = Product(rules=[touch((st, m) -> terminate(1.0), [110 + 20 * (i - 1) / k for i in 1:k]; dir=:up, to=ends(k)),
        touch((st, m) -> terminate(1.0), [90 - 20 * (i - 1) / k for i in 1:k]; dir=:down, to=ends(k)), on((st, m) -> pay(T, 1.0), T)])
    @test priceBackward(corridor(52), black, S0).price ≈ 0.14811 atol = 3e-4
    @test priceBackward(corridor(12), heston, S0).price ≈ priceBackward(corridor(12), heston, S0; scheme=:RKG2, nT=200).price atol = 2e-4
    # an exponential barrier is a constant one with another dividend yield
    exact = priceBackward(PL.noTouch(T=T, upper=110.0), ConstantBlackModel(0.25, 0.03, 0.21), S0; nS=801, nT=400).price
    stairs = Product(rules=[touch((st, m) -> terminate(1.0), [110 * exp(0.2 * (i - 0.5) / 100) for i in 1:100]; dir=:up, to=ends(100)), on((st, m) -> pay(T, 1.0), T)])
    @test priceBackward(stairs, black, S0).price ≈ exact atol = 1e-3
    # a level between the nodes, with a change of state: the knock-in put
    ki(points) = priceBackward(PL.kikoTouch(T=T, K=100.0, kiLevel=99.0, koLevel=1e4, kind=:put), black, S0; points=points, nS=401).price
    @test ki(Float64[]) ≈ ki([99.0]) atol = 2e-3
    # seasoned, and on dates
    x = seasoned(p, 0.25, Dict(0.0 => 100.0))
    @test x.rules[1].level == [115.0, 130.0] && x.rules[1].to ≈ [0.25, 0.75]
    x = seasoned(p, 0.6, Dict(0.0 => 100.0))
    @test x.rules[1].level == [130.0] && x.rules[1].from == 0
    @test priceBackward(seasoned(p, 0.6, Dict(0.0 => 100.0); hits=[115.0 => 0.3]), flat, S0).price == 0
    @test_throws ErrorException seasoned(p, 0.6, Dict(0.0 => 100.0); hits=[115.0 => 0.55])
    d = PL.discretize(corridor(12), collect(1:252) ./ 252)
    bk = PL.Book([d])
    mc, se, _ = PL.priceBookStats(bk, MC.blackPathGen([S0], [0.25], 0.03, [0.01], ones(1, 1), bk.ds), 2^16)
    @test abs(priceBackward(d, black, S0; nS=401).price - mc[1]) < 3 * se[1]
    @test_throws ErrorException touch((st, m) -> terminate(1.0), [115.0, 130.0]; dir=:up, to=[0.5])
    @test_throws ErrorException touch((st, m) -> terminate(1.0), [115.0, 130.0]; dir=:up, to=[0.5, 0.5])
end

@testset "Choices" begin
    t1 = 0.5
    call_(S, K=100.0) = max(S - K, 0.0)
    put_(S, K=100.0) = max(K - S, 0.0)
    # chooser with two strikes and maturities. The references of this testset are quadratures of Black-Scholes prices.
    chooser = Product(state=(c=0.0,), rules=[choice((st, m) -> (set(c = 1.0), set(c = 0.0)), t1),
        on((st, m) -> pay(0.8, (1 - st.c) * put_(m.S, 95.0)), 0.8), on((st, m) -> pay(T, st.c * call_(m.S, 105.0)), T)])
    @test priceBackward(chooser, black, S0; points=[95.0, 105.0], nS=401).price ≈ 12.9343621 atol = 1e-3
    # options on options: pay 6 and go on, or stop
    callOn(payoff) = Product(rules=[choice((st, m) -> (pay(m.t, -6.0), terminate(1.0)), t1), on((st, m) -> pay(T, payoff(m.S)), T)])
    @test priceBackward(callOn(call_), black, S0; points=[100.0], nS=401).price ≈ 6.4170244 atol = 1e-3
    @test priceBackward(callOn(put_), black, S0; points=[100.0], nS=401).price ≈ 4.4436845 atol = 1e-3
    # exercise is a choice, and an issuer who can stop a bond worth more than 1
    dates = collect(1:4) ./ 4
    b = bermudan(exercise=exercise((st, m) -> (put_(m.S), (1.0,)), dates))
    c = Product(rules=[choice((st, m) -> ((), (pay(m.t, put_(m.S)), terminate(1.0))), dates)])
    for m in (black, lv, heston)
        @test priceBackward(b, m, S0).price == priceBackward(c, m, S0).price
    end
    note(by) = Product(rules=[choice((st, m) -> ((), (pay(m.t, 100.0), terminate(1.0))), dates[1:3]; by=by), on((st, m) -> pay(T, m.S), T)])
    lo, hi = priceBackward(note(:issuer), black, S0).price, priceBackward(note(:holder), black, S0).price
    @test lo < min(100 * exp(-0.01), 100 * exp(-0.03 * 0.25)) && hi > 100 * exp(-0.01)
    # swing put: n rights on 12 dates. References by a binomial tree
    monthly = collect(1:12) ./ 12
    swing(n) = Product(state=(n=0.0,), rules=[choice((st, m) -> ((), (pay(m.t, (st.n < n) * put_(m.S)), set(n = min(st.n + 1, n)))), monthly)])
    function tree(n; N=2400, σ=0.25, r=0.03, q=0.01)
        h = 1 / N; u = exp(σ * sqrt(h)); pr = (exp((r - q) * h) - 1 / u) / (u - 1 / u); D = exp(-r * h)
        V = zeros(N + 1, n + 1)             # rights left - 1
        for k in N:-1:1
            if k % (N ÷ 12) == 0
                for i in 0:k, l in n+1:-1:2
                    V[i+1, l] = max(V[i+1, l], put_(S0 * u^(2i - k)) + V[i+1, l-1])
                end
            end
            for l in 1:n+1, i in 0:k-1
                V[i+1, l] = D * (pr * V[i+2, l] + (1 - pr) * V[i+1, l])
            end
        end
        return V[1, n+1]
    end
    for n in (1, 4)
        @test priceBackward(swing(n), black, S0; nS=401).price ≈ tree(n) rtol = 1e-3
    end
    strip = Product(rules=[on((st, m) -> pay(m.t, put_(m.S)), monthly)])
    @test priceBackward(swing(12), black, S0).price ≈ priceBackward(strip, black, S0).price rtol = 1e-8
    @test priceBackward(swing(4), heston, S0).price ≈ priceBackward(swing(4), heston, S0; scheme=:RKG2).price rtol = 2e-3
    # the count takes all its values, also the unlikely ones
    r = priceBackward(swing(12), black, S0)
    @test r.nStates == 12         # 0 to 11 before the last date
    # after some choices
    fix = Dict(0.0 => 100.0, 1 / 12 => 90.0, 2 / 12 => 95.0)
    left = seasoned(swing(4), 0.2, fix; choices=[1 / 12 => 2, 2 / 12 => 1])
    @test left.state.n == 1
    hand = Product(state=(n=1.0,), rules=[choice((st, m) -> ((), (pay(m.t, (st.n < 4) * put_(m.S)), set(n = min(st.n + 1, 4)))), monthly[3:end] .- 0.2)])
    @test priceBackward(left, black, 95.0).price ≈ priceBackward(hand, black, 95.0).price rtol = 1e-6
    @test_throws ErrorException seasoned(swing(4), 0.2, fix)
    @test_throws ErrorException PL.Book([swing(4)])
    @test_throws ErrorException PL.validate(Product(rules=[choice((st, m) -> pay(m.t, 1.0), T)]), S0)
    @test_throws ErrorException choice((st, m) -> ((), ()), T; by=:nobody)
end

@testset "Prices on given grids" begin
    monthly = collect(1:12) ./ 12
    cliquet = PL.cliquet(obs=monthly, localCap=0.05, localFloor=-0.05, cap=0.4, floor=0.0, strike=0.0, notional=100.0)
    kiko = PL.kikoTouch(T=T, K=100.0, kiLevel=85.0, koLevel=125.0)
    bs(v) = ConstantBlackModel(v, 0.03, 0.01)
    hv(v0, σ=0.5) = HestonModel(CF.HestonParams(v0, 1.5, 0.04, -0.7, σ), 0.03, 0.01)
    for p in (cliquet, kiko), (m, mk, x) in ((black, bs, 0.25), (heston, hv, 0.04))
        r = priceBackward(p, m, S0)
        on_(v) = priceBackward(p, mk(v), S0; grids=r.grids).price
        @test on_(x) == r.price
        d(h) = (on_(x * (1 + h)) - on_(x * (1 - h))) / (2 * x * h)
        @test d(1e-2) ≈ d(1e-3) rtol = 2e-2 atol = 2e-3
    end
    # the vega of a vanilla option
    r = priceBackward(call(100.0), black, S0; points=[100.0], nS=401)
    vega = (priceBackward(call(100.0), bs(0.251), S0; grids=r.grids).price - priceBackward(call(100.0), bs(0.249), S0; grids=r.grids).price) / 2e-3
    v(σ) = blackScholesFormula(true, 100.0, S0, σ^2, exp(-0.02), df)
    @test vega ≈ (v(0.251) - v(0.249)) / 2e-3 rtol = 1e-3
    # grids of something else
    @test_throws ErrorException priceBackward(kiko, black, S0; grids=r.grids)
    @test_throws ErrorException priceBackward(call(100.0), black, 101.0; grids=r.grids)
    @test_throws ErrorException priceBackward(call(100.0), heston, S0; grids=r.grids)
    @test_throws ErrorException priceBackward(cliquet, lv, S0; grids=priceBackward(cliquet, black, S0).grids)
end
end
end # module
