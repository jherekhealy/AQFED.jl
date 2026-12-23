# The backward pricer PathPDE.priceBackward: closed forms, Monte Carlo on the same products, touch rules, matrix scripts.
module PathPDETest
using AQFED, Test, AQFED.PathPDE, AQFED.TermStructure
import AQFED.PathLib as PL
import AQFED.MonteCarlo as MC
import AQFED.FDM
import AQFED.Black: blackScholesFormula, AnalyticBarrierEngine, calculateOneTouch, calculateUpInDownOutEnd
import CharFuncPricing as CF
using AQFED.PathLib: Product, on, touch, set, pay, terminate, above, bermudan, exercise, seasoned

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
end
end # module
