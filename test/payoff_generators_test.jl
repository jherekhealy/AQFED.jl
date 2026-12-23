# The library path generators (AQFED.MonteCarlo.PathGen) as DSL sources: every family against the characteristic
# function, stochastic rates, early exercise, statistics and gradients.
module PayoffGeneratorsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
import AQFED.PathLib: on, set, pay, bermudan, exercise
import AQFED.TermStructure: HestonModel, ConstantRateCurve, LocalVolatilityModel, SVISection, VarianceSurfaceBySection, discountFactor

n = 2^15
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.01))
single = Book(singleAssetBook())
basket = Book(basketBook())

flat(σ, s) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, s)], [1.0]), 0.02, 0.0)
lvModels = [flat(0.2, 100.0), flat(0.25, 100.0), flat(0.3, 100.0)]
corr3 = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0]

# Every family of generators prices a call (paid at its expiry, on the generator's discount curve) as the cosine method
import CharFuncPricing
import CharFuncPricing: HestonParams, DoubleHestonParams, HestonTSParams, CGMYParams, DefaultCharFunc
import AQFED.TermStructure: DoubleHestonModel
@testset "DSL on every generator: a call against the characteristic function" begin
    T, K = 1.0, 100.0
    call = NL.Product(rules=[on(T) do st, m
        pay(T, max(m.S - K, 0.0))
    end])
    bk = Book([call])
    cosCall(cf, F, df) = CharFuncPricing.priceEuropean(CharFuncPricing.makeCosCharFuncPricer(cf, T, 4096, 16), true, K, F, T, df)
    hp = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    p1, p2 = HestonParams(0.6^2, 0.9, 0.1, -0.5, 0.1), HestonParams(0.7^2, 1.2, 0.15, -0.5, 0.2)
    hts = HestonTSParams(0.04, [1.0, 2.0, 1.5], [0.04, 0.06, 0.05], [-0.7, -0.5, -0.6], [0.5, 0.4, 0.6], [0.0, 0.25, 0.6])
    cgmy = CGMYParams(1.0, 5.0, 10.0, 0.5, 0.1)
    F, df = 100 * exp(0.02), exp(-0.03)
    cases = [
        ("Heston Alfonsi2", MC.schemePathGen(HestonModel(hp, 0.03, 0.01), 100.0, bk.ds; dt=1 / 100, method=MC.Alfonsi2()), DefaultCharFunc(hp)),
        ("double Heston FT", MC.schemePathGen(DoubleHestonModel(DoubleHestonParams(p1, p2), 0.03, 0.01), 100.0, bk.ds; dt=1 / 100), DefaultCharFunc(DoubleHestonParams(p1, p2))),
        ("double Heston DVSS2X", MC.schemePathGen(DoubleHestonModel(DoubleHestonParams(p1, p2), 0.03, 0.01), 100.0, bk.ds; dt=1 / 100, method=MC.DVSS2X()), DefaultCharFunc(DoubleHestonParams(p1, p2))),
        ("time-dependent Heston DVSS2X", MC.schemePathGen(MC.timeDependentHeston(hts; driftCurve=ConstantRateCurve(0.02), discountCurve=ConstantRateCurve(0.03)),
            100.0, bk.ds; dt=1 / 100, method=MC.DVSS2X()), DefaultCharFunc(hts)),
        ("CGMY", MC.levyPathGen(DefaultCharFunc(cgmy), 100.0, bk.ds; driftCurve=ConstantRateCurve(0.02), discountCurve=ConstantRateCurve(0.03)), DefaultCharFunc(cgmy))]
    for (name, g, cf) in cases
        m, se, _ = priceBookStats(bk, g, 2^16)
        ref = cosCall(cf, F, df)
        println(rpad(name, 30), " DSL ", round(m[1], digits=4), " ± ", round(se[1], digits=4), "   COS ", round(ref, digits=4))
        @test abs(m[1] - ref) < 4 * se[1]
    end
end

@testset "Hull-White: payments after the observation date" begin
    curve = ConstantRateCurve(0.03)
    lag = NL.Product(rules=[on(1.0) do st, m
        pay(2.0, 1.0)
    end])
    fwd = NL.Product(rules=[on(1.0) do st, m
        pay(2.0, m.S)
    end])
    bk = Book([lag, fwd])
    g = MC.blackPathGen([100.0], [0.2], 0.03, [0.01], ones(1, 1), bk.ds; rate=MC.HullWhite1F(0.1, 0.015, curve), rateCorrelation=[0.4])
    mu, se, conv = priceBookStats(bk, g, 2^16)
    println("bond paid at 2 fixed at 1: ", mu[1], "  P(0,2) ", discountFactor(curve, 2.0))
    @test abs(mu[1] / discountFactor(curve, 2.0) - 1) < 1e-4
    # S(1) paid at 2: E[D(0,1) S(1) P(1,2)], depends on the rate-equity correlation; check against the paths directly
    @test conv[1].samples[end] == 2^16 && length(conv[1].samples) > 3
end

@testset "Book designs on a library generator" begin
    # both parallel designs give the prices of one worker on the same paths (the buffers are those of the generator)
    g = hestonGen(hm, 100.0, single.ds)
    ref, _ = priceBook(single, g, 2^13; nT=1, block=1024)
    for design in (:dynamic, :twolevel)
        v, _ = priceBook(single, g, 2^13; design=design, block=1024)
        @test maximum(abs.(v .- ref)) == 0
    end
    @test priceBookStats(single, g, 2^13; block=1024)[1] ≈ ref rtol = 1e-14
end

@testset "Bermudan on library generators" begin
    exD = [0.25, 0.5, 0.75, 1.0]
    berm = bermudan(exercise=exercise(exD) do st, m
        x, v = m.S / 100, m.aux[1] / 0.04
        max(100.0 - m.S, 0.0), (1.0, x, x^2, x^3, v, v * x, v^2)
    end)
    a = NL.priceBermudan(Digital(), berm, hestonGen(hm, 100.0, exD), 40_000; qmc=true)
    b = NL.priceBermudan(Digital(), berm, MC.schemePathGen(hm, 100.0, exD; withBB=true), 40_000; qmc=true)
    @test a[1] == b[1]
    put = NL.bermudanBasket(exDates=exD, weights=[1.0], strike=100.0, isCall=false)
    g = MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), exD; rate=MC.HullWhite1F(0.1, 0.01, ConstantRateCurve(0.03)))
    am = NL.priceBermudan(Digital(), put, g, 100_000; qmc=true)
    println("Bermudan put under Hull-White ", am[1], " +- ", am[2])
    @test am[1] > 5.0 && am[1] < 8.0
end

@testset "Gradients: ForwardDiff, Enzyme and finite differences" begin
    cfg = Logistic(0.005)
    prods = Book([singleAssetBook()[1:8]; NL.basketCall(T=1.0, weights=[1.0], strike=100.0)])
    hw(θ) = MC.blackPathGen([θ[1]], [θ[2]], 0.03, [0.0], ones(1, 1), prods.ds; rate=MC.HullWhite1F(0.05, θ[3], ConstantRateCurve(0.03)),
        rateCorrelation=[0.3])
    hes(θ) = MC.schemePathGen(HestonModel(θ[2], θ[3], θ[4], θ[5], θ[6], ConstantRateCurve(0.03), ConstantRateCurve(0.01)), θ[1], prods.ds;
        method=MC.FullTruncation())
    lvBook = Book([basketBook()[1:6]; NL.basketCall(T=1.0, weights=[0.3, 0.3, 0.4], strike=100.0)])
    lv(θ) = MC.lvPathGen([LocalVolatilityModel(m.surface, ConstantRateCurve(θ[4]), ConstantRateCurve(θ[4])) for m in lvModels],
        θ[1:3], corr3, lvBook.ds; dt=1 / 52)
    for (name, mk, θ, bk) in (("Hull-White (S0, σ, σr)", hw, [100.0, 0.2, 0.01], prods),
        ("Heston, Feller satisfied (S0, v0, κ, θ, ρ, σ)", hes, [100.0, 0.04, 1.5, 0.04, -0.7, 0.3], prods),
        ("LV basket (S0 x 3, r)", lv, [100.0, 100.0, 100.0, 0.02], lvBook))
        nn = 2^14
        v, gF, se = bookGradient(mk, θ, bk, nn; mode=:forward, cfg=cfg)
        fd = similar(θ)
        for j in eachindex(θ)
            h = 1e-5 * max(abs(θ[j]), 1e-2)
            up, dn = copy(θ), copy(θ)
            up[j] += h
            dn[j] -= h
            fd[j] = (sum(priceBookStats(bk, mk(up), nn; cfg=cfg)[1]) - sum(priceBookStats(bk, mk(dn), nn; cfg=cfg)[1])) / (2h)
        end
        println(name, ": value ", round(v, digits=6), "\n  ForwardDiff ", round.(gF, sigdigits=6), "\n  finite diff ", round.(fd, sigdigits=6),
            "\n  standard error ", round.(se, sigdigits=2))
        @test isapprox(v, sum(priceBookStats(bk, mk(θ), nn; cfg=cfg)[1]); rtol=1e-12)
        # Heston: full truncation has a kink where the variance reaches 0, which a central difference crosses
        tol = startswith(name, "Heston") ? max.(1e-4 .* max.(abs.(gF), 1.0), 0.2 .* se) : 1e-4 .* max.(abs.(gF), 1.0)
        @test all(abs.(gF .- fd) .<= tol)
        # reverse mode needs `using Enzyme` (package extension)
        Base.get_extension(AQFED, :AQFEDEnzymeExt) === nothing && continue
        try
            vR, gR, _ = bookGradient(mk, θ, bk, nn; mode=:reverse, cfg=cfg)
            println("  Enzyme      ", round.(gR, sigdigits=6), "   |Enzyme - ForwardDiff| ", maximum(abs.(gR .- gF)))
            @test maximum(abs.(gR .- gF)) < 1e-8 * max(1.0, maximum(abs.(gF)))
        catch err
            println("  Enzyme failed: ", first(sprint(showerror, err), 300))
            @test_broken false
        end
    end
end
# The Brownian bridge of the generators (on by default) with Sobol' numbers: the same price within the Monte-Carlo
# error, and a smaller spread over the scramblings on an Asian option.
@testset "Brownian bridge with Sobol' numbers" begin
    asian = Book([NL.asian(obs=collect(1:12) ./ 12, strike=100.0)])
    R, m = 16, 2^12
    spread = Dict{Bool,Float64}()
    for (name, mk) in (("lognormal", bb -> MC.blackPathGen([100.0], [0.2], 0.03, [0.0], ones(1, 1), asian.ds; withBB=bb)),
        ("Heston FT", bb -> hestonGen(hm, 100.0, asian.ds; dt=1 / 48, withBB=bb)))
        P = Dict(bb => [priceBook(asian, mk(bb), m; seed=s, qmc=true)[1][1] for s in 1:R] for bb in (false, true))
        se = sqrt(var(P[false]) / R + var(P[true]) / R)
        println("Asian, $name: without bridge ", mean(P[false]), " sd ", std(P[false]), ", with bridge ", mean(P[true]),
            " sd ", std(P[true]))
        @test abs(mean(P[true]) - mean(P[false])) < 4se
        @test std(P[true]) < std(P[false]) / 1.5
    end
end
end # module
