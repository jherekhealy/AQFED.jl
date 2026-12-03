# Bermudan in the per-path grammar (PathLib.priceBermudan) against the payoff_lib pricer on the same paths, and
# checks of early exercise combined with path-dependent rules.
module PayoffBermudanTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
import AQFED.PathLib: bermudan, exercise, on, set, pay, above
import AQFED.TermStructure: HestonModel, ConstantRateCurve

n = 40_000
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
exD = [0.25, 0.5, 0.75, 1.0]
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))

@testset "Bermudan: PathLib against payoff_lib on the same paths" begin
    old = PL.bermudanBasket(exDates=exD, weights=[0.5, 0.5], strike=95.0, isCall=false)
    new = NL.bermudanBasket(exDates=exD, weights=[0.5, 0.5], strike=95.0, isCall=false)
    for qmc in (false, true)
        a = PL.priceBermudanParallel(old, gm, n; qmc=qmc)
        b = NL.priceBermudan(PL.Digital(), new, gm, n; qmc=qmc, regMethod=MC.QRRegression())
        c = NL.priceBermudan(PL.Digital(), new, gm, n; qmc=qmc)
        println("Gaussian basket put qmc=$qmc: payoff_lib ", a[1], "  PathLib qr ", b[1], "  diff ", abs(a[1] - b[1]),
            "   PathLib normal equations ", c[1], " (se ", c[2], ")")
        @test abs(a[1] - b[1]) < 1e-10
        @test abs(a[1] - c[1]) < c[2] / 10
    end
    # Heston put with the variance in the basis (m.aux)
    oldH = PL.bermudan(exDates=exD, intrinsic=(S, t) -> max(100.0 - S[1], 0.0),
        basis=(S, t, X) -> (x = S[1] / 100; v = X[1] / 0.04; [1.0, x, x^2, x^3, v, v * x, v^2]))
    newH = bermudan(exercise=exercise(exD) do st, m
        x, v = m.S / 100, m.aux[1] / 0.04
        max(100.0 - m.S, 0.0), (1.0, x, x^2, x^3, v, v * x, v^2)
    end)
    hg = hestonGen(hm, 100.0, exD)
    for qmc in (false, true)
        a = PL.priceBermudanParallel(oldH, hg, n; qmc=qmc)
        b = NL.priceBermudan(PL.Digital(), newH, hg, n; qmc=qmc, regMethod=MC.QRRegression())
        c = NL.priceBermudan(PL.Digital(), newH, hg, n; qmc=qmc)
        println("Heston put, variance basis, qmc=$qmc: payoff_lib ", a[1], "  PathLib qr ", b[1], "  diff ", abs(a[1] - b[1]),
            "   normal equations ", c[1], " (se ", c[2], ")")
        @test abs(a[1] - b[1]) < 1e-10
        @test abs(a[1] - c[1]) < c[2] / 10
    end
end

@testset "Bermudan: PathLib against the library Longstaff-Schwartz on the same generator" begin
    # the library BermudanOption (basis 1, x, x^2, x^3 in x = S / fixing) and the same product in the grammar
    exT = collect(1:12) ./ 12
    for (name, g) in (("Black", MC.blackPathGen([100.0], [0.3], 0.05, [0.0], ones(1, 1), exT)),
        ("Heston", MC.schemePathGen(hm, 100.0, exT; dt=1 / 100, method=MC.QE())))
        lib = MC.BermudanOption(false, 100.0, exT; fixing=100.0, degree=3)
        dsl = bermudan(exercise=exercise(exT) do st, m
            x = m.S / 100
            max(100.0 - m.S, 0.0), (1.0, x, x^2, x^3)
        end)
        # the Sobol points of the grammar's sources (seed 1234), read by the library through the same skipTo! layout
        a = MC.simulateLongstaffSchwartz(PL.sobolSeq(MC.pathDims(g), n, 1234), g, lib, n ÷ 2, n ÷ 2; nT=4,
            regMethod=MC.QRRegression())
        b = NL.priceBermudan(PL.Digital(), dsl, g, n; qmc=true, regMethod=MC.QRRegression())
        c = NL.priceBermudan(PL.Digital(), dsl, g, n; qmc=true)
        println("$name put: library ", a[1], "  PathLib ", b[1], "  diff ", abs(a[1] - b[1]), "   normal equations ", c[1],
            " (se ", c[2], ")")
        @test abs(a[1] - b[1]) < 1e-12
        @test abs(a[2] - b[2]) < 1e-12
        @test abs(b[1] - c[1]) < c[2] / 10
        # the Tsitsiklis-Van Roy estimator (regressed continuation values in training and pricing)
        at = MC.simulateLongstaffSchwartz(PL.sobolSeq(MC.pathDims(g), n, 1234), g, lib, n ÷ 2, n ÷ 2; nT=4,
            regMethod=MC.QRRegression(), isTsitsiklisVanRoy=true)
        bt = NL.priceBermudan(PL.Digital(), dsl, g, n; qmc=true, regMethod=MC.QRRegression(), isTsitsiklisVanRoy=true)
        println("   Tsitsiklis-Van Roy: library ", at[1], "  PathLib ", bt[1], "  diff ", abs(at[1] - bt[1]))
        @test abs(at[1] - bt[1]) < 1e-12
    end
end

@testset "Bermudan with path-dependent rules" begin
    # one exercise date: no choice, so the Bermudan equals the European product path by path
    T = 1.0
    mo = collect(1:12) ./ 12
    koPut = (exDates, level=120.0) -> bermudan(state=(ko=0.0,), rules=[
            on(mo) do st, m
                set(ko = st.ko + (1 - st.ko) * above(m, m.S, level))
            end],
        exercise=exercise(exDates) do st, m
            x = m.S / 100
            (1 - st.ko) * max(100.0 - m.S, 0.0), (1.0, x, x^2, x^3)
        end)
    european = NL.Product(state=(ko=0.0,), rules=[
        on(mo) do st, m
            set(ko = st.ko + (1 - st.ko) * above(m, m.S, 120.0))
        end,
        on(T) do st, m
            pay(m.payDate, (1 - st.ko) * max(100.0 - m.S, 0.0))
        end])
    hg = hestonGen(hm, 100.0, mo)
    b1 = NL.priceBermudan(PL.Digital(), koPut([T]), hg, n; qmc=true)
    bookE = Book([european])
    v = priceBook(bookE, hg, n; qmc=true)[1][1]
    # the Bermudan prices on the second half of the paths: compare on the same half
    pv = zeros(n)
    buf = newBlock(hg, length(bookE.ds), n)
    fillBook!(buf, hg, bookE.ds, 0, n, n; seed=1234, qmc=true)
    pvE = NL.evalBlock(PL.Digital(), european, bookE.entries[1], hg, buf, n)
    eHalf = sum(pvE[n÷2+1:end]) / (n - n ÷ 2)
    println("knock-out put, one exercise date: Bermudan ", b1[1], "  European on the same half ", eHalf)
    @test abs(b1[1] - eHalf) < 1e-12
    # quarterly exercise is worth at least the European, and the knock-out makes it worth less than without it
    b4 = NL.priceBermudan(PL.Digital(), koPut(exD), hg, n; qmc=true)
    noKo = NL.priceBermudan(PL.Digital(), koPut(exD, Inf), hg, n; qmc=true)      # same grid, barrier never hit
    println("knock-out put, quarterly exercise: ", b4[1], " +- ", b4[2], "   without knock-out ", noKo[1])
    @test b4[1] >= b1[1] - 3 * b4[2]
    @test b4[1] <= noKo[1] + 3 * b4[2]
    # coupons before exercise: a callable-by-holder note paying 1% a quarter, puttable at par each quarter.
    # The rules pay the coupons; exercising returns the notional. Worth at least the note held to maturity.
    note = bermudan(rules=[
            on(exD) do st, m
                pay(m.payDate, 0.01)
            end,
            on(exD[end]) do st, m
                pay(m.payDate, min(m.perf, 1.0))          # capital at risk at maturity
            end],
        exercise=exercise(exD[1:end-1]) do st, m
            x = m.perf
            1.0, (1.0, x, x^2, x^3)
        end)
    held = NL.Product(state=(;), rules=[note.prod.rules...])
    bookH = Book([held])
    hq = hestonGen(hm, 100.0, exD)
    bufH = newBlock(hq, length(bookH.ds), n)
    fillBook!(bufH, hq, bookH.ds, 0, n, n; seed=1234, qmc=true)
    pvH = NL.evalBlock(PL.Digital(), held, bookH.entries[1], hq, bufH, n)
    heldHalf = sum(pvH[n÷2+1:end]) / (n - n ÷ 2)
    bn = NL.priceBermudan(PL.Digital(), note, hestonGen(hm, 100.0, exD), n; qmc=true)
    println("puttable note with coupons: ", bn[1], " +- ", bn[2], "   held to maturity ", heldHalf)
    @test bn[1] >= heldHalf
end

@testset "Bermudan: training cap and checks" begin
    new = NL.bermudanBasket(exDates=exD, weights=[0.5, 0.5], strike=95.0, isCall=false)
    full = NL.priceBermudan(PL.Digital(), new, gm, 200_000; qmc=true, maxTrain=100_000)
    capped = NL.priceBermudan(PL.Digital(), new, gm, 200_000; qmc=true, maxTrain=2^14)
    println("training on 100000 paths ", full[1], " +- ", full[2], "   on 16384 paths ", capped[1], " +- ", capped[2])
    @test abs(full[1] - capped[1]) < 3 * sqrt(full[2]^2 + capped[2]^2)
    # mistakes are reported with the rule named
    bad1 = NL.Product(state=(ko=0.0,), rules=[on(1.0) do st, m
        set(k0 = 1.0)
    end])
    bad2 = NL.Product(state=(S0=(0.0, 0.0),), rules=[on(1.0) do st, m
        set(S0 = m.S)
    end])
    bad3 = NL.Product(rules=[on(1.0) do st, m
        max(m.S - 100, 0)
    end])
    msg(p) = try
        NL.validate(p, [100.0, 90.0]); ""
    catch err
        sprint(showerror, err)
    end
    for p in (bad1, bad2, bad3)
        println("  ", msg(p))
    end
    @test occursin("sets k0, which is not a state field", msg(bad1))
    @test occursin("sets S0 to a Float64, but the field is a Tuple", msg(bad2))
    @test occursin("a rule ends with set(...), pay(...), terminate(...)", msg(bad3))
end
end # module
