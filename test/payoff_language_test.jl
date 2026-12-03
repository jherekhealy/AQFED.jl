# The payoff language (AQFED.PayoffLib, AQFED.PathLib) on the library generators.
using AQFED, Test
import AQFED.MonteCarlo as MC
import AQFED.PayoffLib as PL
import AQFED.PathLib as NL
import AQFED.PathLib: on, set, pay, bermudan, exercise, Book, priceBookStats, bookGradient
import AQFED.Black: blackScholesFormula

@testset "Payoff language: European call, Bermudan and gradient under Black" begin
    S0, σ, r, T, K = 100.0, 0.2, 0.03, 1.0, 100.0
    call = NL.Product(rules=[on(T) do st, m
        pay(T, max(m.S - K, 0.0))
    end])
    bk = Book([call])
    mk(θ) = MC.blackPathGen([θ[1]], [θ[2]], r, [0.0], ones(1, 1), bk.ds)
    m, se, _ = priceBookStats(bk, mk([S0, σ]), 2^16; qmc=true)
    ref = blackScholesFormula(true, K, S0, σ^2 * T, exp(-r * T), exp(-r * T))
    println("DSL call ", m[1], " +- ", se[1], "  Black ", ref)
    @test abs(m[1] - ref) < 4 * se[1]
    # pathwise gradient (delta, vega) against the formula
    v, g, gse = bookGradient(mk, [S0, σ], bk, 2^16; mode=:forward, qmc=true)
    h = 1e-5
    delta = (blackScholesFormula(true, K, S0 + h, σ^2 * T, exp(-r * T), exp(-r * T)) - blackScholesFormula(true, K, S0 - h, σ^2 * T, exp(-r * T), exp(-r * T))) / 2h
    vega = (blackScholesFormula(true, K, S0, (σ + h)^2 * T, exp(-r * T), exp(-r * T)) - blackScholesFormula(true, K, S0, (σ - h)^2 * T, exp(-r * T), exp(-r * T))) / 2h
    println("ForwardDiff ", g, " +- ", gse, "  Black ", [delta, vega])
    @test abs(g[1] - delta) < 4 * gse[1] && abs(g[2] - vega) < 4 * gse[2]
    # Bermudan put: the library Longstaff-Schwartz and the language on the same Sobol points, both estimators
    exT = collect(1:12) ./ 12
    gb = MC.blackPathGen([S0], [0.3], 0.05, [0.0], ones(1, 1), exT)
    lib = MC.BermudanOption(false, K, exT; fixing=S0, degree=3)
    dsl = bermudan(exercise=exercise(exT) do st, m
        x = m.S / 100
        max(K - m.S, 0.0), (1.0, x, x^2, x^3)
    end)
    n = 40_000
    for tvr in (false, true)
        a = MC.simulateLongstaffSchwartz(PL.sobolSeq(MC.pathDims(gb), n, 1234), gb, lib, n ÷ 2, n ÷ 2; regMethod=MC.QRRegression(),
            isTsitsiklisVanRoy=tvr)
        b = NL.priceBermudan(PL.Digital(), dsl, gb, n; qmc=true, regMethod=MC.QRRegression(), isTsitsiklisVanRoy=tvr)
        println("Bermudan put, Tsitsiklis-Van Roy=$tvr: library ", a[1], "  language ", b[1])
        @test abs(a[1] - b[1]) < 1e-12
    end
    # reverse mode needs Enzyme (package extension)
    if Base.get_extension(AQFED, :AQFEDEnzymeExt) === nothing
        msg = try
            bookGradient(mk, [S0, σ], bk, 2^10; mode=:reverse); ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("needs Enzyme", msg)
    end
end
