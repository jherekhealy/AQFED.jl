# The DSL pricer of the cliquet calibration against the library pricer: same paths, so the same prices and
# derivatives; their speed; a calibration with each.
module PayoffCliquetTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
import AQFED.VolatilityModels as VM
import AQFED.TermStructure: HestonModel, ConstantRateCurve
import CharFuncPricing: HestonParams
import ForwardDiff

model = HestonModel(HestonParams(0.04, 3.0, 0.04, -0.7, 1.0), ConstantRateCurve(0.0), ConstantRateCurve(0.0))
specTimes = collect(range(1.0 / 12, 1.0, length=12))
payoff = MC.ListPayoff([MC.CliquetOption(cap, -1.0, 1e100, 0.0, 0.0, MC.PeriodicCashFlow(specTimes, 1.0, 1, 0.0), 0.0)
                        for cap in [0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04]])
n = parse(Int, get(ENV, "NPATHS", "65536"))

@testset "Cliquet calibration: DSL pricer equals the library pricer" begin
    for method in (MC.DVSS2X(), MC.QE())
        config = MC.GridConfig(model, specTimes, 1.0 / 52, method, mindt=0.5 / 365, tstop=1.0)
        a = VM.simulate_outputs(model, 1.0, payoff, n, config, 0; seed=42)
        b = dslCliquetPricer(model, 1.0, payoff, n, config, 0; seed=42)
        println(rpad(string(typeof(method).name.name), 8), " max |DSL - library| ", maximum(abs.(a[1] .- b[1])), "  se ", maximum(a[2]),
            "   |se diff| ", maximum(abs.(a[2] .- b[2])))
        @test maximum(abs.(a[1] .- b[1])) < 1e-14
        @test maximum(abs.(a[2] .- b[2])) < 1e-10
        VM.simulate_outputs(model, 1.0, payoff, 4096, config, 0; seed=42); dslCliquetPricer(model, 1.0, payoff, 4096, config, 0; seed=42)
        tl = minimum(@elapsed(VM.simulate_outputs(model, 1.0, payoff, n, config, 0; seed=42)) for _ in 1:3)
        td = minimum(@elapsed(dslCliquetPricer(model, 1.0, payoff, n, config, 0; seed=42)) for _ in 1:3)
        td1 = minimum(@elapsed(dslCliquetPricer(model, 1.0, payoff, n, config, 0; seed=42, nT=1)) for _ in 1:3)
        println("   $n paths: library ", round(tl, digits=3), " s   DSL 1 thread ", round(td1, digits=3), " s   DSL ",
            Threads.nthreads(), " threads ", round(td, digits=3), " s")
        # derivatives through the same paths (DVSS2X: unbiased through the likelihood ratio weight of its discrete variance)
        f(pricer) = x -> sum(pricer(VM.build_params(model, (σ=x[1], ρ=x[2], κ=x[3])), 1.0, payoff, n ÷ 4, config, 0; seed=42)[1])
        x = [1.0, -0.7, 3.0]
        ga = ForwardDiff.gradient(f(VM.simulate_outputs), x)
        gb = ForwardDiff.gradient(f(dslCliquetPricer), x)
        println("   gradient library ", ga, "  DSL ", gb)
        @test maximum(abs.(ga .- gb)) < 1e-12
    end
end

@testset "Cliquet calibration with the DSL pricer" begin
    config = MC.GridConfig(model, specTimes, 1.0 / 52, MC.DVSS2X(), mindt=0.5 / 365, tstop=1.0)
    ref = VM.simulate_outputs(model, 1.0, payoff, n, config, 0; seed=42)[1]
    start = VM.build_params(model, (σ=0.7, ρ=-0.5))
    tl = @elapsed cl, fl = VM.calibrateCliquets(start, (:σ, :ρ), [0.1, -0.99], [3.0, 0.5], ref; config=config, spot=1.0,
        payoff=payoff, n_schedule=[n])
    td = @elapsed cd, fd = VM.calibrateCliquets(start, (:σ, :ρ), [0.1, -0.99], [3.0, 0.5], ref; config=config, spot=1.0,
        payoff=payoff, n_schedule=[n], pricer=dslCliquetPricer)
    println("library: σ ", cl.σ, " ρ ", cl.ρ, " in ", round(tl, digits=2), " s    DSL: σ ", cd.σ, " ρ ", cd.ρ, " in ",
        round(td, digits=2), " s")
    @test abs(cl.σ - cd.σ) < 1e-10 && abs(cl.ρ - cd.ρ) < 1e-10
    @test abs(cd.σ - 1.0) < 0.02 && abs(cd.ρ + 0.7) < 0.01
end
end # module
