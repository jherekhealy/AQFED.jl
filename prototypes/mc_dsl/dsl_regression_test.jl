# Regression tests for the DSL engines: the streaming and parallel pipelines, Sobol blocks, the Ho-Lee merge.
# Run with: julia --project=<AQFED> dsl_regression_test.jl
using Test
include(joinpath(@__DIR__, "heston_adapter.jl"))
include(joinpath(@__DIR__, "mcdsl.jl"))
include(joinpath(@__DIR__, "step_dsl.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using Random

obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
ds, _ = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, ds)
n = 6_000

@testset "Sobol blocks equal the slices of the full set" begin
    ts = [0.25, 0.5, 1.0]
    full = PL.normalsSobol(ts, 3, 5000, 7; bridge=true)
    Z = Array{Float64,3}(undef, 1000, length(ts), 3)
    for start in (0, 1000, 3000)
        PL.sobolBlock!(Z, ts, 5000, start, 1000, 7; bridge=true)
        @test Z == full[start+1:start+1000, :, :]
    end
end

@testset "Streaming engine equals the block engine (Gaussian, path by path)" begin
    for qmc in (false, true)
        _, _, p0 = PL.price(PL.Digital(), ac, gm, n; qmc=qmc, threaded=false)
        _, _, p1 = PL.priceStream(PL.Digital(), ac, gm, n; qmc=qmc, block=1024, nProducers=2, nConsumers=3)
        @test maximum(abs.(p0 .- p1)) < 1e-12
    end
end

@testset "Streaming result does not depend on the number of tasks" begin
    _, _, a = PL.priceStream(PL.Digital(), ac, hg, n; nProducers=1, nConsumers=1)
    _, _, b = PL.priceStream(PL.Digital(), ac, hg, n; nProducers=3, nConsumers=4)
    @test a == b
    _, _, c = PL.priceStream(PL.Digital(), ac, gm, n; nProducers=1, nConsumers=1)
    _, _, d = PL.priceStream(PL.Digital(), ac, gm, n; nProducers=3, nConsumers=4)
    @test c == d
end

@testset "Heston Sobol: streamed paths equal the stored paths of the same sequence" begin
    seed = 1234
    seq = PL.newSobolSeq(hg.nd, n, seed)
    S, V = MC.observedPathsVariance(seq, hm, 100.0, ds, 1 / 200, 0, n)
    stored = HestonMC([100.0], hm.discountCurve, ds, log.(reshape(S, n, length(ds), 1)), reshape(V, n, length(ds), 1))
    _, _, pStored = PL.priceScalar(PL.Digital(), ac, stored, n)
    _, _, pStream = PL.priceStream(PL.Digital(), ac, hg, n; seed=seed, qmc=true, block=1024)
    @test maximum(abs.(pStored .- pStream)) < 1e-10
end

@testset "Parallel Bermudan equals the serial one (Gaussian basket, pseudo-random and Sobol)" begin
    bdG = PL.bermudanBasket(exDates=obs, weights=[0.5, 0.5], strike=95.0)
    for qmc in (false, true)
        a = PL.priceBermudan(bdG, gm, n; qmc=qmc)[1]
        b = PL.priceBermudanParallel(bdG, gm, n; qmc=qmc)[1]
        @test isapprox(a, b; rtol=1e-10)
    end
end

@testset "Ho-Lee: the merged engines reproduce the values of the separate engines" begin
    dsH = [0.25, 0.5, 1.0]
    Zh = randn(Xoshiro(1), 50, length(dsH), 3)
    m = MCDSL.HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
    sc = MCDSL.allocScenarios(m, 50, length(dsH))
    MCDSL.generate!(m, sc, Zh, dsH)
    @test sum(sc.logS) ≈ 692.4794145477862 rtol=1e-12
    @test sum(sc.aux.W) ≈ -3.565987595622075 rtol=1e-12
    @test sum(sc.aux.IW) ≈ -1.6985949514026564 rtol=1e-12
    sm = StepDSL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
    lS, W, IW = StepDSL.scenario(sm, dsH, Zh, 7)
    @test sum(lS) ≈ 13.69678694924358 rtol=1e-12
    @test sum(W) ≈ 0.4676323743509792 rtol=1e-12
    @test sum(IW) ≈ 0.3830741604206903 rtol=1e-12
end
