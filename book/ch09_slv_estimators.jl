# Chapter 11 (stochastic local volatility), sections Bin estimator and The particle method: the cost of one estimate of
# E[V | ln S] from the 65,536 particles of the last step (T=5) of the Schöbel-Zhu-local-volatility calibration of
# Table tbl:schobel_zhu_lv_bins (Van der Stoep SVI surface, Δt = 0.01, scrambled Sobol' with the Brownian bridge), with
# the particles sorted (bucket sort, then the estimate on the sorted particles) or not sorted (nodes at the quantiles of
# the first particles, one pass over all the particles). One thread. Table tbl:slv_estimator_time.

using AQFED, DataFrames
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: SVISection, VarianceSurfaceBySection, LocalVolatilityModel, SchobelZhuModel
import AQFED.Random: ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import CharFuncPricing

function slvVdsModel()
    surface = VarianceSurfaceBySection([
            SVISection(0.02211047690170513, 0.08728514140099171, -0.7470846191571271, 0.01399832600143515, 0.05952343749999972, 0.5, 1.0),
            SVISection(0.007098341000109986, 0.08061891341040876, -0.43536114522531977, 0.14912190613260817, 0.07722949218749897, 2.0, 1.0),
            SVISection(6.729216331508232e-05, 0.05413804595661382, -0.3492177313652438, 0.3205809004034747, 0.1382236328125005, 5.0, 1.0),
            SVISection(0.009964200677573882, 0.03157899101219913, -0.5202476879856001, 0.2325780180852694, 0.16806298828124872, 8.0, 1.0),
            SVISection(0.0044141318643527916, 0.03190262256058419, -0.42036142370466967, 0.41444576466757904, 0.21499192810058354, 10.0, 1.0)],
        [0.5, 2.0, 5.0, 8.0, 10.0])
    params = CharFuncPricing.SchobelZhuParams(0.17700060676549295, 0.47004835147845592, 0.12560749278392161, -0.55573864712677212, 0.13330983125180917)
    return MC.SchobelZhuLVModel(SchobelZhuModel(params, 0.0, 0.0), LocalVolatilityModel(surface, 0.0, 0.0))
end

# a calculator that keeps the particles of the last step it sees
struct SLVCapture <: MC.LocalComponentCalculator
    snap::Base.RefValue{Any}
end
MC.usesSort(::SLVCapture) = false
function MC.conditionalVarianceUnsorted(c::SLVCapture, x, v, b, st)
    c.snap[] = (copy(x), copy(v), b, st)
    return MC.conditionalVarianceUnsorted(MC.NonConformCalculator(gridSize=32, subsample=2048), x, v, b, st)
end

function slvEstimatorTime(; n=2^16, tte=5.0, Ks=(8, 32, 128, 512), reps=200)
    model = slvVdsModel()
    config = MC.GridConfig(model, [tte], 1.0 / 100, MC.EAE(withBB=true))
    seq = ScrambledSobolSeq(MC.ndims(model, config), n, Owen(30, ScramblingRngAdapter(Blabla8())))
    capture = SLVCapture(Ref{Any}(nothing))
    MC.calibrateLeverage(seq, model, 1.0, config, n, calculator=capture, nThreads=1)
    x, v, b, st = capture.snap[]
    sorter = MC.ParticleSorter(Float64, n)
    best(f) = (f(); minimum(@elapsed(f()) for _ in 1:reps) * 1e3)
    tsort = best(() -> MC.sortParticles!(sorter, x, v))
    xs, vs = map(copy, MC.sortParticles!(sorter, x, v))
    df = DataFrame(estimator=String[], K=Int[], sort_ms=Float64[], sorted_ms=Float64[], unsorted_ms=Float64[], subsample=Int[])
    for K in Ks
        ns = max(2048, 16K)
        for (name, c0, c1, m) in [("Bin", MC.BinCalculator(gridSize=K), MC.BinCalculator(gridSize=K, subsample=ns), ns),
            ("Non-conform", MC.NonConformCalculator(gridSize=K), MC.NonConformCalculator(gridSize=K, subsample=ns), ns),
            ("Particle", MC.CompactSupportCalculator(maxGridSize=K), MC.CompactSupportCalculator(maxGridSize=K, subsample=2048), 2048)]
            push!(df, (name, K, tsort, best(() -> MC.conditionalVariance(c0, xs, vs, b, st)), best(() -> MC.conditionalVarianceUnsorted(c1, x, v, b, st)), m))
        end
    end
    return df
end

@compute "slv_estimator_time" begin
    df = slvEstimatorTime()
    show(df; allrows=true)
    writetable("ch11_slv_estimator_time.csv", df)
end
