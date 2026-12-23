# DVSS2 (discrete ξ) and QELong (long steps for the log-asset) of src/mc/hestonlongstep.jl, SCMC of src/mc/hestonscmc.jl,
# CJC of src/mc/hestoncjc.jl.
using AQFED, Test, Statistics, CharFuncPricing
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, ConstantRateCurve
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, ScrambledSobolSeq, Burley
import Random
# Sobol with the nested uniform scrambling of Burley, a fixed seed
function burleySobol(nd, n)
    g = Chacha8SIMD(UInt32)
    Random.seed!(g, UInt64(42))
    return ScrambledSobolSeq(nd, n, Burley{nd}(g))
end

function schemeValues(model, payoff, n, cfg)
    common = MC._common_sim_data(model, 100.0, payoff, cfg)
    pre = MC.precompute_scheme(cfg.method, model, common)
    st = MC.init_scheme_state(cfg.method, Float64, payoff, n, common.nObs)
    MC.reset_state!(st, model, common.lnf[1])
    MC._evolve_scheme!(st, burleySobol(MC.ndims(model, cfg), n), 0, cfg.method, model, common, pre, false, 0)
    MC._finalize_payoffs!(st.payoffValues, payoff, st.obsPath, common.df, n)
    return st.payoffValues
end

@testset "DVSS2 and QELong" begin
    v0, κ, θ, ρ, σ, T = 0.09, 1.0, 0.09, -0.3, 1.0, 5.0   # case III of Andersen
    model = HestonModel(v0, κ, θ, ρ, σ, 0.0, 0.0)
    # observed at every step, the long steps are the small steps: QELong is QE without the martingale correction
    dates = collect(range(1 / 8, T, step=1 / 8))
    payoff = MC.ListPayoff([MC.VanillaOption(true, 100.0, MC.BulletCashFlow(t, t, false, 0.0), 0.0) for t in dates[8:8:end]])
    a = schemeValues(model, payoff, 4096, MC.GridConfig(model, dates, 1 / 8, MC.QE(withMartingale=false)))
    b = schemeValues(model, payoff, 4096, MC.GridConfig(model, dates, 1 / 8, MC.QELong()))
    @test maximum(abs.(a .- b)) < 1e-10
    # against the exact price, the forward as control variate
    exact = CharFuncPricing.priceEuropean(CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v0, κ, θ, ρ, σ)), n=256), true, 100.0, 100.0, T, 1.0)
    vanilla = MC.ListPayoff([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in (100.0, 0.0)])
    for method in (MC.DVSS2(), MC.QELong())
        r = schemeValues(model, vanilla, 1 << 18, MC.GridConfig(model, [T], 1 / 16, method))
        c, f = r[1, :], r[2, :]
        x = c .- cov(c, f) / var(f) .* (f .- 100.0)
        @test abs(mean(x) - exact) < 4 * std(x) / sqrt(length(x))
    end
    @test_throws ArgumentError MC.DVSS2(withBB=true)
    @test_throws ArgumentError MC.QELong(withBB=true)
end

@testset "SCMC" begin
    # case I of Andersen, 4κθ/σ² = 0.08: the Gauss points of the paper broke the scheme on several steps
    v0, κ, θ, ρ, σ, T = 0.04, 0.5, 0.04, -0.9, 1.0, 10.0
    model = HestonModel(v0, κ, θ, ρ, σ, 0.0, 0.0)
    pricer = CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v0, κ, θ, ρ, σ)), n=256)
    strikes = [70.0, 100.0, 140.0]
    vanilla = MC.ListPayoff(vcat([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in strikes],
        [MC.VanillaOption(true, 0.0, MC.BulletCashFlow(T, T, false, 0.0), 0.0)]))
    n = 1 << 18
    for N in (1, 2, 5)
        cfg = MC.GridConfig(model, collect(range(T / N, T, length=N)), T / N, MC.SCMC())
        @test length(cfg.genTimes) == N + 1
        r = schemeValues(model, vanilla, n, cfg)
        f = r[end, :]
        @test abs(mean(f) - 100) < 4 * std(f) / sqrt(n)   # martingale
        for (i, k) in enumerate(strikes)
            c = r[i, :]
            x = c .- cov(c, f) / var(f) .* (f .- 100.0)
            # the error of the scheme (at most 0.03 on 2^20 paths) and the Monte Carlo error
            @test abs(mean(x) - CharFuncPricing.priceEuropean(pricer, true, k, 100.0, T, 1.0)) < 0.03 + 4 * std(x) / sqrt(n)
        end
    end
    # the steps of equal length share their tables
    cfg = MC.GridConfig(model, collect(range(1.0, T, length=10)), 1.0, MC.SCMC())
    steps = MC.precompute_scheme(cfg.method, model, MC._common_sim_data(model, 100.0, vanilla, cfg))
    @test all(steps[d] === steps[2] for d in 3:length(steps))
    # positive correlation: the martingale factor E[exp((κρ/σ - ρ²/2) y + ρ/σ w)] must stay finite (exponential tail of y)
    modelP = HestonModel(v0, κ, θ, 0.5, σ, 0.0, 0.0)
    cfgP = MC.GridConfig(modelP, collect(range(1.0, 5.0, length=5)), 1.0, MC.SCMC())
    stepsP = MC.precompute_scheme(cfgP.method, modelP, MC._common_sim_data(modelP, 100.0, vanilla, cfgP))
    @test all(all(abs.(s.logM) .< 0.01) for s in stepsP)
    @test_throws ArgumentError MC.SCMC(withBB=true)
end

@testset "CJC" begin
    # case I of Andersen, 4κθ/σ² = 0.08, from one step to many small steps
    v0, κ, θ, ρ, σ, T = 0.04, 0.5, 0.04, -0.9, 1.0, 10.0
    model = HestonModel(v0, κ, θ, ρ, σ, 0.0, 0.0)
    pricer = CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v0, κ, θ, ρ, σ)), n=256)
    strikes = [70.0, 100.0, 140.0]
    vanilla = MC.ListPayoff(vcat([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in strikes],
        [MC.VanillaOption(true, 0.0, MC.BulletCashFlow(T, T, false, 0.0), 0.0)]))
    n = 1 << 18
    for N in (1, 5, 40)
        cfg = MC.GridConfig(model, collect(range(T / N, T, length=N)), T / N, MC.CJC())
        r = schemeValues(model, vanilla, n, cfg)
        f = r[end, :]
        @test abs(mean(f) - 100) < 4 * std(f) / sqrt(n)
        for (i, k) in enumerate(strikes)
            c = r[i, :]
            x = c .- cov(c, f) / var(f) .* (f .- 100.0)
            @test abs(mean(x) - CharFuncPricing.priceEuropean(pricer, true, k, 100.0, T, 1.0)) < 0.02 + 4 * std(x) / sqrt(n)
        end
    end
    cfg = MC.GridConfig(model, collect(range(1.0, T, length=10)), 1.0, MC.CJC())
    steps = MC.precompute_scheme(cfg.method, model, MC._common_sim_data(model, 100.0, vanilla, cfg))
    @test all(steps[d] === steps[2] for d in 3:length(steps))
    # the shape tables have unit mean (on the Gauss-Hermite rule of their construction)
    xg, wg = MC.gausshermite(128)
    for t in (steps[2].A, steps[2].B, steps[2].W), l in axes(t.q, 2)
        @test abs(sum(wg[i] * MC._shapeColumn(t, l, sqrt(2) * xg[i]) for i in eachindex(xg)) / sqrt(pi) - 1) < 1e-10
    end
    modelP = HestonModel(v0, κ, θ, 0.5, σ, 0.0, 0.0)
    cfgP = MC.GridConfig(modelP, collect(range(1.0, 5.0, length=5)), 1.0, MC.CJC())
    stepsP = MC.precompute_scheme(cfgP.method, modelP, MC._common_sim_data(modelP, 100.0, vanilla, cfgP))
    @test all(all(isfinite.(s.logM)) && all(abs.(s.logM) .< 0.01) for s in stepsP)
    @test_throws ArgumentError MC.CJC(withBB=true)
end

@testset "QEG" begin
    # the conditional mean and variance of the integrated variance given both ends are exact
    for (κ, θ, σ, τ) in ((0.5, 0.04, 1.0, 1.0), (1.0, 0.09, 1.0, 0.125))
        p = MC._QEGStep(κ, θ, σ, -0.5, 1.0, τ, 2.0, false)
        for (v, w) in ((0.0, 0.0), (0.04, 0.04), (0.3, 0.1), (1.0, 2.0))
            z = p.cz * sqrt(v * w)
            Eη, Vη = MC._etaMoments(p.eta, p.ν, z)
            m, s2 = MC._integratedVarianceMoments(κ, θ, σ, v, w, τ)
            @test abs(((v + w) * p.μ1 + p.c0 + p.c1 * Eη) / m - 1) < 1e-4
            @test abs(((v + w) * p.σ1sq + p.vX2 + p.vZ * Eη + p.c1^2 * Vη) / s2 - 1) < 1e-3
        end
    end
    # the gamma table has unit mean and variance 1/k
    G = MC._gammaTable()
    xg, wg = MC.gausshermite(128)
    for k in (0.05, 1.0, 100.0)
        g = [MC._gammaShape(G, k, sqrt(2) * x) for x in xg]
        @test abs(sum(wg .* g) / sqrt(pi) - 1) < 1e-10
        @test abs(k * (sum(wg .* g .^ 2) / sqrt(pi) - 1) - 1) < 1e-3
    end
    # case III of Andersen with half-year steps
    v0, κ, θ, ρ, σ, T = 0.09, 1.0, 0.09, -0.3, 1.0, 5.0
    model = HestonModel(v0, κ, θ, ρ, σ, 0.0, 0.0)
    pricer = CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v0, κ, θ, ρ, σ)), n=256)
    strikes = [70.0, 100.0, 140.0]
    vanilla = MC.ListPayoff(vcat([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in strikes],
        [MC.VanillaOption(true, 0.0, MC.BulletCashFlow(T, T, false, 0.0), 0.0)]))
    n = 1 << 18
    r = schemeValues(model, vanilla, n, MC.GridConfig(model, [T], 0.5, MC.QEG()))
    f = r[end, :]
    @test abs(mean(f) - 100) < 4 * std(f) / sqrt(n)
    for (i, k) in enumerate(strikes)
        c = r[i, :]
        x = c .- cov(c, f) / var(f) .* (f .- 100.0)
        @test abs(mean(x) - CharFuncPricing.priceEuropean(pricer, true, k, 100.0, T, 1.0)) < 0.02 + 4 * std(x) / sqrt(n)
    end
    # time-dependent Heston against its characteristic function, the grid contains the change times of the parameters
    hts = HestonTSParams(0.04, [0.5, 0.3, 1.0], [0.04, 0.09, 0.05], [-0.9, -0.5, -0.3], [1.0, 0.8, 1.2], [0.0, 1.0, 3.0])
    T = 5.0
    td = MC.timeDependentHeston(hts)
    cos = CharFuncPricing.makeCosCharFuncPricer(CharFuncPricing.DefaultCharFunc(hts), T, 8192, 16)
    r = schemeValues(td, vanilla, n, MC.GridConfig(td, [T], 0.5, MC.QEG()))
    f = r[end, :]
    @test abs(mean(f) - 100) < 4 * std(f) / sqrt(n)
    for (i, k) in enumerate(strikes)
        c = r[i, :]
        x = c .- cov(c, f) / var(f) .* (f .- 100.0)
        @test abs(mean(x) - CharFuncPricing.priceEuropean(cos, true, k, 100.0, T, 1.0)) < 0.02 + 4 * std(x) / sqrt(n)
    end
    # a constant leverage l is the Heston model of variance l²v: the same paths
    l = 1.5
    tl = MC.PiecewiseHestonModel(v0, [κ], [θ], [ρ], [σ], MC.StepFunction([0.0], [l]), [0.0], ConstantRateCurve(0.0), ConstantRateCurve(0.0))
    hl = HestonModel(l^2 * v0, κ, l^2 * θ, ρ, l * σ, 0.0, 0.0)
    ra = schemeValues(tl, vanilla, 4096, MC.GridConfig(tl, [T], 1.0, MC.QEG()))
    rb = schemeValues(hl, vanilla, 4096, MC.GridConfig(hl, [T], 1.0, MC.QEG()))
    @test maximum(abs.(ra .- rb)) < 1e-8
    @test_throws ArgumentError MC.QEG(withBB=true)
    # the table of χ²_δ(λ)/(δ + λ): exact at a node, close to the exact table of δ between the nodes
    xs = range(-4.5, 4.5, length=91)
    shapes(t, δ, λ) = [MC._chisqShape(t, δ, λ, log1p(λ), x) for x in xs]
    δn = exp10(-1)
    @test maximum(abs.(shapes(MC._chisqSlice(δn), δn, 1.0) .- shapes(MC._chisqExactTable(δn), δn, 1.0))) < 1e-10
    for δ in (0.0613, 0.36), λ in (0.0, 1.0, 30.0)
        e = shapes(MC._chisqExactTable(δ), δ, λ)
        @test maximum(abs.(shapes(MC._chisqSlice(δ), δ, λ) .- e) ./ max.(e, 1.0)) < 5e-3
    end
    @test isfile(MC._chisqNodeFile(-8))
end

@testset "QTG and QEX" begin
    # the squared truncated Gaussian matches the two moments of QE for all ψ, and is the quadratic branch for small ψ
    t = MC._qtgTable()
    for ψ in exp10.(range(-2, 4, length=61))
        b, c, Φm = MC._qtgParams(t, ψ)
        @test abs(c * MC._qtgG1(b) - 1) < 1e-4
        @test abs((c^2 * MC._qtgG2(b) - 1) / ψ - 1) < 1e-4
        @test abs(Φm - MC.normcdf(-b)) < 1e-6
    end
    b1, c1, _ = MC._qtgParams(t, MC._QTG_PSI0 * (1 - 1e-12))
    b2, c2, _ = MC._qtgParams(t, MC._QTG_PSI0 * (1 + 1e-12))
    @test abs(b1 - b2) < 1e-6 && abs(c1 - c2) < 1e-8
    # case III of Andersen with quarterly steps, against the exact price
    v0, κ, θ, ρ, σ, T = 0.09, 1.0, 0.09, -0.3, 1.0, 5.0
    model = HestonModel(v0, κ, θ, ρ, σ, 0.0, 0.0)
    pricer = CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v0, κ, θ, ρ, σ)), n=256)
    strikes = [70.0, 100.0, 140.0]
    vanilla = MC.ListPayoff(vcat([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in strikes],
        [MC.VanillaOption(true, 0.0, MC.BulletCashFlow(T, T, false, 0.0), 0.0)]))
    n = 1 << 18
    for method in (MC.QTG(), MC.QEX())
        r = schemeValues(model, vanilla, n, MC.GridConfig(model, [T], 0.25, method))
        f = r[end, :]
        @test abs(mean(f) - 100) < 4 * std(f) / sqrt(n)
        for (i, k) in enumerate(strikes)
            c = r[i, :]
            x = c .- cov(c, f) / var(f) .* (f .- 100.0)
            @test abs(mean(x) - CharFuncPricing.priceEuropean(pricer, true, k, 100.0, T, 1.0)) < 0.05 + 4 * std(x) / sqrt(n)
        end
    end
    @test_throws ArgumentError MC.QTG(withBB=true)
    @test_throws ArgumentError MC.QEX(withBB=true)
    # time-dependent Heston against its characteristic function, and a constant leverage l equal to the Heston model of l²v
    hts = HestonTSParams(0.04, [0.5, 0.3, 1.0], [0.04, 0.09, 0.05], [-0.9, -0.5, -0.3], [1.0, 0.8, 1.2], [0.0, 1.0, 3.0])
    T = 5.0
    td = MC.timeDependentHeston(hts)
    cos = CharFuncPricing.makeCosCharFuncPricer(CharFuncPricing.DefaultCharFunc(hts), T, 8192, 16)
    vanillaT = MC.ListPayoff([MC.VanillaOption(true, k, MC.BulletCashFlow(T, T, false, 0.0), 0.0) for k in (70.0, 100.0, 140.0)])
    nT = 1 << 17
    for method in (MC.QTG(), MC.QEX())
        r = schemeValues(td, vanillaT, nT, MC.GridConfig(td, [T], 0.25, method))
        f = r[end, :]
        for (i, k) in enumerate((70.0, 100.0, 140.0))
            @test abs(mean(r[i, :]) - CharFuncPricing.priceEuropean(cos, true, k, 100.0, T, 1.0)) < 0.03 + 4 * std(r[i, :]) / sqrt(nT)
        end
        l = 1.5
        tl = MC.PiecewiseHestonModel(0.04, [0.5], [0.04], [-0.9], [1.0], MC.StepFunction([0.0], [l]), [0.0], ConstantRateCurve(0.0), ConstantRateCurve(0.0))
        hl = HestonModel(l^2 * 0.04, 0.5, l^2 * 0.04, -0.9, l * 1.0, 0.0, 0.0)
        ra = schemeValues(tl, vanillaT, 4096, MC.GridConfig(tl, [T], 1.0, method))
        rb = schemeValues(hl, vanillaT, 4096, MC.GridConfig(hl, [T], 1.0, method))
        @test maximum(abs.(ra .- rb)) < 1e-8
    end
end

@testset "QTG, QEX, QEG: ForwardDiff" begin
    # the gradient of a cliquet strip through the schemes (ForwardDiff on the model parameters) equals the central
    # difference on the same Sobol points: the maps are smooth, and the tables carry their derivatives in δ, ν and ψ
    import AQFED.VolatilityModels as VM
    import CharFuncPricing: HestonParams
    import ForwardDiff
    model = HestonModel(HestonParams(0.05, 3.0, 0.04, -0.7, 1.0), ConstantRateCurve(0.0), ConstantRateCurve(0.0))
    dates = collect(range(1.0 / 12, 1.0, length=12))
    payoff = MC.ListPayoff([MC.CliquetOption(cap, -1.0, 1e100, 0.0, 0.0, MC.PeriodicCashFlow(dates, 1.0, 1, 0.0), 0.0)
                            for cap in (0.01, 0.02, 0.04)])
    x = [1.0, -0.7, 3.0, 0.04, 0.05]
    for method in (MC.QTG(), MC.QEX(), MC.QEG())
        config = MC.GridConfig(model, dates, 1.0 / 52, method, mindt=0.5 / 365, tstop=1.0)
        f = y -> sum(VM.simulate_outputs(VM.build_params(model, (σ=y[1], ρ=y[2], κ=y[3], θ=y[4], v0=y[5])), 1.0, payoff, 4096,
            config, 0; seed=42)[1])
        g = ForwardDiff.gradient(f, x)
        for k in 1:5
            h = 1e-5 * max(abs(x[k]), 0.01)
            e = zeros(5)
            e[k] = h
            fd = (f(x .+ e) - f(x .- e)) / 2h
            @test abs(g[k] - fd) < 2e-3 * max(abs(fd), 0.05)
        end
    end
end
