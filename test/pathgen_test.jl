using AQFED, Test, Statistics
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, LocalVolatilityModel, SVISection, VarianceSurfaceBySection, ConstantRateCurve,
    TSBlackModel, ConstantBlackModel, discountFactor
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import AQFED.Black: blackScholesFormula
import ForwardDiff
import CharFuncPricing: HestonParams
import Random: seed!

sobol(nd, n) = ScrambledSobolSeq(nd, n, Owen(30, ScramblingRngAdapter(Blabla8())))
# paths of a generator in blocks of `block`, all into one buffer of n rows (checks that blocks are slices of one run)
function allPaths(g, rng, n; block=1000)
    out = MC.pathBuffer(g, n)
    ws = MC.pathWorkspace(g)
    for s in 0:block:n-1
        rows = min(block, n - s)
        b = MC.pathBuffer(g, rows)
        MC.fillPaths!(b, g, ws, rng, s, rows)
        out.S[s+1:s+rows, :, :] .= b.S
        out.V[s+1:s+rows, :, :] .= b.V
        out.X[s+1:s+rows, :] .= b.X
        out.IX[s+1:s+rows, :] .= b.IX
    end
    return out
end

@testset "Scheme generator: same paths as the scheme driver" begin
    hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.01))
    ds = [0.0, 0.25, 0.5, 1.0]
    n = 3000
    for method in (MC.FullTruncation(), MC.QE(), MC.IVI(), MC.DVSS2X())
        g = MC.schemePathGen(hm, 100.0, ds; method=method, withBB=false)
        nd = MC.pathDims(g)
        b = allPaths(g, sobol(nd, n), n)
        S, V = MC.observedPathsVariance(sobol(nd, n), hm, 100.0, ds, 1 / 200, 0, n; method=method)
        @test b.S[:, :, 1] == S
        @test b.V[:, :, 1] == V
    end
end

@testset "Local volatility generator: same paths as the basket engine" begin
    flat(σ, s) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, s)], [1.0]), 0.02, 0.0)
    models = [flat(0.2, 100.0), flat(0.25, 90.0), flat(0.3, 110.0)]
    spots = [100.0, 90.0, 110.0]
    corr = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0]
    ds = [0.0, 0.5, 1.0]
    n = 3000
    g = MC.lvPathGen(models, spots, corr, ds; dt=1 / 52)
    nd = MC.pathDims(g)
    # one block: a pseudo-random sequence lays its points out by the size of the request
    b = allPaths(g, AbstractRNGSeq(Chacha8SIMD(), nd), n; block=n)
    old = MC.basketLVPaths(AbstractRNGSeq(Chacha8SIMD(), nd), models, spots, corr, ds, 1 / 52, 0, n)
    @test maximum(abs.(b.S .- old)) < 1e-12
    # Sobol points: any blocks give the paths of one run
    bs = allPaths(g, sobol(nd, n), n; block=700)
    olds = MC.basketLVPaths(sobol(nd, n), models, spots, corr, ds, 1 / 52, 0, n)
    @test maximum(abs.(bs.S .- olds)) < 1e-12
    # forwards with the bridge and Sobol points
    gb = MC.lvPathGen(models, spots, corr, ds; dt=1 / 52, withBB=true)
    n = 2^14
    bb = allPaths(gb, sobol(MC.pathDims(gb), n), n; block=4096)
    for i in 1:3
        @test abs(mean(bb.S[:, 3, i]) / (spots[i] * exp(0.02)) - 1) < 2e-3
    end
end

@testset "Gaussian generator: forwards, bonds and calls" begin
    n = 2^16
    ds = [0.0, 0.5, 1.0, 2.0]
    spots = [100.0, 80.0]
    corr = [1.0 0.6; 0.6 1.0]
    curve = ConstantRateCurve(0.03)
    for (rate, withBB) in ((nothing, false), (MC.HullWhite1F(0.0, 0.01, curve), false), (MC.HullWhite1F(0.1, 0.012, curve), true),
        (MC.HullWhite1F(1e-5, 0.012, curve), false))
        ρr = [0.3, -0.2]
        g = MC.blackPathGen(spots, [0.2, 0.3], 0.03, [0.01, 0.0], corr, ds; rate=rate, rateCorrelation=ρr, withBB=withBB)
        b = allPaths(g, sobol(MC.pathDims(g), n), n; block=4096)
        T = 2.0
        D = [MC.pathDiscount(g, b.X[p, 4], b.IX[p, 4], T, T) for p in 1:n]
        @test abs(mean(D) / discountFactor(curve, T) - 1) < 2e-4                    # the curve is repriced
        # bond to T seen at 1: its expectation is P(0, T) as well
        D1 = [MC.pathDiscount(g, b.X[p, 3], b.IX[p, 3], 1.0, T) for p in 1:n]
        @test abs(mean(D1) / discountFactor(curve, T) - 1) < 2e-4
        for i in 1:2
            q = (0.01, 0.0)[i]
            F = spots[i] * exp(-q * T) / discountFactor(curve, T)
            @test abs(mean(D .* b.S[:, 4, i]) / (F * discountFactor(curve, T)) - 1) < 2e-3   # discounted forward
            # call: lognormal under the T-forward measure, variance of the asset plus the rate integral and their covariance
            σ = (0.2, 0.3)[i]
            var = σ^2 * T
            if rate !== nothing
                B, B2, G1, G2, G3 = MC._hwKernel(rate.a, T)
                var += rate.σ^2 * G3 + 2 * ρr[i] * rate.σ * σ * G1
            end
            K = spots[i]
            ref = discountFactor(curve, T) * blackScholesFormula(true, K, F, var, 1.0, 1.0)
            mc = mean(D .* max.(b.S[:, 4, i] .- K, 0.0))
            @test abs(mc / ref - 1) < 5e-3
        end
    end
    # term-structure Black model through the model constructor
    tsm = TSBlackModel(VarianceSurfaceBySection([SVISection(0.04, 0.0, 0.0, 1.0, 0.0, 1.0, 100.0), SVISection(0.09, 0.0, 0.0, 1.0, 0.0, 2.0, 100.0)], [1.0, 2.0]),
        ConstantRateCurve(0.03), ConstantRateCurve(0.02))
    g = MC.gaussianPathGen([tsm], [100.0], ones(1, 1), [1.0, 2.0])
    b = allPaths(g, sobol(MC.pathDims(g), n), n; block=4096)
    for (j, t, v) in ((1, 1.0, 0.04), (2, 2.0, 0.09))
        F = 100.0 * exp(0.02 * t)
        ref = blackScholesFormula(true, 100.0, F, v * t, 1.0, 1.0)
        @test abs(mean(max.(b.S[:, j, 1] .- 100.0, 0.0)) / ref - 1) < 5e-3
    end
end

@testset "Statistics from blocks" begin
    v = randn(10_000)
    s1 = [sum(v[i:min(i + 999, end)]) for i in 1:1000:10_000]
    s2 = [sum(abs2, v[i:min(i + 999, end)]) for i in 1:1000:10_000]
    r = MC.convergenceFromBlocks(s1, s2, fill(1000, 10); minSamples=1000)
    @test r.samples == [1000, 2000, 4000, 8000, 10_000]
    @test r.means[end] ≈ mean(v)
    @test r.stderrs[end] ≈ std(v) / sqrt(10_000)
end

# reference prices by the cosine method (CharFuncPricing)
import CharFuncPricing
import CharFuncPricing: HestonParams, DoubleHestonParams, HestonTSParams, CGMYParams, DefaultCharFunc
import AQFED.TermStructure: DoubleHestonModel
cosCall(cf, K, F, T, df) = CharFuncPricing.priceEuropean(CharFuncPricing.makeCosCharFuncPricer(cf, T, 4096, 16), true, K, F, T, df)
function mcCall(g, n, K, df; seq=sobol(MC.pathDims(g), n))
    b = allPaths(g, seq, n; block=4096)
    v = df .* max.(b.S[:, end, 1] .- K, 0)
    return mean(v), std(v) / sqrt(n), b
end

@testset "Scheme generator: Alfonsi2, double Heston, time-dependent Heston" begin
    n = 2^16
    hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.01))
    F, df = 100 * exp(0.03), exp(-0.01)          # drift curve 0.03, discount curve 0.01
    ref = cosCall(DefaultCharFunc(HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)), 100.0, F, 1.0, df)
    v, se, b = mcCall(MC.schemePathGen(hm, 100.0, [0.5, 1.0]; dt=1 / 50, method=MC.Alfonsi2()), n, 100.0, df)
    println("Alfonsi2 call ", v, " ± ", se, "  COS ", ref)
    @test abs(v - ref) < 3se
    @test abs(mean(b.S[:, 1, 1]) / (100 * exp(0.015)) - 1) < 2e-3
    # double Heston, both schemes
    p1, p2 = HestonParams(0.6^2, 0.9, 0.1, -0.5, 0.1), HestonParams(0.7^2, 1.2, 0.15, -0.5, 0.2)
    dh = DoubleHestonModel(DoubleHestonParams(p1, p2), 0.03, 0.0)
    F, df = 61.9 * exp(0.03), exp(-0.03)
    ref = cosCall(DefaultCharFunc(DoubleHestonParams(p1, p2)), 61.9, F, 1.0, df)
    for method in (MC.FullTruncation(), MC.DVSS2X()), withBB in (false, true)
        g = MC.schemePathGen(dh, 61.9, [0.5, 1.0]; dt=1 / 100, method=method, withBB=withBB)
        v, se, b = mcCall(g, n, 61.9, df)
        println("double Heston ", typeof(method).name.name, " bridge=", withBB, ": ", v, " ± ", se, "  COS ", ref)
        @test MC.naux(g) == 2
        @test abs(v - ref) < 4se
        @test all(b.V[:, :, 2] .>= -1)                # the second variance is filled
    end
    # time-dependent Heston: constant parameters give the paths of HestonModel on the same grid
    hts = HestonTSParams(0.04, [1.5], [0.04], [-0.7], [0.5], [0.0])
    for method in (MC.FullTruncation(), MC.DVSS2X())
        a = MC.schemePathGen(hm, 100.0, [0.5, 1.0]; dt=1 / 50, method=method, tstop=0.5)
        td = MC.schemePathGen(MC.timeDependentHeston(hts; driftCurve=ConstantRateCurve(0.03), discountCurve=ConstantRateCurve(0.01)),
            100.0, [0.5, 1.0]; dt=1 / 50, method=method, tstop=0.5)
        ba, bt = allPaths(a, sobol(a.nd, 2000), 2000), allPaths(td, sobol(td.nd, 2000), 2000)
        @test maximum(abs.(ba.S .- bt.S)) < 1e-10
    end
    # piecewise parameters against the characteristic function of the time-dependent Heston model
    hts = HestonTSParams(0.04, [1.0, 2.0, 1.5], [0.04, 0.06, 0.05], [-0.7, -0.5, -0.6], [0.5, 0.4, 0.6], [0.0, 0.25, 0.6])
    ref = cosCall(DefaultCharFunc(hts), 1.0, 1.0, 1.0, 1.0)
    for method in (MC.FullTruncation(), MC.DVSS2X())
        g = MC.schemePathGen(MC.timeDependentHeston(hts), 1.0, [1.0]; dt=1 / 200, method=method)
        v, se, _ = mcCall(g, n, 1.0, 1.0)
        println("time-dependent Heston ", typeof(method).name.name, ": ", v, " ± ", se, "  COS ", ref)
        @test abs(v - ref) < 4se
    end
end

@testset "Levy generator: CGMY" begin
    for p in (CGMYParams(1.0, 5.0, 10.0, 0.5, 0.1), CGMYParams(5.0, 5.0, 10.0, 0.1))
        cf = DefaultCharFunc(p)
        g = MC.levyPathGen(cf, 100.0, [0.25, 0.5, 1.0]; driftCurve=ConstantRateCurve(0.02), discountCurve=ConstantRateCurve(0.03))
        n = 2^16
        b = allPaths(g, sobol(MC.pathDims(g), n), n; block=4096)
        for (j, T) in enumerate([0.25, 0.5, 1.0])
            F, df = 100 * exp(0.02T), exp(-0.03T)
            @test abs(mean(b.S[:, j, 1]) / F - 1) < 1e-4                      # martingale: the tabulated law
            for K in (90.0, 100.0, 120.0)
                v = df .* max.(b.S[:, j, 1] .- K, 0)
                ref = cosCall(cf, K, F, T, df)
                @test abs(mean(v) - ref) < 2e-3 * F
            end
        end
    end
end

@testset "Brownian bridge: blocks of a reused workspace equal one run" begin
    ds = collect(1:12) ./ 12
    hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.0), ConstantRateCurve(0.0))
    flat(σ) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, 100.0)], [1.0]), 0.02, 0.0)
    dh = DoubleHestonModel(DoubleHestonParams(HestonParams(0.36, 0.9, 0.1, -0.5, 0.1), HestonParams(0.49, 1.2, 0.15, -0.5, 0.2)), 0.03, 0.0)
    n = 3000
    for g in (MC.blackPathGen([100.0, 90.0], [0.2, 0.3], 0.02, [0.0, 0.0], [1.0 0.5; 0.5 1.0], ds; withBB=true),
        MC.schemePathGen(hm, 100.0, ds; dt=1 / 100, method=MC.FullTruncation(), withBB=true),
        MC.schemePathGen(hm, 100.0, ds; dt=1 / 100, method=MC.DVSS2X(), withBB=true),
        MC.schemePathGen(dh, 100.0, ds; dt=1 / 100, method=MC.DVSS2X(), withBB=true),
        MC.lvPathGen([flat(0.2), flat(0.3)], [100.0, 100.0], [1.0 0.5; 0.5 1.0], ds; dt=1 / 100, withBB=true))
        one = MC.pathBuffer(g, n)
        MC.fillPaths!(one, g, MC.pathWorkspace(g), sobol(MC.pathDims(g), n), 0, n)
        blocks = allPaths(g, sobol(MC.pathDims(g), n), n; block=700)
        @test maximum(abs.(one.S .- blocks.S)) < 1e-10
    end
end

@testset "Likelihood ratio weight of the discrete variance laws" begin
    # ATM call under Heston with the Feller condition violated (σ = 1) and satisfied (σ = 0.4): the ForwardDiff
    # derivative in (σ, κ) of the weighted payoff against central finite differences, over 8 Owen scramblings
    payoff = MC.VanillaOption(true, 100.0, MC.BulletCashFlow(1.0, 1.0, false, 0.0), 0.0)
    n = 2^14
    function price(x, method, s)
        T = eltype(x)
        hm = HestonModel(HestonParams(T(0.04), x[2], T(0.04), T(-0.7), x[1]), ConstantRateCurve(0.0), ConstantRateCurve(0.0))
        gen = MC.schemePathGen(hm, 100.0, [1.0]; dt=1 / 52, method=method)
        rng = Chacha8SIMD(UInt32)
        seed!(rng, s)
        seq = ScrambledSobolSeq(MC.pathDims(gen), n, Owen(31, ScramblingRngAdapter(rng)))
        return sum(MC._payoffValues(gen, payoff, seq, 0, n, 1.0)) / n
    end
    for method in (MC.DVSS2X(), MC.Alfonsi2()), σ in (1.0, 0.4)
        x = [σ, 3.0]
        # the weight is exactly 1: the prices do not change
        gen = MC.schemePathGen(HestonModel(0.04, 3.0, 0.04, -0.7, σ, ConstantRateCurve(0.0), ConstantRateCurve(0.0)), 100.0,
            [0.5, 1.0]; dt=1 / 52, method=method)
        buf = MC.pathBuffer(gen, 512)
        MC.fillPaths!(buf, gen, MC.pathWorkspace(gen), sobol(MC.pathDims(gen), 512), 0, 512)
        @test all(==(1.0), buf.LW)
        ad = reduce(hcat, [ForwardDiff.gradient(y -> price(y, method, s), x) for s in 1:8])
        fd = reduce(hcat, [[(price(x .+ [0.02, 0], method, s) - price(x .- [0.02, 0], method, s)) / 0.04,
            (price(x .+ [0, 0.2], method, s) - price(x .- [0, 0.2], method, s)) / 0.4] for s in 1:8])
        se = sqrt.(vec(var(ad; dims=2)) .+ vec(var(fd; dims=2))) ./ sqrt(8)
        diff = abs.(vec(mean(ad; dims=2)) .- vec(mean(fd; dims=2)))
        println(typeof(method).name.name, " σ=$σ: AD ", vec(mean(ad; dims=2)), "  FD ", vec(mean(fd; dims=2)), "  se ", se)
        @test all(diff .< 4 .* se)
    end
end
