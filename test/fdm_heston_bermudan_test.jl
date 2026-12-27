using AQFED, Test
import AQFED.FDM: priceFDM2D, gridValue, VanillaFDM2DPayoff, VanillaAmericanFDM2DPayoff, BermudanFDM2DPayoff
import AQFED.TermStructure: HestonModel, HestonParams, ConstantRateCurve, discountFactor
import AQFED.Black: blackScholesFormula
import CharFuncPricing

# Bilinear interpolation of the PDE grid at (spot, v).
function fdmGridValue(S, V, F, s, v)
    i = clamp(searchsortedlast(S, s), 1, length(S) - 1)
    j = clamp(searchsortedlast(V, v), 1, length(V) - 1)
    a = (s - S[i]) / (S[i+1] - S[i])
    b = (v - V[j]) / (V[j+1] - V[j])
    return (1 - a) * (1 - b) * F[i, j] + a * (1 - b) * F[i+1, j] + (1 - a) * b * F[i, j+1] + a * b * F[i+1, j+1]
end

# Heston put on the RKG2 PDE. exTimes = nothing gives the American put (early exercise at every step).
function fdmPut(model, spot, K, T, exTimes; M=201, L=51, N=400)
    p = HestonParams(model.v0, model.κ, model.θ, model.ρ, model.σ)
    fc = t -> discountFactor(model.driftCurve, t)
    dc = t -> discountFactor(model.discountCurve, t)
    payoff = if exTimes === nothing
        VanillaAmericanFDM2DPayoff(T, [K], [false], [zeros(M, L)])
    else
        BermudanFDM2DPayoff(T, Float64.(exTimes), [K], [false], [zeros(M, L)])
    end
    S, V, vals = priceFDM2D(payoff, p, spot, fc, dc, N; method="RKG2")
    return fdmGridValue(S, V, vals[1], spot, model.v0)
end

@testset "Heston PDE European put matches Black-Scholes when the variance is nearly constant" begin
    r, spot, K, T, vol = 0.03, 100.0, 100.0, 1.0, 0.2
    # sigma tiny and theta = v0: the variance stays at vol^2, so the model is Black-Scholes with that vol
    m = HestonModel(vol^2, 1.5, vol^2, 0.0, 1e-3, ConstantRateCurve(r), ConstantRateCurve(r))
    bs = blackScholesFormula(false, K, spot, vol^2 * T, exp(-r * T), exp(-r * T))
    pde = fdmPut(m, spot, K, T, [T])
    @test isapprox(pde, bs; atol=0.02)
end

@testset "Heston PDE Bermudan put: European ≤ Bermudan ≤ American, increasing in the exercise dates" begin
    r, spot, K, T = 0.03, 100.0, 100.0, 1.0
    m = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
    tol = 1e-3
    european = fdmPut(m, spot, K, T, [T])
    b4 = fdmPut(m, spot, K, T, [0.25, 0.5, 0.75, 1.0])
    b12 = fdmPut(m, spot, K, T, collect(range(T / 12, T, length=12)))
    b52 = fdmPut(m, spot, K, T, collect(range(T / 52, T, length=52)))
    american = fdmPut(m, spot, K, T, nothing)
    @test european + tol ≤ b4
    @test b4 ≤ b12 + tol
    @test b12 ≤ b52 + tol
    @test b52 ≤ american + tol
    # an exercise set that is a subset of the American dates is worth less than American
    @test fdmPut(m, spot, K, T, [0.5, 1.0]) ≤ american + tol
end

@testset "Heston PDE put regression values (original Bermudan example)" begin
    r, spot, K, T = 0.03, 100.0, 100.0, 1.0
    m = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
    @test isapprox(fdmPut(m, spot, K, T, [T]), 5.8387; atol=0.005)
    @test isapprox(fdmPut(m, spot, K, T, nothing), 6.1292; atol=0.005)
end

@testset "Heston PDE time steps: stencil against the sparse matrices, ADI schemes against RKG2" begin
    FDM = AQFED.FDM
    M, L = 31, 21 # L is not a multiple of the 8 interleaved rows
    S = collect(range(0.0, 300.0, length=M))
    V = collect(range(0.0, 0.8, length=L))
    system = FDM.makeSystem("Partial Exponential Fitting", 1.0, 0.05, S, ones(M), ones(M), V, ones(L), ones(L),
        S[2], V[2], 1.5, 0.04, 0.5, -0.7, 0.03, 0.01, false, M, L)
    s = FDM.HestonStencil(system..., M, L)
    A0, A1, A2 = FDM.makeSparseSystem(system..., L, M)
    x = [sin(1.3k) + cos(0.01k^2) for k in 1:M*L]
    y = similar(x)
    @test FDM.mulA!(y, s, x) ≈ (A0 + A1 + A2) * x
    @test FDM.stencil!(y, s, 0.7, x, 0.1, 2x, 0.2, 3x, 0.3, 4x, 0.4) ≈ 3.0x - 0.7 * (A0 + A1 + A2) * x
    f = FDM.solve!(copy(x), FDM.ADIFactors(s, 0.3))
    @test (x + 0.3 * A1 * (f + 0.3 * A2 * f) - x) + (f + 0.3 * A2 * f) ≈ x
    # enough corrections give TR-BDF2 with exact stages
    γ = 2 - sqrt(2)
    B = Matrix(A0 + A1 + A2)
    G = (one(B) + γ / 2 * B) \ (x - γ / 2 * B * x)
    exact = (one(B) + γ / 2 * B) \ ((G - (1 - γ)^2 * x) / (γ * (2 - γ)))
    @test FDM.step!(copy(x), FDM.HestonTRBDF2(s, corrections=(400, 400))) ≈ exact rtol = 1e-8

    r, spot, K, T = 0.03, 100.0, 100.0, 1.0
    params = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    curve = t -> exp(-r * t)
    price(method, N) = begin
        payoff = VanillaFDM2DPayoff(T, [K], [false], [zeros(101, 51)])
        Sg, Vg, vals = priceFDM2D(payoff, params, spot, curve, curve, N; method=method, exponentialFitting="Partial Exponential Fitting")
        fdmGridValue(Sg, Vg, vals[1], spot, 0.04)
    end
    reference = price("RKG2", 800)
    for method in ("RKG2", "HV", "TRBDF2")
        e20, e40 = abs(price(method, 20) - reference), abs(price(method, 40) - reference)
        @test e20 < 5e-3
        @test 3 < e20 / e40 < 5.5 # second order
    end
end

@testset "Heston PDE grids" begin
    FDM = AQFED.FDM
    axis = FDM.sinhAxis(0.0, 300.0, 40, 100.0, 25.0, centerOnNode=true)
    @test axis.x[1] == 0.0
    @test 100.0 in axis.x
    @test axis.x[end] >= 300.0
    @test argmin(diff(axis.x)) in searchsortedfirst(axis.x, 100.0) .+ (-1:0)
    @test FDM.sinhAxis(0.0, 0.8, 21, 0.04, 0.08).x[[1, end]] == [0.0, 0.8]
    # the Jacobians of the map and of the nodes agree to the second order
    nodes = FDM.GridAxis(axis.x)
    @test nodes.J[2:end-1] ./ nodes.h ≈ axis.J[2:end-1] .* axis.h rtol = 1e-2
    @test nodes.Jm[2:end] ./ nodes.h ≈ axis.Jm[2:end] .* axis.h rtol = 1e-2
    @test_throws ArgumentError FDM.GridAxis([0.0, 2.0, 1.0])
    @test_throws ArgumentError FDM.sinhAxis(0.0, 300.0, 40, 400.0, 25.0, centerOnNode=true)
end

@testset "Interpolation on the PDE grid" begin
    S, V = [0.0, 1.0, 2.5, 3.0, 4.2, 5.0], [0.0, 0.1, 0.25, 0.5, 0.6]
    f(s, v) = (1 + s - 0.3s^3) * (2 - v + 4v^3)
    F = [f(s, v) for s in S, v in V]
    @test all(gridValue(S, V, F, s, v) ≈ f(s, v) for s in 0:0.31:5, v in 0:0.07:0.6) #exact for cubic polynomials
    @test gridValue(S, V, F, 6.0, -0.1) ≈ f(5.0, 0.0) #constant outside
end

@testset "Heston PDE sinh spot grid, rates and arguments" begin
    FDM = AQFED.FDM
    spot, T = 100.0, 1.0
    params = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    exact(p, K, T, forward, df) = CharFuncPricing.priceEuropean(
        CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(p)), false, K, forward, T, df)
    flat(rate) = t -> exp(-rate * t)
    function price(p, K, T, fc, dc; M=101, L=51, N=40, kwargs...)
        payoff = VanillaFDM2DPayoff(T, [K], [false], [zeros(M, L)])
        S, V, vals = priceFDM2D(payoff, p, spot, fc, dc, N; exponentialFitting="Partial Exponential Fitting", kwargs...)
        return gridValue(S, V, vals[1], spot, p.v0)
    end
    fc, dc = flat(0.02), flat(0.03)
    for K in (80.0, 100.0, 130.0)
        ref = exact(params, K, T, spot / fc(T), dc(T))
        for method in ("RKG2", "HV", "TRBDF2")
            @test price(params, K, T, fc, dc; method=method, sDisc="Sinh") ≈ ref atol = 8e-3
        end
    end
    # large vol-of-vol, five years: the uniform grid is an order of magnitude less accurate
    volatile = HestonParams(0.09, 1.0, 0.09, -0.3, 1.0)
    ref = exact(volatile, 100.0, 5.0, spot / fc(5.0), dc(5.0))
    sinhError = abs(price(volatile, 100.0, 5.0, fc, dc; method="HV", sDisc="Sinh") - ref)
    @test sinhError < 2e-2
    @test sinhError < abs(price(volatile, 100.0, 5.0, fc, dc; method="HV", sDisc="Linear") - ref) / 5
    # initial variance far above θ: the domain must follow it
    high = HestonParams(0.2, 2.0, 0.02, -0.5, 0.6)
    for sDisc in ("Linear", "Exp", "Sinh")
        @test price(high, 130.0, 0.25, fc, dc; method="HV", sDisc=sDisc) ≈ exact(high, 130.0, 0.25, spot / fc(0.25), dc(0.25)) atol = 3e-2
    end
    # a user grid, here the nodes of the package grids
    nodes = AQFED.FDM.makeArray(AQFED.FDM.SinhGrid(0.1), range(0.0, 1.0, length=101), 0.0, 250.0, [100.0], [false])
    @test price(params, 100.0, T, fc, dc; method="HV", sDisc=FDM.GridAxis(nodes)) ≈ exact(params, 100.0, T, spot / fc(T), dc(T)) atol = 1e-2

    # time-dependent rates. An option deep in the money, exercisable at 0.5 only, is worth K - S at that date: its value depends on
    # the rates up to 0.5, not on their average up to the maturity.
    rateCurve(t) = exp(-0.1 * min(t, 0.5))
    forwardCurve(t) = rateCurve(t)
    ref = exact(params, 100.0, T, spot / forwardCurve(T), rateCurve(T))
    for method in ("RKG2", "HV", "TRBDF2")
        @test price(params, 100.0, T, forwardCurve, rateCurve; method=method, sDisc="Sinh") ≈ ref atol = 8e-3
        payoff = BermudanFDM2DPayoff(T, [0.5], [200.0], [false], [zeros(101, 51)])
        S, V, vals = priceFDM2D(payoff, params, spot, forwardCurve, rateCurve, 40; method=method, sDisc="Sinh",
            exponentialFitting="Partial Exponential Fitting")
        # the rate is zero after 0.5: early exercise and holding are worth the same, K exp(-0.05) - S
        @test gridValue(S, V, vals[1], spot, params.v0) ≈ 200 * exp(-0.05) - spot atol = 5e-2
    end

    @test_throws ArgumentError price(params, 100.0, T, fc, dc; method="RKG")
    @test_throws ArgumentError price(params, 100.0, T, fc, dc; sDisc="Sin")
    @test_throws ArgumentError price(params, 100.0, T, fc, dc; vDisc="Exp")
    @test_throws ArgumentError price(params, 100.0, T, fc, dc; Smax=90.0)
    @test_throws DimensionMismatch price(params, 100.0, T, fc, dc; sDisc=FDM.GridAxis(0.0:250.0))
    # full fitting without rates: the fitted diffusion must not be 0/0. Second order in the grid and time steps.
    ref = exact(params, 100.0, T, spot, 1.0)
    coarse, fine = [abs(price(params, 100.0, T, flat(0.0), flat(0.0); sDisc="Sinh", method="HV", exponentialFitting="Full",
        M=100n + 1, L=50n + 1, N=40n) - ref) for n in (2, 4)]
    @test fine < 1e-3
    @test 3 < coarse / fine < 5.5
end

@testset "Payoff smoothing on the grid" begin
    FDM = AQFED.FDM
    cell, hat, none = FDM.CellAveraging(), FDM.KreissSmoothing(), FDM.NoSmoothing()
    smooth = FDM.smoothedPositivePart
    # one dimension: the closed form is the integral of the one-dimensional payoffs
    for k in -1.3:0.1:1.3
        expected = abs(k) < 1 ? FDM.applyKreissSmoothing(x -> max(x - k, 0.0), k, 0.0, 1.0) : max(-k, 0.0)
        @test smooth(hat, -k, 1.0) ≈ expected atol = 1e-7
    end
    # two dimensions, against a midpoint rule
    n = 200
    xs = [(i - 0.5) / n - 1 for i in 1:2n]
    hatRule(c, α, β) = sum(max(c + α * x + β * y, 0.0) * (1 - abs(x)) * (1 - abs(y)) for x in xs, y in xs) / n^2
    cellRule(c, α, β) = sum(max(c + (α * x + β * y) / 2, 0.0) for x in xs, y in xs) / (2n)^2
    for (α, β) in ((1.0, 1.0), (0.3, 1.0), (1.0, 0.01), (1e-9, 1.0), (0.0, 1.0)), c in (-1.2, -0.4, 0.0, 0.25, 0.9)
        @test smooth(hat, c, α, β) ≈ hatRule(c, α, β) atol = 2e-5
        @test smooth(cell, c, α, β) ≈ cellRule(c, α, β) atol = 2e-5
        @test smooth(hat, c, α, β) - smooth(hat, -c, α, β) ≈ c atol = 1e-9 # call minus put
    end
    @test smooth(hat, 1e-4, 1e-3, 1.0) ≈ smooth(hat, 1e-4, 0.999e-3, 1.0) atol = 1e-6 # both sides of the switch to one dimension
    @test smooth(hat, 0.0, 0.0, 0.0) == 0.0
    # any direction of variation, also a kink which only crosses the corner of a cell
    g(a, b, k) = [a * x + b * y - k for x in -1.0:1.0, y in -1.0:1.0]
    for a in (-1.0, 1.0), b in (-1.0, 1.0)
        F = FDM.positivePart!(zeros(3, 3), g(a, b, 1.2), hat)
        @test F[2, 2] ≈ 0.8^5 / 120
    end
    @test FDM.positivePart!(zeros(3, 3), g(1.0, 1.0, 1.2), none) == max.(g(1.0, 1.0, 1.2), 0.0)
    @test_throws ArgumentError FDM.payoffSmoothing("Kreis")
end

@testset "Heston PDE payoff smoothing" begin
    FDM = AQFED.FDM
    params = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    one1(t) = 1.0
    # the error does not depend on the position of the strike between the nodes
    M, L = 81, 41
    function err(K, smoothing)
        payoff = VanillaFDM2DPayoff(1.0, [K], [false], [zeros(M, L)])
        S, V, vals = priceFDM2D(payoff, params, 100.0, one1, one1, 40; method="HV", Smax=250.0, smoothing=smoothing)
        ref = CharFuncPricing.priceEuropean(CharFuncPricing.ALCharFuncPricer(CharFuncPricing.DefaultCharFunc(params)), false, K, 100.0, 1.0, 1.0)
        return gridValue(S, V, vals[1], 100.0, 0.04) - ref
    end
    h = 250.0 / (M - 1)
    raw, smoothed = [[err(100.0 + d * h, s) for d in (0.0, 0.25, 0.5, 0.75)] for s in ("None", "Kreiss")]
    @test maximum(smoothed) - minimum(smoothed) < (maximum(raw) - minimum(raw)) / 5
    @test maximum(abs, smoothed) < maximum(abs, raw) / 3
    # the early exercise floor is the exact intrinsic value, not the smoothed payoff
    S = [0.0, 50.0, 100.0, 150.0]
    american = VanillaAmericanFDM2DPayoff(1.0, [100.0], [false], [zeros(4, 3)])
    FDM.evaluateFDM2DPayoff(american, 1.0, S, [0.0, 0.1, 0.2], FDM.KreissSmoothing())
    @test american.value[1][3, 1] ≈ 50.0 / 6
    @test FDM.lowerBound(american, 1, S, [0.0, 0.1, 0.2]) == [100.0, 50.0, 0.0, 0.0]

    # options on the VIX, with fewer strikes on the VIX than on the index
    vixParams = HestonParams(0.029, 4.847, 0.027, -0.352, 1.082)
    strikesVIX = collect(range(0.05, 0.5, length=30))
    vixPayoff() = FDM.VIXFDM2DPayoff(collect(range(0.4, 1.4, length=50)), strikesVIX, 60 / 365, 30 / 365, 1.0, [zeros(60, 30) for _ in 1:100], 1.0)
    function vixPrice(k, smoothing)
        payoff = vixPayoff()
        S, V, vals = priceFDM2D(payoff, vixParams, 1.0, one1, one1, 40; method="HV", sDisc="Exp", Sdev=6, smoothing=smoothing,
            exponentialFitting="Partial Exponential Fitting")
        return gridValue(S, V, vals[k], 1.0, 0.029)
    end
    for smoothing in ("None", "Averaging", "Kreiss")
        # call minus put is linear in the strike, with a slope of minus the discount factor
        forwards = [vixPrice(k, smoothing) - vixPrice(k + 30, smoothing) + strikesVIX[k] for k in (5, 20)]
        @test forwards[1] ≈ forwards[2] atol = 1e-6
        @test 0.1 < forwards[1] < 0.2
    end
    @test vixPrice(10, "Kreiss") ≈ vixPrice(10, "None") rtol = 0.03
    @test_throws ArgumentError priceFDM2D(vixPayoff(), vixParams, 1.0, one1, one1, 41; method="HV", sDisc="Exp")
    @test_throws ArgumentError FDM.VIXFDM2DPayoff(strikesVIX, strikesVIX, 60 / 365, 30 / 365, 1.0, [zeros(4, 4) for _ in 1:59], 1.0)
end
