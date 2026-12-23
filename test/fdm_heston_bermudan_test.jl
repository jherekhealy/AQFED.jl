using AQFED, Test
import AQFED.FDM: priceFDM2D, VanillaFDM2DPayoff, VanillaAmericanFDM2DPayoff, BermudanFDM2DPayoff
import AQFED.TermStructure: HestonModel, HestonParams, ConstantRateCurve, discountFactor
import AQFED.Black: blackScholesFormula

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
