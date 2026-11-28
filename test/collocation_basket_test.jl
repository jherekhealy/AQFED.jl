using AQFED, Test, Printf, LinearAlgebra, Random, Statistics
using AQFED.Basket, AQFED.Collocation, AQFED.Bachelier, AQFED.Black
import Polynomials, FastGaussQuadrature

#Monte Carlo price of the basket Σ w_i g_i(X_i) under the Gaussian copula (antithetic)
function mcCollocationBasket(marginals, weight, correlation, strikes; nPaths=1_000_000, seed=2024)
    rng = MersenneTwister(seed)
    C = cholesky(Symmetric(correlation)).L
    d = length(marginals)
    acc = zeros(length(strikes))
    acc2 = zeros(length(strikes))
    z = zeros(d)
    x = zeros(d)
    for _ = 1:nPaths÷2
        randn!(rng, z)
        for sgn in (1.0, -1.0)
            mul!(x, C, z)
            b = 0.0
            for i = 1:d
                b += weight[i] * marginals[i](sgn * x[i])
            end
            for (k, K) in enumerate(strikes)
                pay = max(b - K, 0.0)
                acc[k] += pay
                acc2[k] += pay^2
            end
        end
    end
    m = acc ./ nPaths
    return m, sqrt.(max.(acc2 ./ nPaths .- m .^ 2, 0.0) ./ nPaths)
end

@testset "CollocationBasket-Bachelier" begin
    #linear marginals: the basket is Gaussian, every variant is exact
    F = [100.0, 50.0, 80.0]
    s = [20.0, 15.0, 30.0]
    w = [0.3, 0.5, 0.2]
    ρ = [1.0 0.4 -0.3; 0.4 1.0 0.2; -0.3 0.2 1.0]
    marginals = [Polynomials.Polynomial([F[i], s[i]]) for i = 1:3]
    fB = dot(w, F)
    sdB = sqrt((w .* s)' * ρ * (w .* s))
    for K in (60.0, 75.0, 90.0), nDir in (0, 1)
        ref = Bachelier.bachelierFormula(true, K, fB, sdB, 1.0, 1.0)
        pricer = CollocationBasketPricer(nDirections=nDir, qz=AQFED.Math.GaussLegendre(8), zMax=8.0) #wider range than the default for 1e-10
        price = Basket.priceEuropean(pricer, true, K, 1.0, marginals, w, ρ)
        @test isapprox(price, ref, atol=1e-10)
        put = Basket.priceEuropean(pricer, false, K, 1.0, marginals, w, ρ)
        @test isapprox(put, Bachelier.bachelierFormula(false, K, fB, sdB, 1.0, 1.0), atol=1e-10)
    end
end

@testset "CollocationBasket-Lognormal" begin
    #log-collocation of degree one: Black-Scholes basket, against the two-asset quadrature
    σ = [0.2, 0.5]
    tte = 1.0
    F = [1.0, 1.0]
    w = [0.5, 0.5]
    for rho in (-0.5, 0.0, 0.5, 0.9)
        ρ = [1.0 rho; rho 1.0]
        marginals = [Collocation.LogPolynomial(Polynomials.Polynomial([0.0, F[i] * exp(-σ[i]^2 * tte / 2)]), σ[i] * sqrt(tte)) for i = 1:2]
        for K in (0.8, 1.0, 1.2)
            ref = Basket.priceEuropean(Basket.QuadBasketPricer(AQFED.Math.GaussLegendre(128)), true, K, 1.0, F, F, σ .^ 2 .* tte, w, ρ, isSplit=true)
            price = Basket.priceEuropean(CollocationBasketPricer(), true, K, 1.0, marginals, w, ρ)
            @test isapprox(price, ref, rtol=rho < 0 ? 2e-2 : 2e-3)
        end
    end
end

@testset "CollocationBasket-FlatBlackFit" begin
    #polynomial collocation fitted to flat Black smiles, two assets: exact with nDirections=1 up to the fit
    tte = 1.0
    σ = [0.2, 0.4]
    marginals = map(σ) do sig
        strikes = collect(range(exp(-2sig), exp(2sig), length=15))
        prices, weights = Collocation.weightedPrices(true, strikes, fill(sig, 15), ones(15), 1.0, 1.0, tte, vegaFloor=1e-7)
        isoc, m = Collocation.makeIsotonicCollocation(strikes, prices, weights, tte, 1.0, 1.0, deg=7)
        Collocation.Polynomial(isoc)
    end
    w = [0.5, 0.5]
    for rho in (-0.8, 0.0, 0.6)
        ρ = [1.0 rho; rho 1.0]
        for K in (0.8, 1.0, 1.25)
            ref = Basket.priceEuropean(Basket.QuadBasketPricer(AQFED.Math.GaussLegendre(128)), true, K, 1.0, [1.0, 1.0], [1.0, 1.0], σ .^ 2 .* tte, w, ρ, isSplit=true)
            price1 = Basket.priceEuropean(CollocationBasketPricer(nDirections=1), true, K, 1.0, marginals, w, ρ)
            price0 = Basket.priceEuropean(CollocationBasketPricer(nDirections=0), true, K, 1.0, marginals, w, ρ)
            @printf("rho %5.2f K %5.2f ref %.6f nDir1 %.2e nDir0 %.2e\n", rho, K, ref, price1 - ref, price0 - ref)
            @test isapprox(price1, ref, atol=2e-4)
            @test isapprox(price0, ref, atol=rho < 0 ? 3e-3 : 5e-4)
        end
    end
end

@testset "CollocationBasket-MC" begin
    #skewed cubic marginals, four assets, against Monte Carlo
    marginals = [Polynomials.Polynomial([1.0, 0.25, -0.02, 0.01]), Polynomials.Polynomial([1.0, 0.4, 0.05, 0.02]),
        Polynomials.Polynomial([1.0, 0.15, -0.01, 0.004]), Polynomials.Polynomial([1.0, 0.3, 0.0, 0.015])]
    w = fill(0.25, 4)
    ρ = fill(0.5, 4, 4)
    ρ[diagind(ρ)] .= 1
    ρ[1, 2] = ρ[2, 1] = -0.2
    strikes = [0.8, 0.9, 1.0, 1.1, 1.2]
    mc, se = mcCollocationBasket(marginals, w, ρ, strikes, nPaths=2_000_000)
    for (k, K) in enumerate(strikes), nDir in (0, 1)
        price = Basket.priceEuropean(CollocationBasketPricer(nDirections=nDir), true, K, 1.0, marginals, w, ρ)
        @printf("K %.2f nDir %d MC %.6f ± %.1e price %.6f\n", K, nDir, mc[k], se[k], price)
        @test abs(price - mc[k]) < 4se[k] + 1e-4 * mc[k]
    end
end

@testset "CollocationBasket-HermiteMoments" begin
    #fast third moment (matrix products over pair counts) against the direct sum over the Hermite triples
    rng = MersenneTwister(7)
    for (n, d) in ((4, 3), (8, 5), (12, 2))
        hm = Basket.HermiteMoments(n)
        h = randn(rng, n, d)
        A = randn(rng, d, d)
        S = A * A' + 0.1I
        Σ = S ./ sqrt.(diag(S) * diag(S)')
        C = Basket.correlationPowers(Σ, n)
        m = Basket.conditionalMoments(h, C, hm, Basket.MomentWorkspace(n, d))
        md = Basket.conditionalMomentsDirect(h, C, hm)
        @test all(isapprox.(m, md, rtol=1e-12))
    end
end

@testset "CollocationMomentBasket" begin
    #exact moments: single polynomial against Gauss-Hermite, three correlated assets against direct Wick sums via Monte Carlo-free identity
    p = Polynomials.Polynomial([0.1, 1.0, 0.3, 0.2, 0.05])
    m = Basket.basketMoments([p], [1.0], ones(1, 1))
    x, wq = FastGaussQuadrature.gausshermite(60)
    x .*= sqrt(2); wq ./= sqrt(pi)
    μ = sum(wq .* p.(x))
    @test isapprox(m[1], μ, rtol=1e-12)
    for k = 2:4
        @test isapprox(m[k], sum(wq .* (p.(x) .- μ) .^ k), rtol=1e-10)
    end
    #two assets: the fourth moment of g1(X1) + g2(X2) by a two-dimensional Gauss-Hermite rule
    g1 = Polynomials.Polynomial([1.0, 0.25, -0.02, 0.01]); g2 = Polynomials.Polynomial([1.0, 0.4, 0.05, 0.02])
    ρ = 0.6; w = [0.3, 0.7]
    m2 = Basket.basketMoments([g1, g2], w, [1.0 ρ; ρ 1.0])
    B = [w[1] * g1(x[a]) + w[2] * g2(ρ * x[a] + sqrt(1 - ρ^2) * x[b]) for a in eachindex(x), b in eachindex(x)]
    W = wq * wq'
    μ2 = sum(W .* B)
    @test isapprox(m2[1], μ2, rtol=1e-12)
    for k = 2:4
        @test isapprox(m2[k], sum(W .* (B .- μ2) .^ k), rtol=1e-9)
    end
    #factor collocation: exact for Bachelier marginals and for comonotone assets
    lin = [Polynomials.Polynomial([1.0, 0.2]), Polynomials.Polynomial([1.0, 0.35]), Polynomials.Polynomial([1.0, 0.1])]
    corr = [1.0 0.3 -0.2; 0.3 1.0 0.5; -0.2 0.5 1.0]
    wl = [0.2, 0.5, 0.3]
    σB = sqrt(sum(wl[i] * wl[j] * lin[i][1] * lin[j][1] * corr[i, j] for i = 1:3, j = 1:3))
    for K in (0.8, 1.0, 1.2)
        ref = Bachelier.bachelierFormula(true, K, 1.0, σB, 1.0, 1.0)
        @test isapprox(Basket.priceEuropean(CollocationMomentBasketPricer(), true, K, 1.0, lin, wl, corr), ref, atol=1e-12)
    end
    cm = ones(2, 2)
    for K in (0.9, 1.0, 1.1)
        ref = Collocation.priceEuropean(w[1] * g1 + w[2] * g2, true, K, w[1] + w[2], 1.0)
        @test isapprox(Basket.priceEuropean(CollocationMomentBasketPricer(), true, K, 1.0, [g1, g2], w, cm), ref, atol=1e-12)
    end
end

@testset "MixtureCollocationBasket" begin
    g1 = Polynomials.Polynomial([1.0, 0.25, -0.02, 0.01]); g2 = Polynomials.Polynomial([1.0, 0.4, 0.05, 0.02])
    w = [0.3, 0.7]; ρ = 0.4
    #one standard state: the Gaussian copula
    mix1 = LatentMixture([1.0], zeros(1, 2), ones(1, 2), [[1.0 ρ; ρ 1.0]])
    for K in (0.9, 1.0, 1.1)
        @test isapprox(Basket.priceEuropean(MixtureCollocationBasketPricer(), true, K, 1.0, [g1, g2], w, mix1),
            Basket.priceEuropean(CollocationMomentBasketPricer(), true, K, 1.0, [g1, g2], w, [1.0 ρ; ρ 1.0]), atol=1e-14)
    end
    #the latent collocation of a standard normal latent is the target itself
    @test isapprox(Polynomials.coeffs(Basket.latentCollocation(g1, mix1, 1; degree=3)), Polynomials.coeffs(g1), atol=1e-10)
    #two states: average of the state prices, and the marginal of the mixture matches the target prices
    mix2 = LatentMixture([0.3, 0.7], [-0.4 -0.2; 0.4/0.7*0.3 0.2/0.7*0.3], [1.3 0.8; 0.8 1.1], [[1.0 0.8; 0.8 1.0], [1.0 0.2; 0.2 1.0]])
    pr = MixtureCollocationBasketPricer(CollocationBasketPricer(nDirections=1))
    K = 1.05
    ref = sum(mix2.weights[m] * Basket.priceEuropean(CollocationBasketPricer(nDirections=1), true, K, 1.0,
        [Basket.nodeMarginal(g, mix2.shift[m, i], mix2.scale[m, i]) for (i, g) in enumerate((g1, g2))], w, mix2.correlation[m]) for m = 1:2)
    @test isapprox(Basket.priceEuropean(pr, true, K, 1.0, [g1, g2], w, mix2), ref, atol=1e-14)
    gl = Basket.latentCollocation(g1, mix2, 1; degree=9)
    for K in (0.8, 1.0, 1.2)
        @test isapprox(latentMarginalPrice(gl, mix2, 1, true, K), Collocation.priceEuropean(g1, true, K, 1.0, 1.0), atol=2e-4)
    end
    #several strikes at once: the same as one by one
    ks = [0.9, 1.0, 1.1]; cs = [false, true, true]
    for inner in (CollocationMomentBasketPricer(), CollocationMomentBasketPricer(shape=:cubic), CollocationBasketPricer(nDirections=1))
        p = MixtureCollocationBasketPricer(inner)
        @test isapprox(Basket.priceEuropean(p, cs, ks, 1.0, [g1, g2], w, mix2), [Basket.priceEuropean(p, c, K, 1.0, [g1, g2], w, mix2) for (c, K) in zip(cs, ks)], atol=1e-14)
    end
end
