using AQFED, Test
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: SVISection, VarianceSurfaceBySection, LocalVolatilityModel, ConstantBlackModel
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
import AQFED.Black: black

flatModel(σ, r, q, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]), r, q)

@testset "BasketLocalVolatility flat surfaces" begin
    σ, r, q, spot, T, n = 0.25, 0.03, 0.01, 100.0, 1.0, 1 << 16
    # one asset: the basket call is the vanilla call, equal to the Black value
    model = flatModel(σ, r, q, spot)
    payoff = MC.VanillaBasketOption(true, 100.0, [1.0], MC.BulletCashFlow(T, T, false, 0.0), 0.0)
    nd = MC.ndims([model], MC.specificTimes(payoff), 1.0 / 52)
    rng = AbstractRNGSeq(Chacha8SIMD(), nd)
    price, stderr = MC.simulateBasketLV(rng, [model], [spot], ones(1, 1), payoff, 0, n, 1.0 / 52)
    F = spot * exp((r - q) * T)
    exact = exp(-r * T) * black(F, 100.0, σ, T, 1)
    @test abs(price - exact) < 4 * stderr + 0.01

    # two assets with correlation: the basket matches the constant volatility multi-asset Monte Carlo
    vols = [0.2, 0.3]
    corr = [1.0 0.4; 0.4 1.0]
    models = [flatModel(vols[1], r, q, spot), flatModel(vols[2], r, q, 90.0)]
    payoff2 = MC.VanillaBasketOption(true, 95.0, [0.5, 0.5], MC.BulletCashFlow(T, T, false, 0.0), 0.0)
    nd2 = MC.ndims(models, MC.specificTimes(payoff2), 1.0 / 52)
    lv, lvErr = MC.simulateBasketLV(AbstractRNGSeq(Chacha8SIMD(), nd2), models, [spot, 90.0], corr, payoff2, 0, n, 1.0 / 52)
    ref = MC.simulate(AbstractRNGSeq(Chacha8SIMD(), 2), [ConstantBlackModel(vols[1], r, q), ConstantBlackModel(vols[2], r, q)],
        [spot, 90.0], corr, payoff2, n)
    @test abs(lv - ref) < 4 * lvErr + 0.05
end
