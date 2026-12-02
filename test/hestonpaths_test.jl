using Statistics
using AQFED, Test
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel, DoubleHestonModel, DoubleHestonParams, HestonParams
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD

@testset "Observed Heston paths: discounted spot is a martingale" begin
    r, n = 0.03, 50_000
    times = [0.0, 0.5, 1.0]
    m = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, r, 0.0)
    for meth in (MC.FullTruncation(), MC.QE(), MC.IVI(), MC.DVSS2X(), MC.Alfonsi2())
        nd = MC.ndims(m, [0.5, 1.0], 1 / 200; method=meth)
        P = MC.observedPaths(AbstractRNGSeq(Chacha8SIMD(), nd), m, 100.0, times, 1 / 200, 0, n; method=meth)
        @test all(P[:, 1] .== 100.0)
        # E[S_1] = 100 exp(r) for the undiscounted forward with zero dividend
        @test abs(mean(P[:, 3]) - 100 * exp(r)) < 4 * std(P[:, 3]) / sqrt(n)
    end
end

@testset "Double Heston: full truncation and DVSS2X spots match the forward" begin
    r, n = 0.03, 50_000
    h1 = HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    h2 = HestonParams(0.02, 0.8, 0.03, -0.3, 0.3)
    dm = DoubleHestonModel(DoubleHestonParams(h1, h2), r, 0.0)
    pay = MC.VanillaOption(true, 0.0, MC.BulletCashFlow(1.0, 1.0, false, 0.0), 0.0)
    nd = MC.ndims(dm, [1.0], 1 / 200)
    for f in (MC.simulateFullTruncation, MC.simulateDVSS2X)
        mu, se = f(AbstractRNGSeq(Chacha8SIMD(), nd), dm, 100.0, pay, 0, n, 1 / 200)
        # mu is the discounted expectation of S_1 with the payoff max(S, 0)
        @test abs(mu * exp(r) - 100 * exp(r)) < 4 * se * exp(r)
    end
    P = MC.observedPaths(AbstractRNGSeq(Chacha8SIMD(), nd), dm, 100.0, [0.0, 1.0], 1 / 200, 0, n)
    @test abs(mean(P[:, 2]) - 100 * exp(r)) < 4 * std(P[:, 2]) / sqrt(n)
end
