using AQFED, Test
import AQFED.TermStructure: ConstantVarianceCurve, InterpolatedVarianceCurve, variance
import AQFED.Rough: RoughHestonParams, PadeCharFunc
import CharFuncPricing: makeCosCharFuncPricer, priceEuropean

@testset "VarianceCurve" begin
    @test variance(ConstantVarianceCurve(0.04), 3.0) == ConstantVarianceCurve(0.04)(0.0) == 0.04
    times, variances = [0.0, 0.5, 1.0, 2.0], [0.04, 0.09, 0.05, 0.06]
    c = InterpolatedVarianceCurve(times, variances)
    @test c.(times) ≈ variances
    @test c(-1.0) == c(0.0) && c(5.0) == c(2.0) #constant outside of the times
    @test all(t -> minimum(variances) - 1e-15 <= c(t) <= maximum(variances) + 1e-15, 0:0.01:2)
    @test all(diff(c.(0:0.01:0.5)) .>= 0) && all(diff(c.(0.5:0.01:1)) .<= 0)
    @test variance(c, big"0.5") ≈ 0.09
end

@testset "VarianceCurve in rough Heston" begin
    price(curve) = priceEuropean(makeCosCharFuncPricer(PadeCharFunc(RoughHestonParams(0.1, -0.65, 0.3, curve)), 1.0, 128, -3.0, 3.0), false, 0.95, 1.0, 1.0, 1.0)
    ref = price(t -> 0.04)
    @test price(ConstantVarianceCurve(0.04)) == ref
    @test price(InterpolatedVarianceCurve([0.0, 0.5, 2.0], fill(0.04, 3))) ≈ ref
    @test price(InterpolatedVarianceCurve([0.0, 0.5, 2.0], [0.04, 0.05, 0.06])) > ref
end
