using AQFED, Test, AQFED.Collocation, AQFED.VolatilityModels, AQFED.Black
isdefined(@__MODULE__, :loadKahaleSurface) || include("smile_data.jl")

@testset "LogSplineSurface-Kahale" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    strikes = [s.strikes for j = 1:n]
    vols = [s.vols[j, :] for j = 1:n]
    surf, stages, _ = calibrateLogSplineSurface(s.expiries, forwards, strikes, vols)
    @test length(surf.z) == 31
    errs = [Black.impliedVolatility(true, VolatilityModels.priceEuropean(surf, true, k, j), forwards[j], k, s.expiries[j], 1.0) - s.vols[j, i] for j = 1:n for (i, k) in enumerate(s.strikes)]
    rmse = sqrt(sum(abs2, errs) / length(errs))
    println("Kahale log-spline surface RMSE ", rmse)
    @test rmse < 0.0012
    LSM = Collocation.LogSplineModel
    #star order at the knots, and no calendar arbitrage in between the expiries
    for j = 2:n
        @test all(surf.slices[j].s .>= surf.slices[j-1].s)
    end
    #monotone tails: slopes non-decreasing outwards from the first knot beyond the quotes
    sig = [vols[j][argmin(abs.(log.(strikes[j] ./ forwards[j])))] * sqrt(s.expiries[j]) for j = 1:n]
    for j = 1:n
        y = log.(strikes[j] ./ forwards[j])
        kl, kr = LSM.tailKnots(surf.z, ((y[1] + sig[j]^2 / 2) / sig[j], (y[end] + sig[j]^2 / 2) / sig[j]))
        sj = surf.slices[j].s
        @test all(sj[k+1] >= sj[k] - 1e-9 for k = kr:length(sj)-1)
        @test all(sj[k-1] >= sj[k] - 1e-9 for k = 2:kl)
    end
    ks = exp.(range(-2.0, 1.5, length=201))
    ts = range(s.expiries[1] / 4, 1.2 * s.expiries[end], length=100)
    for i = 1:length(ts)-1
        a, b = VolatilityModels.sliceAt(surf, ts[i]), VolatilityModels.sliceAt(surf, ts[i+1])
        @test minimum(LSM.otmPrice(b, k) - LSM.otmPrice(a, k) for k in ks) >= -1e-12
    end
    #put-call parity and the density
    k = 1.1 * forwards[3]
    @test VolatilityModels.priceEuropean(surf, true, k, 3) - VolatilityModels.priceEuropean(surf, false, k, 3) ≈ forwards[3] - k atol = 1e-10
    @test sum(LSM.density(surf.slices[3], x) * 1e-3 for x in 1e-3:1e-3:6) ≈ 1 atol = 1e-3
end
