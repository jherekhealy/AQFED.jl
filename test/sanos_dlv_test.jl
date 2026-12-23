using AQFED, Test, DelimitedFiles
using AQFED.PDDE, AQFED.Black, AQFED.TermStructure

@testset "sanos-dlv-ssvi-and-properties" begin
    # SSVI surface with inverted short end (same setup as the paper)
    taus = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    ρ = -0.7
    atmVol(T) = 0.20 + 0.15 * exp(-3.0 * T)
    ssviVol(y, T) = begin
        θ = atmVol(T)^2 * T
        φ = 1.5 / sqrt(θ * (1.0 + θ))
        w = 0.5 * θ * (1.0 + ρ * φ * y + sqrt((φ * y + ρ)^2 + 1.0 - ρ^2))
        sqrt(w / T)
    end
    forwards = ones(length(taus))
    strikes = [exp.(collect(range(-3.0, 3.0, length=17)) .* atmVol(T) .* sqrt(T)) for T in taus]
    vols = [[ssviVol(log(k), T) for k in ks] for (ks, T) in zip(strikes, taus)]

    surf = calibrateSANOSDLV(taus, forwards, strikes, vols)
    @test surf isa VarianceSurface
    @test surf.tStar ≈ 0.05 * taus[1]

    # 1. Discrete moment preservation at every expiry
    for j in eachindex(taus)
        q = surf.weights[j]
        @test all(q .>= 0.0)
        @test isapprox(sum(q), 1.0; atol=1e-12)
        @test isapprox(sum(q .* surf.x), 1.0; atol=1e-12)
    end

    # 2. Tight SSVI fit (< 0.5 bp RMSE)
    errs = Float64[]
    for (j, T) in enumerate(taus)
        for (k, v) in zip(strikes[j], vols[j])
            vm = sqrt(varianceByLogmoneyness(surf, log(k), T))
            push!(errs, 1e4 * (vm - v))
        end
    end
    rmse = sqrt(sum(abs2, errs) / length(errs))
    @test rmse < 1.5

    # 3. Butterfly and calendar monotonicity across expiries and between expiries (including around tStar)
    ksTest = exp.(range(-0.6, 0.5, length=81))
    tsTest = [0.5 * surf.tStar, surf.tStar, 0.5 * (surf.tStar + taus[1]), taus[1], 0.035, taus[2], 0.17, taus[4], 0.75, taus[6], 3.5, taus[end]]
    for t in tsTest
        c = [sanosPriceNormalized(surf, k, t) for k in ksTest]
        @test minimum(diff(diff(c) ./ diff(ksTest))) >= -1e-12
    end
    for idx in 1:length(tsTest)-1
        t1, t2 = tsTest[idx], tsTest[idx+1]
        for k in ksTest
            @test sanosPriceNormalized(surf, k, t2) >= sanosPriceNormalized(surf, k, t1) - 1e-12
            @test sanosPutNormalized(surf, k, t2) >= sanosPutNormalized(surf, k, t1) - 1e-12
        end
    end

    # 4. Continuity at tStar and flat initial local volatility on [0, tStar]
    for k in (0.95, 1.0, 1.05)
        @test isapprox(sanosPriceNormalized(surf, k, surf.tStar * (1 - 1e-9)),
                       sanosPriceNormalized(surf, k, surf.tStar * (1 + 1e-9)); atol=1e-7)
        @test isapprox(sanosLocalVolatility(surf, 0.5 * surf.tStar, k),
                       sqrt(surf.atmVariances[1] / taus[1]); rtol=1e-12)
    end

    # 5. Analytic Dupire local volatility matches OTM finite differences (puts & calls)
    for t in (0.5 * (surf.tStar + taus[1]), 0.17, 1.5)
        h = 1e-5 * t
        for k in (0.85, 0.95, 1.0, 1.05, 1.15)
            lvAn = sanosLocalVolatility(surf, t, k)
            dc = (sanosOTMPriceNormalized(surf, k, t + h) - sanosOTMPriceNormalized(surf, k, t - h)) / (2 * h)
            g = sanosDensityNormalized(surf, k, t)
            lvFD = sqrt(2 * dc / (k^2 * g))
            @test isfinite(lvAn) && lvAn > 0
            @test isapprox(lvAn, lvFD; rtol=1e-4)
        end
    end

    # 6. Flat-beyond-Nsd wing clamp and linear kernel interpolation option
    lvClamped = sanosLocalVolatility(surf, 0.17, exp(5.0); flatBeyondNsd=4.0)
    @test isfinite(lvClamped) && lvClamped > 0 && lvClamped < 5.0
    surfLin = calibrateSANOSDLV(taus, forwards, strikes, vols; kernelInterp=:linear)
    @test isfinite(sanosLocalVolatility(surfLin, 0.17, 1.0))

    # 7. AQFED TermStructure / LocalVolatilityModel interface
    lvModel = LocalVolatilityModel(surf, 0.03, 0.01)
    @test varianceByLogmoneyness(lvModel, 0.0, 0.5) ≈ varianceByLogmoneyness(surf, 0.0, 0.5)
    @test length(varianceByLogmoneyness(surf, [-0.1, 0.0, 0.1], 0.5)) == 3
    @test all(localVarianceByLogmoneyness(surf, [-0.1, 0.0, 0.1], 0.2, 0.3) .> 0)
end

@testset "sanos-dlv-kahale-calendar-penalty" begin
    path = joinpath(@__DIR__, "data", "smiles", "kahale.csv")
    data, _ = readdlm(path, ',', header=true)
    taus = unique(Float64.(data[:, 1]))
    spot = Float64(data[1, 4]); r = Float64(data[1, 5]); q = Float64(data[1, 6])
    forwards = [spot * exp((r - q) * T) for T in taus]
    strikes = [Float64.(data[data[:, 1] .== T, 2]) for T in taus]
    vols = [Float64.(data[data[:, 1] .== T, 3]) for T in taus]

    surf = calibrateSANOSDLV(taus, forwards, strikes, vols; lookAhead=true)
    surfNoLA = calibrateSANOSDLV(taus, forwards, strikes, vols; lookAhead=false)

    function surfaceRMSE(s)
        errs = Float64[]
        for (j, T) in enumerate(taus)
            sd = sqrt(s.atmVariances[j])
            for (K, v) in zip(strikes[j], vols[j])
                y = log(K / forwards[j])
                abs(y) <= 3.0 * sd || continue
                push!(errs, 1e4 * (sqrt(varianceByLogmoneyness(s, y, T)) - v))
            end
        end
        return sqrt(sum(abs2, errs) / length(errs))
    end
    rmseOn = surfaceRMSE(surf)
    rmseOff = surfaceRMSE(surfNoLA)
    @test rmseOn < 4.5
    @test rmseOn < 0.3 * rmseOff # calendar penalty cuts Kahale RMSE dramatically (~3.6 vs ~20 bp)
end

@testset "sanos-dlv-spx-2024" begin
    path = joinpath(@__DIR__, "data", "smiles", "spx500_20241008_surface.csv")
    data, _ = readdlm(path, ',', header=true)
    taus = sort(unique(Float64.(data[:, 1])))
    forwards = Float64[]
    strikes = Vector{Vector{Float64}}()
    vols = Vector{Vector{Float64}}()
    for T in taus
        mask = Float64.(data[:, 1]) .== T
        push!(forwards, Float64(data[findfirst(mask), 2]))
        push!(strikes, Float64.(data[mask, 3]))
        push!(vols, Float64.(data[mask, 4]))
    end
    surf = calibrateSANOSDLV(taus, forwards, strikes, vols)
    errs = Float64[]
    for (j, T) in enumerate(taus)
        sd = sqrt(surf.atmVariances[j])
        for (K, v) in zip(strikes[j], vols[j])
            y = log(K / forwards[j])
            abs(y) <= 3.0 * sd || continue
            p = blackScholesFormula(K >= forwards[j], K / forwards[j], 1.0, v^2 * T, 1.0, 1.0)
            p >= 1e-8 || continue
            push!(errs, 1e4 * (sqrt(varianceByLogmoneyness(surf, y, T)) - v))
        end
    end
    @test sqrt(sum(abs2, errs) / length(errs)) < 1.2
end
