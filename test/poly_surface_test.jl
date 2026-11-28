using AQFED, Test, AQFED.Collocation, AQFED.Black
isdefined(@__MODULE__, :loadKahaleSurface) || include("smile_data.jl")

@testset "PolynomialCollocation-calendar-condition" begin
    #g2 - g1 = x r - r': calendar arbitrage free iff r ≥ 0
    g1 = [0.9, 0.1, 0.02, 0.01]
    g1[1] += 1 - Collocation.gaussianMean(g1)
    for (r, ok) in (([0.001, 0.0, 0.002], true), ([-0.001, 0.0, 0.002], false))
        g2 = Collocation.polyAdd(g1, Collocation.calendarIncrement(r))
        @test Collocation.calendarPolynomial(g1, g2) ≈ r
        @test Collocation.isCalendarArbitrageFree(g1, g2) == ok
        @test (minimum(Collocation.otmPrice(g2, k) - Collocation.otmPrice(g1, k) for k in range(0.5, 1.5, length=201)) >= -1e-15) == ok
    end
end

@testset "PolynomialCollocationSurface-Kahale" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    pw = [Collocation.weightedPrices(true, s.strikes, s.vols[j, :], ones(length(s.strikes)), forwards[j], 1.0, s.expiries[j]) for j = 1:n]
    strikes = [s.strikes for j = 1:n]
    for deg in (3, 5)
        surf, _, _ = calibratePolynomialCollocationSurface(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=deg)
        errs = [Black.impliedVolatility(true, Collocation.priceEuropean(surf, true, k, j), forwards[j], k, s.expiries[j], 1.0) - s.vols[j, i] for j = 1:n for (i, k) in enumerate(s.strikes)]
        rmse = sqrt(sum(abs2, errs) / length(errs))
        println("Kahale polynomial collocation surface degree ", deg, " RMSE ", rmse)
        @test rmse < (deg == 3 ? 0.005 : 0.002)
        for j = 1:n-1
            @test Collocation.isCalendarArbitrageFree(surf.coeffs[j], surf.coeffs[j+1], tol=1e-12)
            #on prices, in forward moneyness
            @test minimum(Collocation.otmPrice(surf.coeffs[j+1], k) - Collocation.otmPrice(surf.coeffs[j], k) for k in exp.(range(-2.0, 1.0, length=301))) >= -1e-14
        end
        for g in surf.coeffs
            @test minimum(Collocation.horner(Collocation.polyDerivative(g), x) for x in -8:0.01:8) > 0
        end
    end
end

@testset "PolynomialCollocationSurfaceSDP-Kahale" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    pw = [Collocation.weightedPrices(true, s.strikes, s.vols[j, :], ones(length(s.strikes)), forwards[j], 1.0, s.expiries[j]) for j = 1:n]
    strikes = [s.strikes for j = 1:n]
    #minimum slope 0.2σ√T, σ the vol nearest the money
    ε = [0.2 * s.vols[j, argmin(abs.(log.(s.strikes ./ forwards[j])))] * sqrt(s.expiries[j]) for j = 1:n]
    for deg in (5, 7)
        surf, res = calibratePolynomialCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=deg, minSlope=ε)
        sLM, _, _ = calibratePolynomialCollocationSurface(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=deg, minSlope=ε)
        rmseOf(sf) = sqrt(sum(abs2, [Black.impliedVolatility(true, Collocation.priceEuropean(sf, true, k, j), forwards[j], k, s.expiries[j], 1.0) - s.vols[j, i] for j = 1:n for (i, k) in enumerate(s.strikes)]) / (n * length(s.strikes)))
        e, eLM = rmseOf(surf), rmseOf(sLM)
        println("Kahale polynomial collocation surface by SDP degree ", deg, " RMSE ", e, " (LM ", eLM, ") iterations ", res.iterations)
        @test e <= eLM * 1.01
        for j = 1:n-1
            @test Collocation.isCalendarArbitrageFree(surf.coeffs[j], surf.coeffs[j+1], tol=1e-12)
            @test minimum(Collocation.otmPrice(surf.coeffs[j+1], k) - Collocation.otmPrice(surf.coeffs[j], k) for k in exp.(range(-2.0, 1.0, length=301))) >= -1e-14
        end
        for (j, g) in enumerate(surf.coeffs)
            @test Collocation.gaussianMean(g) ≈ 1 atol = 1e-12
            @test minimum(Collocation.horner(Collocation.polyDerivative(g), x) for x in -8:0.01:8) >= ε[j] * (1 - 1e-8)
        end
    end
end

@testset "PolynomialCollocationSurfaceSDP-calendarWidth-Kahale" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    pw = [Collocation.weightedPrices(true, s.strikes, s.vols[j, :], ones(length(s.strikes)), forwards[j], 1.0, s.expiries[j]) for j = 1:n]
    strikes = [s.strikes for j = 1:n]
    ε = [0.2 * s.vols[j, argmin(abs.(log.(s.strikes ./ forwards[j])))] * sqrt(s.expiries[j]) for j = 1:n]
    rmseOf(sf) = sqrt(sum(abs2, [Black.impliedVolatility(true, Collocation.priceEuropean(sf, true, k, j), forwards[j], k, s.expiries[j], 1.0) - s.vols[j, i] for j = 1:n for (i, k) in enumerate(s.strikes)]) / (n * length(s.strikes)))
    surf0, _ = calibratePolynomialCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=7, minSlope=ε)
    w = 0.5
    surf, res = calibratePolynomialCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=7, minSlope=ε, calendarWidth=w)
    e0, e = rmseOf(surf0), rmseOf(surf)
    println("Kahale surface degree 7 with the calendar ratio bound w = ", w, ": RMSE ", e, " (without ", e0, ")")
    @test e <= 1.2 * e0
    T = Collocation.sdpCalendarMatrix(7)
    for j = 1:n-1
        @test Collocation.isCalendarArbitrageFree(surf.coeffs[j], surf.coeffs[j+1], tol=1e-12) #exact
        r = T * (surf.coeffs[j+1] .- surf.coeffs[j]) #g_{j+1} - g_j = x r - r'
        dr = Collocation.polyDerivative(r)
        xs = -8:0.01:8
        rmax = maximum(Collocation.horner(r, x) for x in xs)
        for sg in (1.0, -1.0) #r ± w r' ≥ 0 within the solver tolerance
            @test minimum(Collocation.horner(r, x) + sg * w * Collocation.horner(dr, x) for x in xs) >= -1e-6 * rmax
        end
    end
end

@testset "PolynomialCollocationSurface-positive-cutoff" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    pw = [Collocation.weightedPrices(true, s.strikes, s.vols[j, :], ones(length(s.strikes)), forwards[j], 1.0, s.expiries[j]) for j = 1:n]
    strikes = [s.strikes for j = 1:n]
    surf, _ = calibratePolynomialCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=7, minSlope=1e-6)
    ks = forwards[end] .* exp.(range(-6.0, 1.0, length=401))
    prev = nothing
    for j = 1:n
        g = surf.coeffs[j]
        x1, k1, atom = positiveCutoff(g)
        @test atom >= Collocation.negativeMass(g)
        @test k1 > 0 && k1 < minimum(s.strikes) / forwards[j] #the quotes are not affected
        f = forwards[j]
        for k in (0.5k1, 0.99k1, 1.01k1, 2k1, 1.0)
            c = priceEuropeanPositive(surf, true, k * f, j)
            p = priceEuropeanPositive(surf, false, k * f, j)
            @test c - p ≈ f - k * f atol = 1e-12 * f
            k > k1 && @test c ≈ Collocation.priceEuropean(surf, true, k * f, j) rtol = 1e-14
            k < k1 && @test p ≈ k * f * atom
        end
        #calendar order of the positive prices (same strikes, forwards normalized)
        c = [priceEuropeanPositive(surf, true, k * f / forwards[end], j) / f for k in ks]
        prev !== nothing && @test minimum(c .- prev) >= -1e-14
        prev = c
    end
end

@testset "TruncatedCollocationSurfaceSDP-Kahale" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n = length(s.expiries)
    pw = [Collocation.weightedPrices(true, s.strikes, s.vols[j, :], ones(length(s.strikes)), forwards[j], 1.0, s.expiries[j]) for j = 1:n]
    strikes = [s.strikes for j = 1:n]
    surf, res = calibrateTruncatedCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=7, xstar=(-3.0, -2.0), minSlope=1e-6)
    xs = surf.xstar
    rmse = sqrt(sum(abs2, [Black.impliedVolatility(true, Collocation.priceEuropean(surf, true, k, j), forwards[j], k, s.expiries[j], 1.0) - s.vols[j, i] for j = 1:n for (i, k) in enumerate(s.strikes)]) / (n * length(s.strikes)))
    println("Kahale truncated collocation surface degree 7 x* ", xs, " RMSE ", rmse, " iterations ", res.iterations)
    @test rmse < 0.0012
    total = Collocation.truncatedMoments(xs, 7)
    for (j, g) in enumerate(surf.coeffs)
        @test sum(g .* total) ≈ 1 atol = 1e-12 #mean
        @test Collocation.horner(g, xs) >= -1e-12 #positive asset
        @test Collocation.minOnHalfLine(Collocation.polyDerivative(g), xs) >= 1e-6 * (1 - 1e-6)
        f = forwards[j]
        for k in (0.2f, 0.9f, 1.3f) #put-call parity
            @test Collocation.priceEuropean(surf, true, k, j) - Collocation.priceEuropean(surf, false, k, j) ≈ f - k atol = 1e-12 * f
        end
        @test Collocation.priceEuropean(surf, false, 1e-8 * f, j) <= 1e-8 * f * 1e-6 #no mass at or below zero
    end
    for j = 1:n-1, k in exp.(range(-3.0, 1.0, length=201))
        @test Collocation.priceEuropean(surf, true, k * forwards[j+1], j + 1) / forwards[j+1] - Collocation.priceEuropean(surf, true, k * forwards[j], j) / forwards[j] >= -1e-14
    end    #slope-ratio bound on [x*, ∞): g' ± w g'' ≥ 0 within the solver tolerance, calendar order and floor exact
    w = 0.3
    surfw, _ = calibrateTruncatedCollocationSurfaceSDP(s.expiries, forwards, strikes, first.(pw), last.(pw); deg=7, xstar=-1.5, minSlope=1e-6, width=w)
    for g in surfw.coeffs
        dg = Collocation.polyDerivative(g); d2 = Collocation.polyDerivative(dg)
        @test Collocation.horner(g, -1.5) >= -1e-12
        @test all(abs(Collocation.horner(d2, x)) <= Collocation.horner(dg, x) / w * (1 + 1e-3) + 1e-7 for x in range(-1.5, 5.0, length=301))
    end
    for j = 1:n-1, k in exp.(range(-3.0, 1.0, length=201))
        @test Collocation.priceEuropean(surfw, true, k * forwards[j+1], j + 1) / forwards[j+1] - Collocation.priceEuropean(surfw, true, k * forwards[j], j) / forwards[j] >= -1e-14
    end
end
