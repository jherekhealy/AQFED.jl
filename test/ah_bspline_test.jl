using AQFED, Test
using AQFED.PDDE, AQFED.Black

@testset "ah-bspline-c3-weights" begin
	#the C3 coefficient is a positive combination of its two neighbours, of weights summing to at least one, also when the
	#at-the-money price is far too small for the knots (the guard: weights summing to two instead of exploding)
	knots = sort(vcat(exp.(range(-0.12, 0.11, length=11)), 1.0, 1.0))
	kc, D = PDDE.ahC3Data(knots)
	for cAtm in (0.02, 1e-4)
		coef = fill(0.2, length(knots) - 1); coef[kc-1] = 0.3; coef[kc+1] = 0.25
		PDDE.ahApplyC3!(coef, kc, D, cAtm)
		@test coef[kc] >= 0.25
		@test isfinite(coef[kc])
	end
end

@testset "ah-bspline-p1-c3-floor" begin
	#linear finite elements on a grid far too coarse for the first expiry (51 points, h about 1.5 standard deviations): the
	#neighbours of the C3 coefficient cover no grid point, and must still carry the M-matrix floor of the forward, so that
	#the C3 coefficient meets it and the prices stay convex and increasing in time
	tt = [29 / 365, 0.25]
	vol(y, T) = 0.11 - 0.35 * y / sqrt(T / 0.25) + 0.6 * y^2
	ks = [exp.(collect(range(-3.5, 3.5, length=41)) .* 0.11 .* sqrt(T)) for T in tt]
	cs = [[blackScholesFormula(true, k, 1.0, vol(log(k), T)^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	s = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(41), ones(41)]; useVol=true, grid=:uniform, gridSize=51,
		size=12, smoothWings=true, knotExtension=0.1, scheme=:p1)
	kc, _ = PDDE.ahC3Data(s.knots[1])
	j = findfirst(==(1.0), s.z)
	floorAtm = (s.z[j+1] - s.z[j]) / sqrt(3tt[1])
	@test all(s.coeffs[1][kc-1:kc+1] .>= floorAtm)
	xs = exp.(range(-0.5, 0.4, length=601))
	for T in tt
		c = [PDDE.priceNormalized(s, x, T) for x in xs]
		@test minimum(diff(diff(c) ./ diff(xs))) >= -1e-12
	end
	@test minimum(PDDE.priceNormalized(s, x, tt[2]) - PDDE.priceNormalized(s, x, tt[1]) for x in xs) >= -1e-12
end

@testset "ah-bspline-p1-sqp-pointwise-floor" begin
	#optimizer="SQP": Gauss-Newton steps as quadratic programs (Goldfarb-Idnani), the M-matrix floor of the linear finite
	#elements imposed at the grid points (including the C3 coefficient) rather than on each coefficient: on the coarse grid
	#of the previous test, the floor holds at every grid point, the prices stay free of arbitrage, and the fit is no worse
	tt = [29 / 365, 0.25]
	vol(y, T) = 0.11 - 0.35 * y / sqrt(T / 0.25) + 0.6 * y^2
	ks = [exp.(collect(range(-3.5, 3.5, length=41)) .* 0.11 .* sqrt(T)) for T in tt]
	cs = [[blackScholesFormula(true, k, 1.0, vol(log(k), T)^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	cal(opt) = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(41), ones(41)]; useVol=true, grid=:uniform, gridSize=51,
		size=12, smoothWings=true, knotExtension=0.1, scheme=:p1, optimizer=opt)
	s, sLM = cal("SQP"), cal("LM-ALG")
	for i in eachindex(tt)
		dt = tt[i] - (i == 1 ? 0.0 : tt[i-1])
		σ = PDDE.ahBasisMatrix(s.knots[i], s.z) * s.coeffs[i]
		f = [(s.z[j+1] - s.z[j]) / (s.z[j] * sqrt(3dt)) for j in 2:length(s.z)-1]
		@test all(σ[2:end-1] .>= f .- 1e-10)
	end
	xs = exp.(range(-0.5, 0.4, length=601))
	for T in tt
		c = [PDDE.priceNormalized(s, x, T) for x in xs]
		@test minimum(diff(diff(c) ./ diff(xs))) >= -1e-12
	end
	@test minimum(PDDE.priceNormalized(s, x, tt[2]) - PDDE.priceNormalized(s, x, tt[1]) for x in xs) >= -1e-12
	err(m) = sqrt(sum(abs2, [sqrt(PDDE.varianceByLogmoneyness(m, log(k), T)) - vol(log(k), T) for (i, T) in enumerate(tt) for k in ks[i]]))
	@test err(s) <= err(sLM) * (1 + 1e-6)
end
