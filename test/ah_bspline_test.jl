import Random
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

@testset "ah-bspline-kernel-calendar-and-extrapolation" begin
	#a narrow grid which absorbs several percent of the mass: with the absorbed masses spread by the same kernel, the calendar
	#spreads of the kernel prices are non-negative at every strike, inside and beyond the grid, whatever the local volatility
	for z in (exp.(0.015 .* (-30:30)), exp.(0.05 .* sinh.(0.1 .* (-30:30))))
		σ = [0.3 + 0.2 * sin(5log(x)) for x in z]
		P = [x == 1 ? 1.0 : 0.0 for x in z]
		maps = [PDDE.ahKernelMap(z, P)]
		for dt in (0.1, 0.2, 0.4)
			P = PDDE.ahAdjointStep(z, P, σ, dt); push!(maps, PDDE.ahKernelMap(z, P))
		end
		@test P[1] + P[end] > 0.02
		ks = exp.(range(log(z[1]) - 0.1, log(z[end]) + 0.1, length=1501))
		for i = 2:4
			@test minimum(PDDE.ahKernelPrice(maps[i], k) - PDDE.ahKernelPrice(maps[i-1], k) for k in ks) >= -1e-14
		end
		#put-call parity, inside and beyond the grid
		@test maximum(abs(PDDE.ahKernelPrice(maps[4], k) - PDDE.ahKernelPut(maps[4], k) - (1 - k)) for k in ks) < 1e-13
	end
	#the finite differences beyond the last expiry: continuous, increasing and convex prices
	tt = [0.1, 0.5]
	vol(y, T) = 0.2 - 0.1 * y / sqrt(T) * 0.3 + 0.1 * y^2
	ks = [exp.(collect(range(-2.5, 2.5, length=15)) .* 0.2 .* sqrt(T)) for T in tt]
	cs = [[blackScholesFormula(true, k, 1.0, vol(log(k), T)^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	#asymmetric bounds: the forward is a point of a regular grid
	for grid in (:uniform, :sinh)
		s = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(15), ones(15)]; useVol=true, grid=grid, gridSize=401, L=0.2, U=4.0,
			size=8, smoothWings=true, knotExtension=0.1, priceMap=:kernel, scheme=:adjoint)
		@test length(s.z) == 401 && 1.0 in s.z
		h = grid == :uniform ? diff(log.(s.z)) : diff(asinh.(log.(s.z) ./ (vol(0.0, 0.1) * sqrt(0.1))))
		@test maximum(h) / minimum(h) < 1.01
		xs = exp.(range(-1.0, 1.0, length=401))
		c = [[PDDE.priceNormalized(s, x, T) for x in xs] for T in (0.5, 0.5 + 1e-9, 1.0, 3.0)]
		@test maximum(abs.(c[2] .- c[1])) < 1e-8
		@test minimum(c[3] .- c[2]) > 0 && minimum(c[4] .- c[3]) > 0
		@test all(minimum(diff(diff(ci) ./ diff(xs))) >= -1e-12 for ci in c)
	end
end

@testset "ah-bspline-p1-state" begin
	#the density kept by the step is the solution of the mass matrix
	z = exp.(range(-1.0, 1.0, length=201)); z[101] = 1.0
	st = PDDE.ahP1Step(z, [j == 101 ? 1.0 : 0.0 for j = 1:201], fill(0.2, 201), 0.25)
	@test maximum(abs.(PDDE.ahP1Density(z, collect(st)) .- PDDE.ahP1Density(z, st))) < 1e-11
end

@testset "ah-bspline-log-penalty" begin
	#many knots on noisy quotes: the penalty on the second differences of ln σ smooths the coefficients, for a small loss of fit
	T = 0.25; y = collect(range(-0.3, 0.25, length=41)); v = [0.2 - 0.2x + 0.4x^2 + 0.002 * (-1)^i for (i, x) in enumerate(y)]
	c = [blackScholesFormula(true, exp(x), 1.0, q^2 * T, 1.0, 1.0) for (x, q) in zip(y, v)]
	cal(λ) = PDDE.calibrateBSplineAHSurface([T], [1.0], [exp.(y)], [c], [ones(41)]; useVol=true, grid=:sinh, gridSize=401, size=20,
		smoothWings=true, knotExtension=0.1, priceMap=:kernel, scheme=:adjoint, penaltyStrike=λ, penaltyKind=:log)
	rough(s) = sum(abs, diff(diff(log.(s.coeffs[1]))))
	err(s) = sqrt(sum(abs2, [sqrt(PDDE.varianceByLogmoneyness(s, x, T)) - q for (x, q) in zip(y, v)]) / 41)
	a, b = cal(0.0), cal(0.03)
	@test rough(b) < rough(a) / 2
	@test err(a) <= err(b) < 0.0025
end

@testset "ah-bspline-substeps" begin
	#N equal implicit steps per interval: no arbitrage at any time, the Dupire local volatility tends to the spline of the step, and
	#its closed form σᵢ² Q/P agrees with the difference of the prices of one more sub-step
	tt = [0.1, 0.4]; y = collect(range(-0.4, 0.3, length = 21)); smile(y) = 0.2 - 0.15y + 0.3y^2
	ks = [exp.(sqrt(T) .* y) for T in tt]
	cs = [[AQFED.Black.blackScholesFormula(true, k, 1.0, smile(log(k) / sqrt(T))^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	gap = Float64[]
	for N in (1, 2, 4, 8)
		s = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(21), ones(21)]; useVol = true, grid = :sinh, gridSize = 401, size = 12,
			smoothWings = true, knotExtension = 0.1, wingFloor = 0.5, wingFloorKind = :min, priceMap = :kernel, substeps = N)
		@test s.substeps == N
		xs = exp.(range(-1.0, 1.0, length = 201)); prev = fill(-Inf, 201)
		for t in (0.02, 0.05, 0.1, 0.1001, 0.2, 0.3, 0.4, 0.6, 2.0)
			d = PDDE.kernelMapAt(s, t); c = [x < 1 ? PDDE.ahKernelPut(d, x) : PDDE.ahKernelPrice(d, x) for x in xs]
			@test all(c .>= prev .- 1e-15) && all(PDDE.ahKernelDensityAt(d, x) >= 0 for x in xs)
			prev = c
		end
		lv = PDDE.dupireLocalVolatilityAt(s, 0.4 - 1e-12); xq = ks[2][3:end-2]
		push!(gap, maximum(abs(lv(x) - PDDE.localVolatility(s, x, 0.4)) for x in xq))
		σ = PDDE.ahBasisMatrix(s.knots[2], s.z) * s.coeffs[2]; Q = PDDE.ahAdjointStep(s.z, s.masses[2], σ, 0.3 / N)
		dc = (PDDE.ahMassPrices(s.z, Q) .- PDDE.ahMassPrices(s.z, s.masses[2])) ./ (0.3 / N)
		for k in findall(z -> 0.8 < z < 1.2, s.z)
			f = 2s.masses[2][k] / (s.z[k+1] - s.z[k-1])
			@test lv(s.z[k])^2 ≈ 2dc[k] / (s.z[k]^2 * f) rtol = 1e-6
		end
	end
	@test all(gap[2:end] ./ gap[1:end-1] .< 0.65)
	@test_throws ArgumentError PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(21), ones(21)]; scheme = :p1, priceMap = :density, substeps = 2)
end

@testset "ah-bspline-sinh-kernels" begin
	#the widths of the kernels are sinh(δ) √(β² + y²) at all the points of a sinh grid, and where the sufficient condition holds the
	#kernel prices are convex in the grid point at every strike
	for (δ, β, n) in ((0.12, 0.05, 40), (0.03, 0.05, 160), (0.05, 0.3, 60))
		z = exp.(β .* sinh.(δ .* (-n:n))); Z = maximum(log.(z)); g = PDDE.ahKernelGeometry(z, 2)
		@test PDDE.ahSinhKernelMargin(δ, β, Z) < 1
		@test maximum(abs.(g.h ./ (sinh(δ) .* sqrt.(β^2 .+ log.(z) .^ 2)) .- 1)) < 1e-10
		Ψ(j, K) = PDDE.ahKernelPrice(PDDE.ahKernelMap(z, [Float64(i == j) for i in eachindex(z)]; geometry = g), K)
		for k in (2, n ÷ 2, n + 1, 3n ÷ 2, 2n), u in range(-1.6, 1.6, length = 23)
			K = z[k] * exp(u * g.h[k])
			D = (Ψ(k + 1, K) - Ψ(k, K)) / (z[k+1] - z[k]) - (Ψ(k, K) - Ψ(k - 1, K)) / (z[k] - z[k-1])
			@test D >= -1e-10
		end
	end
end

@testset "ah-bspline-strike-kernels" begin
	#B-splines in the strike: means at the grid points, prices consistent with the density, no more oscillations than the coefficients, and
	#prices convex in the grid point at every strike (no calendar spread arbitrage), on coarse and fine grids and on irregular knots
	extrema_(l) = (k = 0; s = 0.0; for d in diff(l); abs(d) < 1e-13 && continue; s != 0 && sign(d) != s && (k += 1); s = sign(d); end; k)
	for (β, ε, n) in ((0.05, 0.4, 12), (0.05, 0.1, 50), (0.3, 0.05, 60), (Inf, 0.2, 12), (Inf, 0.01, 200), (0.0, 0.1, 15))
		m = 2n + 1; X(η) = β == 0 ? exp(ε * (η - n - 1) + 0.03 * sin(2.0 * (η - n - 1))) : exp(isinf(β) ? ε * (η - n - 1) : β * sinh(ε * (η - n - 1)))
		g = PDDE.StrikeKernels([X(j - 1.5) for j in 1:m+3], n + 1); x = g.x; s = g.s
		@test x[n+1] == 1 && issorted(s) && issorted(x)
		unit(j) = PDDE.StrikeKernelMap(g, [Float64(i == j) for i in 1:m])
		for j in (2, n, n + 1, 2n)
			@test PDDE.ahKernelPrice(unit(j), s[1] / 2) ≈ x[j] - s[1] / 2 rtol = 1e-12
			@test PDDE.strikePartial(g, j, s[j], true) ≈ x[j] - s[j] rtol = 1e-9
			@test PDDE.strikePartial(g, j, s[j+3], false) ≈ s[j+3] - x[j] rtol = 1e-9
		end
		P = [exp(-(j - n - 1)^2 / (2 * (n / 4)^2)) * (1 + 0.3 * sin(j)) for j in 1:m]; P ./= sum(P); d = PDDE.StrikeKernelMap(g, P); mean = sum(P .* x)
		at(u) = (i = clamp(floor(Int, u), 1, m + 2); s[i] + (u - i) * (s[i+1] - s[i]))
		c = [3P[j] / (s[j+3] - s[j]) for j in 1:m]
		@test extrema_([PDDE.ahKernelDensityAt(d, at(u)) for u in range(1.0, m + 3.0, length = 4001)]) <= extrema_(vcat(0.0, c, 0.0))
		for u in (n - 2.3, n + 1.2, n + 2.0, n + 5.7)
			K = at(u); C = PDDE.ahKernelPrice(d, K)
			@test C - PDDE.ahKernelPut(d, K) ≈ mean - K atol = 1e-13
			h = 1e-3 * (at(u + 0.5) - at(u - 0.5))
			@test (PDDE.ahKernelPrice(d, K + h) - 2C + PDDE.ahKernelPrice(d, K - h)) / h^2 ≈ PDDE.ahKernelDensityAt(d, K) rtol = 1e-3
		end
		for j in (2, n ÷ 2 + 1, n, n + 1, n + 2, 3n ÷ 2, 2n), u in range(-1.1, 4.1, length = 27)
			K = at(clamp(j + u, 1.0, m + 2.999)); Ψ(i) = PDDE.ahKernelPrice(unit(i), K)
			@test (Ψ(j + 1) - Ψ(j)) / (x[j+1] - x[j]) - (Ψ(j) - Ψ(j - 1)) / (x[j] - x[j-1]) >= -1e-11
		end
		for k in (0.97, 1.0, 1.02), j in (n - 1, n, n + 1, n + 2)
			@test PDDE.ahUnitPrice(g, x, j, k) ≈ (k >= 1 ? PDDE.ahKernelPrice(unit(j), k) : PDDE.ahKernelPut(unit(j), k)) atol = 1e-14
		end
	end
end

@testset "ah-bspline-direct-jacobian" begin
	#the derivatives of the step in closed form give the same calibration as the automatic differentiation, with the C3 condition of the first
	#expiry, for both schemes, with and without a penalty
	tt = [0.1, 0.4]; y = collect(range(-0.4, 0.3, length = 21)); smile(y) = 0.2 - 0.15y + 0.3y^2
	ks = [exp.(sqrt(T) .* y) for T in tt]
	cs = [[blackScholesFormula(true, k, 1.0, smile(log(k) / sqrt(T))^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	for (scheme, map, n) in ((:adjoint, :bspline, 201), (:adjoint, :kernel, 201), (:p1, :density, 401)), λ in (0.0, 0.01)
		cal(j) = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(21), ones(21)]; useVol = true, grid = :sinh, gridSize = n, size = 12,
			smoothWings = true, knotExtension = 0.1, scheme = scheme, priceMap = map, penaltyStrike = λ, penaltyKind = :log, jacobian = j)
		a, b = cal(:direct), cal(:auto)
		for i in 1:2, k in ks[i]
			@test PDDE.priceNormalized(a, k, tt[i]) ≈ PDDE.priceNormalized(b, k, tt[i]) atol = 1e-8
		end
		@test maximum(maximum(abs.(p .- q)) for (p, q) in zip(a.coeffs, b.coeffs)) < 1e-4
	end
end

@testset "ah-bspline-curvature-penalty" begin
	#the noise of the quotes: none for a cubic, the standard deviation of independent errors
	ys = [collect(range(-0.5, 0.4, length = n)) for n in (40, 400)]; f(y) = 0.2 - 0.1y + 0.3y^2 - 0.2y^3
	@test PDDE.quoteNoise(ys, [f.(y) for y in ys]) < 1e-14
	rng = Random.MersenneTwister(1); @test PDDE.quoteNoise(ys, [f.(y) .+ 1e-3 .* randn(rng, length(y)) for y in ys]) ≈ 1e-3 rtol = 0.15
	@test PDDE.quoteNoise([[-0.1, 0.0, 0.1]], [[0.2, 0.2, 0.2]]) == 0
	#the penalty on the curvature: the same fit whatever the number of knots, direct derivatives, one weight per expiry, knots by spacing
	tt = [0.1, 0.4]; y = collect(range(-0.4, 0.3, length = 41)); smile(y) = 0.2 - 0.15y + 0.3y^2 + 0.002sin(40y)
	ks = [exp.(sqrt(T) .* y) for T in tt]; vols = [smile.(y), smile.(y)]
	cs = [[blackScholesFormula(true, k, 1.0, smile(log(k) / sqrt(T))^2 * T, 1.0, 1.0) for k in ks[i]] for (i, T) in enumerate(tt)]
	cal(; kw...) = PDDE.calibrateBSplineAHSurface(tt, ones(2), ks, cs, [ones(41), ones(41)]; useVol = true, grid = :sinh, gridSize = 401,
		smoothWings = true, knotExtension = 0.1, priceMap = :bspline, penaltyKind = :curvature, kw...)
	vol(s, i) = [100sqrt(PDDE.varianceByLogmoneyness(s, log(k), tt[i])) for k in ks[i]]
	dist(a, b) = maximum(maximum(abs.(vol(a, i) .- vol(b, i))) for i in 1:2)
	a, b = cal(size = 14, penaltyStrike = 3e-3), cal(size = 28, penaltyStrike = 3e-3)
	@test dist(a, b) < 0.02
	@test dist(cal(size = 14, penaltyStrike = 3e-3, penaltyKind = :log), cal(size = 28, penaltyStrike = 3e-3, penaltyKind = :log)) > dist(a, b)
	@test dist(a, cal(size = 14, penaltyStrike = 3e-3, jacobian = :auto)) < 1e-4
	@test dist(a, cal(size = 14, penaltyStrike = [3e-3, 3e-3])) < 1e-10
	n(h) = length.(cal(knotSpacing = h, penaltyStrike = 3e-3).coeffs)
	@test all(n(0.2) .> n(0.4))
end

@testset "ah-bspline-quote-share-knots" begin
	#knots by the rank of the quotes and the log-strike: the uniform ones for uniform quotes, more of them where the quotes are dense
	f(y) = 0.2 - 0.15y + 0.3y^2; T = 0.25
	cal(y; kw...) = (k = exp.(y); PDDE.calibrateBSplineAHSurface([T, 2T], ones(2), [k, k], [[blackScholesFormula(true, x, 1.0, f(log(x))^2 * t, 1.0, 1.0) for x in k] for t in (T, 2T)],
		[ones(length(k)), ones(length(k))]; useVol = true, grid = :sinh, gridSize = 201, size = 9, smoothWings = true, knotExtension = 0.1, priceMap = :bspline, kw...))
	u = collect(range(-0.4, 0.2, length = 25)); y = vcat(range(-0.4, -0.12, length = 5), range(-0.1, 0.2, length = 31))
	inner(s) = log.(s.knots[2][2:end-1])
	@test maximum(abs.(inner(cal(u; quoteShare = 0.5)) .- range(-0.4, 0.2, length = 7))) < 1e-10
	a = cal(y; quoteShare = 0.5); k = inner(a)
	@test k[1] ≈ -0.4 && k[end] ≈ 0.2 && length(a.knots[2]) == 9
	@test all(diff(k) .> 0) && k[2] - k[1] > 1.8 * (k[end] - k[end-1])
	@test maximum(abs(sqrt(PDDE.varianceByLogmoneyness(a, x, 2T)) - f(x)) for x in y) < 4e-4
end
