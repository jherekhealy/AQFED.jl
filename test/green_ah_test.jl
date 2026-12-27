using AQFED, Test
using AQFED.PDDE, AQFED.Black
using AQFED.PDDE.GreenAH
const GH = AQFED.PDDE.GreenAH

@testset "green-ah-flat-closed-form" begin
	#with a flat local volatility, φ± = x^r∓ with r± the roots of r(r-1) = 2/(Δσ²), W = r₊ - r₋, and the first step is the
	#local variance gamma closed form c(x) - (1-x)⁺ = G(x, 1) = min(x^r₊, x^r₋)/W
	knots = exp.(range(-0.5, 0.5, length=8)); σ = 0.25; dt = 0.3
	st = GH.greenStep(knots, fill(σ, length(knots) + 1), dt; N=12, sub=1)
	rp, rm = GH.roots(2 / (dt * σ^2))
	@test isapprox(st.W, rp - rm, rtol=1e-12)
	for y in (-2.0, -0.6, -0.1, 0.0, 0.2, 0.45, 1.5)
		@test isapprox(GH.psi(st, y, 1), rp * y, atol=1e-11)
		@test isapprox(GH.psi(st, y, 2), rm * y, atol=1e-11)
	end
end

@testset "green-ah-kernel-mass" begin
	#∫ G(x, ξ)/S(x) dx = 1 and ∫ x G(x, ξ)/S(x) dx = ξ: the densities of the steps have mass and mean one, for a local
	#volatility that is not flat (the first step from the Dirac at the forward, the second from the first)
	knots = exp.(range(-0.6, 0.5, length=10)); coeffs = [0.45, 0.45, 0.38, 0.3, 0.24, 0.2, 0.18, 0.17, 0.19, 0.22, 0.22]
	breaks = sort(unique(vcat(0.0, log.(knots))))
	st1 = GH.greenStep(knots, coeffs, 0.1; N=16, sub=2)
	rate = GH.rateOf([GH.stepRate(knots, coeffs, 0.1)])
	edges = GH.makeSegments(breaks, -12.0, 8.0, rate; τ=6.0, hmax=0.03)
	d1 = GH.firstDensity(st1, edges, 16)
	m0, m1 = GH.moments(d1)
	@test isapprox(m0, 1.0, atol=1e-10)
	@test isapprox(m1, 1.0, atol=1e-10)
	st2 = GH.greenStep(knots, 1.2 .* coeffs, 0.25; N=16, sub=2)
	d2 = GH.nextDensity(st2, GH.stepTable(d1, edges, 16), d1)
	m0, m1 = GH.moments(d2)
	@test isapprox(m0, 1.0, atol=1e-10)
	@test isapprox(m1, 1.0, atol=1e-10)
	#positive everywhere, and the same density on the same segments by the fixed part matrices
	@test all(isfinite, reduce(vcat, d2.lp))
	d2s = GH.nextDensitySame(st2, d1)
	@test maximum(abs.(reduce(vcat, d2s.lp) .- reduce(vcat, d2.lp))[abs.(reduce(vcat, d2.nodes)).<2]) < 1e-6
end

@testset "green-ah-calibration-flatblack" begin
	ttes = [0.1, 0.25, 0.5, 1.0, 2.0]; F = [100.0, 101.0, 102.0, 103.0, 105.0]
	strikes = [F[i] .* exp.(range(-3, 3, length=21) .* 0.2 .* sqrt(ttes[i])) for i in eachindex(ttes)]
	prices = [[blackScholesFormula(true, K, F[i], 0.04 * ttes[i], 1.0, 1.0) for K in strikes[i]] for i in eachindex(ttes)]
	w = [ones(length(k)) for k in strikes]
	s = calibrateGreenAHSurface(ttes, F, strikes, prices, w)
	err(s) = [1e4 * (sqrt(PDDE.varianceByLogmoneyness(s, log(K / F[i]), ttes[i])) - 0.2) for i in eachindex(ttes) for K in strikes[i]]
	@test maximum(abs, err(s)) < 0.2
	#no arbitrage: positive density, prices increasing in time at fixed moneyness (also between the expiries)
	xs = exp.(range(-1.5, 1.5, length=61))
	@test all(PDDE.densityNormalized(s, x, i) > 0 for x in xs, i in eachindex(ttes))
	ts = sort(vcat(ttes, [0.05, 0.17, 0.4, 0.8, 1.5]))
	for k in 1:length(ts)-1
		@test all(PDDE.priceNormalized(s, x, ts[k+1]) >= PDDE.priceNormalized(s, x, ts[k]) for x in xs)
	end
	#the analytic Jacobian and automatic differentiation give the same fit
	sad = calibrateGreenAHSurface(ttes, F, strikes, prices, w; jacobian=:ad)
	@test maximum(abs, err(s) .- err(sad)) < 1e-3
	#the Dupire local volatility between the expiries: σᵢ just after Tᵢ₋₁, that of greenDupireAtExpiry at Tᵢ
	yq = log.(strikes[3] ./ F[3])
	@test isapprox(greenDupireLocalVolatility(s, ttes[2] + 1e-4, yq), [PDDE.localVolatility(s, exp(y), ttes[3]) for y in yq], rtol=2e-3)
	@test isapprox(greenDupireLocalVolatility(s, ttes[3], yq), greenDupireAtExpiry(s, 3, yq), rtol=1e-12)
	@test all(v -> 0 < v < 0.3, greenDupireLocalVolatility(s, (ttes[2] + ttes[3]) / 2, yq))
	#substeps: the Dupire local volatility at the end of the intervals closer to the calibrated one
	s4 = calibrateGreenAHSurface(ttes, F, strikes, prices, w; substeps=4)
	@test maximum(abs, err(s4)) < 0.2
	gap(s, i) = maximum(abs.(greenDupireAtExpiry(s, i, log.(strikes[i] ./ F[i])) .- [PDDE.localVolatility(s, K / F[i], ttes[i]) for K in strikes[i]]))
	@test all(gap(s4, i) < gap(s, i) for i in 2:length(ttes))
end

@testset "green-ah-sweep" begin
	#the calibration by sweeps against the original one: same fit, mass one, prices of a fine recomputation of the same coefficients
	ttes = [1 / 365, 0.1, 0.25, 1.0, 5.0]
	ys = [collect(range(-3, 2.5, length=21) .* 0.2 .* sqrt(t)) for t in ttes]
	ssvi(y, t) = (th = 0.04t; φ = 1.0 / sqrt(th); sqrt(th / 2 * (1 - 0.6φ * y + sqrt((φ * y - 0.6)^2 + 1 - 0.36)) / t))
	vols = [ssvi.(ys[i], ttes[i]) for i in eachindex(ttes)]
	s = GH.calibrateGreenSweep(ttes, ys, vols); o = GH.calibrateGreenVols(ttes, ys, vols)
	rmse(s) = sqrt(sum(abs2, 1e4 * (GH.modelVolGreen(s, i, y) - v) for i in eachindex(ttes) for (y, v) in zip(ys[i], vols[i])) / 105)
	@test rmse(s) < rmse(o) + 1e-2
	for d in s.densities
		m = GH.moments(d)
		@test abs(m[1] - 1) < 1e-9 && abs(m[2] - 1) < 1e-9
	end
	f = GH.rebuildGreen(s; N=24, sub=2, n=24, τ=4.0, hmax=0.03)
	@test maximum(abs(GH.modelVolGreen(s, i, y) - GH.modelVolGreen(f, i, y)) for i in eachindex(ttes) for y in ys[i]) < 1e-8
	#between the expiries: positive density, increasing prices
	ts = sort(vcat(ttes, [0.05, 0.17, 0.6, 3.0])); xs = exp.(range(-1.5, 1.0, length=41))
	for k in 1:length(ts)-1
		@test all(PDDE.priceNormalized(s, x, ts[k+1]) >= PDDE.priceNormalized(s, x, ts[k]) for x in xs)
	end
	#the bounds r₊(min q) ≤ v₋ ≤ r₊(max q) of the Riccati solutions, and the Wronskian constant
	st = s.steps[2]; vm = reduce(vcat, st.v[1]); vp = reduce(vcat, st.v[2])
	σ = reduce(vcat, [PDDE.ahBasisMatrix(st.knots, exp.(clamp.(z, log(st.knots[1]), log(st.knots[end]) - 1e-12))) * st.coeffs for z in st.nodes])
	q = 2 ./ (st.dt .* σ .^ 2)
	@test GH.roots(minimum(q))[1] * (1 - 1e-9) <= minimum(vm) && maximum(vm) <= GH.roots(maximum(q))[1] * (1 + 1e-9)
	W = (vm .- vp) .* exp.(reduce(vcat, st.ψ[1]) .+ reduce(vcat, st.ψ[2]) .- reduce(vcat, st.nodes))
	@test maximum(abs, W ./ st.W .- 1) < 1e-8
	#quotes on one side of the forward only, and quotes with calendar arbitrage: finite, mass one
	for (y, v) in ((collect(0.02:0.02:0.3), 0.2 .+ 0.1 .* (0.02:0.02:0.3)), (collect(-0.4:0.05:-0.05), 0.2 .- 0.2 .* (-0.4:0.05:-0.05)))
		g = GH.calibrateGreenSweep([0.1, 0.5], [y, y], [collect(v), 0.4 .* v])
		@test all(abs(GH.moments(d)[1] - 1) < 1e-8 for d in g.densities)
	end
	#first expiry quoted above the forward only: the double knot of the C3 condition falls on the outer knot
	y1 = collect(range(0.0143695, 0.2897593, length=5)); g = GH.calibrateGreenSweep([0.0106, 0.0275], [y1, y1], [fill(1.4, 5), fill(1.35, 5)]; size=7)
	@test all(maximum(abs.(GH.moments(d) .- 1)) < 1e-8 for d in g.densities)
	#500% volatility over 9 years: the mean decays at the rate 0.009 beyond the largest numbers, its last part in closed form
	ys2 = [collect(range(-0.5, 0.5, length=11)), collect(range(-8.0, 10.0, length=11))]
	g = GH.calibrateGreenSweep([0.05, 9.0], ys2, [fill(1.2, 11), collect(range(1.5, 4.0, length=11))]; size=8)
	@test g.densities[2].edges[end] > 100 && all(maximum(abs.(GH.moments(d) .- 1)) < 1e-8 for d in g.densities)
	#many knots with the penalty, and the look-ahead: the second expiry is quoted further than the first one, whose wing must stay below it
	reg = (knotSpacing=0.4, penalty=1e-3, lookAhead=true, wingFloor=0.0)
	r = GH.calibrateGreenSweep(ttes, ys, vols; reg...)
	@test rmse(r) < 2.0 && length(r.knots[3]) > 12
	@test all(maximum(abs.(GH.moments(d) .- 1)) < 1e-8 for d in r.densities)
	T3 = [0.1, 0.11]; y3 = [collect(-0.05:0.01:0.05), collect(-0.4:0.05:0.4)]; v3 = [0.2 .+ 2 .* abs.(y3[1]), 0.2 .+ 0.25 .* abs.(y3[2])]
	err(g) = maximum(abs(GH.modelVolGreen(g, 2, y) - v) for (y, v) in zip(y3[2], v3[2]))
	withAhead = GH.calibrateGreenSweep(T3, y3, v3; reg...); without = GH.calibrateGreenSweep(T3, y3, v3; reg..., lookAhead=false)
	@test err(withAhead) < 0.5err(without)
end
