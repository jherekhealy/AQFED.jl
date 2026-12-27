# Finite differences for the Heston model: the discrete system and the pricer priceFDM2D.
using CharFuncPricing
using Distributions
using LinearAlgebra
using SparseArrays
using PPInterpolation

const EXPONENTIAL_FITTINGS = ("None", "Partial Exponential Fitting", "UpwindingThreshold", "Full", "FullUpwind", "Foulon", "OSullivan")

# Exponentially fitted diffusion, for a drift multiplied by the grid step. The limit without drift is the diffusion itself.
_fittedDiffusion(drift, diffusion) = iszero(drift) ? diffusion : drift / tanh(drift / diffusion)

function makeSystem(
	exponentialFitting,
	upwindingThreshold::Real,
	dt::Real,
	S::Vector{T},
	J::Vector{T},
	Jm::Vector{T},
	V::Vector{T},
	JV::Vector{T},
	JVm::Vector{T},
	hm::Real,
	hl::Real,
	kappa::Real,
	theta::Real,
	sigma::Real,
	rho::Real,
	r::Real,
	g::Real,
	useDirichlet::Bool,
	M::Int,
	L::Int,
) where T
	rij = zeros(T, L * M)
	A1ilj = zeros(T, L * M)
	A1ij = zeros(T, L * M)
	A1iuj = zeros(T, L * M)
	A2ij = zeros(T, L * M)
	A2ijl = zeros(T, L * M)
	A2iju = zeros(T, L * M)
	for j ∈ 1:L
		jm = (j - 1) * M
		i = 1
		index = i + jm
		if useDirichlet
			A1ij[index] = 0
			A2ij[index] = 0
		else
			drifti = g * S[i]
			A1iuj[index] = -dt * drifti / (Jm[i+1] * hm)
			A1ij[index] = -dt * (-r * 0.5) - A1iuj[index]
			A2ij[index] = -dt * (-r * 0.5)
		end
		i = M
		index = i + jm
		drifti = g * S[i]
		A1ilj[index] = dt * drifti / (Jm[i] * hm)
		A1ij[index] = -dt * (-r * 0.5) - A1ilj[index]
		A2ij[index] = -dt * (-r * 0.5)

		@simd for i ∈ 2:M-1
			index = i + jm
			svi = S[i]^2 * V[j] / J[i]
			drifti = g * S[i]
			if exponentialFitting == "UpwindingThreshold" || exponentialFitting == "Partial Exponential Fitting"
				if abs(drifti * hm / svi) > upwindingThreshold
					svi = _fittedDiffusion(drifti * hm, svi)
				end
			elseif exponentialFitting == "Full"
				svi = _fittedDiffusion(drifti * hm, svi)
			elseif exponentialFitting == "FullUpwind"
				svi = svi + abs(drifti) * hm
			end
			svi /= (hm * hm)
			drifti = drifti / (2 * J[i] * hm)
			#actual peclet cond = 0.5*svi/Jm[i+1] > drifti <=> 0.5*svi/Jm[i+1] < drifti*hm/2J[i] <=> drift/svi > J[i]/Jm[i+1]
			A1iuj[index] = -dt * (0.5 * svi / (Jm[i+1]) + drifti)
			A1ij[index] = -dt * (-svi * 0.5 * (1 / Jm[i+1] + 1 / Jm[i]) - r * 0.5)
			A1ilj[index] = -dt * (0.5 * svi / (Jm[i]) - drifti)
			if exponentialFitting == "OSullivan"
				indicatorAl = ifelse(A1ilj[index] > 0, 1.0, 0.0)
				indicatorAr = ifelse(A1iuj[index] > 0, 1.0, 0.0)
				A1ij[index] += dt * (-indicatorAr / Jm[i] + indicatorAl / Jm[i+1]) * g * S[i] / (hm)
				if indicatorAl > 0 || indicatorAr > 0
					A1ilj[index] += -dt * (drifti) + dt * (-indicatorAr / Jm[i]) * g * S[i] / (hm)
					A1iuj[index] += -dt * (-drifti) + dt * (indicatorAl / Jm[i+1]) * g * S[i] / (hm)
				end
			end
		end
	end

	j = 1
	jm = (j - 1) * M
	driftj = kappa * (theta - V[j])
	for i ∈ 2:M-1
		index = i + jm
		A2iju[index] = -dt * (driftj / (JVm[j+1] * hl))
		A2ij[index] = -dt * (-r * 0.5) - A2iju[index]
	end
	j = L
	jm = (j - 1) * M
	driftj = kappa * (theta - V[j])
	@simd for i ∈ 2:M-1
		index = i + jm
		A2ijl[index] = dt * (driftj / (JVm[j] * hl))
		A2ij[index] = -dt * (-r * 0.5) - A2ijl[index]
	end
	for j ∈ 2:L-1
		driftj = kappa * (theta - V[j])
		svj = sigma^2 * V[j] / JV[j]
		if (exponentialFitting == "UpwindingThreshold") || exponentialFitting == "Partial Exponential Fitting" || (exponentialFitting == "Foulon" && (V[j] == 0 || V[j] > 1))
			if driftj != 0 && abs(driftj * hl / svj) > 1.0
				svj = _fittedDiffusion(driftj * hl, svj)
			end
		elseif exponentialFitting == "Full"
			svj = _fittedDiffusion(driftj * hl, svj)
		elseif exponentialFitting == "FullUpwind"
			svj = svj + abs(driftj) * hl
		end

		svj        /= (hl * hl)
		driftj     /= (2 * JV[j] * hl)
		jm         = (j - 1) * M
		rCoeff     = -dt * 0.25 * rho * sigma * V[j] / (JV[j] * hl * hm)
		a2ijuCoeff = -dt * (0.5 * svj / (JVm[j+1]) + driftj)
		a2ijCoeff  = -dt * (-r * 0.5 - svj * 0.5 * (1.0 / JVm[j+1] + 1.0 / JVm[j]))
		a2ijlCoeff = -dt * (svj * 0.5 / (JVm[j]) - driftj)
		if exponentialFitting == "OSullivan"
			indicatorAl = ifelse(a2ijlCoeff > 0, 1.0, 0.0)
			indicatorAr = ifelse(a2ijuCoeff > 0, 1.0, 0.0)
			a2ijCoeff += dt * (-indicatorAr / JVm[j] + indicatorAl / JVm[j+1]) * kappa * (theta - V[j]) / (hl)
			if indicatorAl > 0 || indicatorAr > 0
				a2ijlCoeff += -dt * driftj - dt * (-indicatorAr / JVm[j]) * kappa * (theta - V[j]) / (hl)
				a2ijuCoeff += dt * driftj - dt * (indicatorAl / JVm[j+1]) * kappa * (theta - V[j]) / (hl)
			end
		end
		@simd for i ∈ 2:M-1
			index = i + jm
			A2iju[index] = a2ijuCoeff
			A2ij[index] = a2ijCoeff
			A2ijl[index] = a2ijlCoeff
			rij[index] = rCoeff * S[i] / J[i]
		end
	end
	return rij, A1ilj, A1ij, A1iuj, A2ijl, A2ij, A2iju
end

makeSystem(exponentialFitting, dt, s::GridAxis, v::GridAxis, p::HestonParams, r, g; upwindingThreshold = 1.0) =
	makeSystem(exponentialFitting, upwindingThreshold, dt, s.x, s.J, s.Jm, v.x, v.J, v.Jm, s.h, v.h, p.κ, p.θ, p.σ, p.ρ, r, g, false, length(s), length(v))

function makeSparseSystemLU(rij, A1ilj, A1ij, A1iuj, A2ijl, A2ij, A2iju, L, M)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for j ∈ 1:L, i ∈ 1:M
		index = i + (j - 1) * M
		indicesI[index] = index
		indicesJ[index] = index
	end
	A1d = sparse(indicesI, indicesJ, A1ij, M * L, M * L)
	A2d = sparse(indicesI, indicesJ, A2ij, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for j ∈ 1:L
		@inbounds @simd for i ∈ 2:M
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index - 1
		end
		indicesI[1+(j-1)*M] = 1 + (j - 1) * M
		indicesJ[1+(j-1)*M] = 1 + (j - 1) * M
	end
	A1dl = sparse(indicesI, indicesJ, A1ilj, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for j ∈ 1:L
		@inbounds @simd for i ∈ 1:M-1
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index + 1
		end
		indicesI[M+(j-1)*M] = 1 + (j - 1) * M
		indicesJ[M+(j-1)*M] = 1 + (j - 1) * M
	end
	A1du = sparse(indicesI, indicesJ, A1iuj, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 1:M
		@inbounds @simd for j ∈ 2:L
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index - M
		end
		indicesI[i] = i
		indicesJ[i] = i
	end
	A2dl = sparse(indicesI, indicesJ, A2ijl, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 1:M
		@inbounds @simd for j ∈ 1:L-1
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index + M
		end
		indicesI[i+(L-1)*M] = i + (L - 1) * M
		indicesJ[i+(L-1)*M] = i + (L - 1) * M
	end
	A2du = sparse(indicesI, indicesJ, A2iju, M * L, M * L)

	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 1:M-1
		@inbounds @simd for j ∈ 1:L-1
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index + 1 + M
		end
		indicesI[i+(L-1)*M] = i + (L - 1) * M
		indicesJ[i+(L-1)*M] = i + (L - 1) * M
	end
	@inbounds for j ∈ 1:L
		indicesI[M+(j-1)*M] = M + (j - 1) * M
		indicesJ[M+(j-1)*M] = M + (j - 1) * M
	end
	A0uu = sparse(indicesI, indicesJ, rij, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 2:M
		@inbounds @simd for j ∈ 2:L
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index - 1 - M
		end
		indicesI[i] = i
		indicesJ[i] = i
	end
	for j ∈ 1:L
		indicesI[1+(j-1)*M] = 1 + (j - 1) * M
		indicesJ[1+(j-1)*M] = 1 + (j - 1) * M
	end
	A0ll = sparse(indicesI, indicesJ, rij, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 2:M
		@inbounds @simd for j ∈ 1:L-1
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index - 1 + M
		end
		indicesI[i+(L-1)*M] = i + (L - 1) * M
		indicesJ[i+(L-1)*M] = i + (L - 1) * M
	end
	for j ∈ 1:L
		indicesI[1+(j-1)*M] = 1 + (j - 1) * M
		indicesJ[1+(j-1)*M] = 1 + (j - 1) * M
	end
	A0lu = sparse(indicesI, indicesJ, -rij, M * L, M * L)
	indicesI = zeros(Int, L * M)
	indicesJ = zeros(Int, L * M)
	@inbounds for i ∈ 1:M-1
		@inbounds @simd for j ∈ 2:L
			index = i + (j - 1) * M
			indicesI[index] = index
			indicesJ[index] = index + 1 - M
		end
		indicesI[i] = i
		indicesJ[i] = i
	end
	@inbounds for j ∈ 1:L
		indicesI[M+(j-1)*M] = M + (j - 1) * M
		indicesJ[M+(j-1)*M] = M + (j - 1) * M
	end
	A0ul = sparse(indicesI, indicesJ, -rij, M * L, M * L)
	return A0ll, A0uu, A0ul, A0lu, A2d, A2dl, A2du, A1d, A1dl, A1du
end
function makeSparseSystem(rij, A1ilj, A1ij, A1iuj, A2ijl, A2ij, A2iju, L, M)
	A0ll, A0uu, A0ul, A0lu, A2d, A2dl, A2du, A1d, A1dl, A1du = makeSparseSystemLU(rij, A1ilj, A1ij, A1iuj, A2ijl, A2ij, A2iju, L, M)
	A0 = A0ll + A0uu + A0ul + A0lu
	A2 = A2d + A2dl + A2du
	A1 = A1d + A1dl + A1du
	return A0, A1, A2
end


# Upper quantile of the variance at T
function _varianceQuantile(p::HestonParams, T, tail)
	κ, σ2 = p.κ, p.σ^2
	scale = 4 * κ * exp(-κ * T) / (σ2 * (1 - exp(-κ * T)))
	return quantile(NoncentralChisq(4 * κ * p.θ / σ2, p.v0 * scale), 1 - tail) * exp(-κ * T) / scale
end

_notAKnotSpline(x, y) = makeCubicPP(x, y, C2(), left = NotAKnot(), right = NotAKnot())

"""
	gridValue(S, V, F, spot, v)

Interpolation at (`spot`, `v`) of the values `F[i, j]` at the nodes `S[i]` and `V[j]`, by a cubic spline in each direction, with
not-a-knot end conditions. Outside the grid, it is the value at the closest boundary.
"""
function gridValue(S, V, F, spot, v)
	s = clamp(spot, S[1], S[end])
	alongV = [_notAKnotSpline(S, F[:, j])(s) for j ∈ eachindex(V)]
	return _notAKnotSpline(V, alongV)(clamp(v, V[1], V[end]))
end

"""
	priceFDM2D(payoff, p::HestonParams, spot, forecastCurve, discountCurve, N; kwargs...)

Price `payoff` under the Heston model by finite differences with `N` time steps. The size of the grid is the one of the
matrices of the payoff. `forecastCurve(t)` and `discountCurve(t)` are the discount factors for the growth rate (r - q) and
for the rate r. The rates of each time step are read from the curves.

Return the spot nodes `S`, the variance nodes `V` and the values on the grid. The price is the interpolation at the spot and
at the initial variance, for example `gridValue(S, V, values[1], spot, p.v0)`.

# Arguments
- `method`: time stepping, `"RKG2"` (explicit), `"HV"` or `"TRBDF2"` (ADI), or `"EU"` (implicit Euler).
- `sDisc`: spot grid, `"Linear"`, `"Exp"`, `"Sinh"` or a [`GridAxis`](@ref), see [`hestonSpotAxis`](@ref).
- `Smax`: upper bound of the spot for `"Linear"` and `"Sinh"`. By default, `Sdev` standard deviations. `"Exp"` always uses `Sdev`.
- `Scenter`, `lambdaS`: center and relative width of the dense region of `"Sinh"`. The center is by default the strike if
  there is only one inside the grid, otherwise the spot.
- `vDisc`, `lambdaV`: variance grid, `"Linear"`, `"Sinh"`, `"Foulon"` or a [`GridAxis`](@ref), see [`hestonVarianceAxis`](@ref).
- `vmax`: upper bound of the variance. By default, its quantile of probability `1 - epsilonV` at the maturity.
- `exponentialFitting`: treatment of the drift, one of `EXPONENTIAL_FITTINGS`.
- `smoothing`: smoothing of the kink of the payoff on the grid, `"Kreiss"` (default), `"Averaging"`, `"None"` or a `PayoffSmoothing`.
- `rklStages`: number of stages of `"RKG2"`, 0 to choose it from the stability bound.
"""
function priceFDM2D(
	payoff,
	p::HestonParams{Float64},
	spot,
	forecastCurve,
	discountCurve,
	N;
	method = "RKG2",
	vDisc = "Sinh",
	vmax = 0.0,
	lambdaV = 2.0,
	epsilonV = 1e-3,
	sDisc = "Linear",
	Smax = 0.0,
	Sdev = 4.0,
	Scenter = 0.0,
	lambdaS = 0.25,
	exponentialFitting = "None",
	smoothing = "Kreiss",
	rklStages = 0,
)
	method ∈ HESTON_METHODS || throw(ArgumentError("unknown method \"$method\", use one of $(join(HESTON_METHODS, ", "))"))
	exponentialFitting ∈ EXPONENTIAL_FITTINGS ||
		throw(ArgumentError("unknown exponentialFitting \"$exponentialFitting\", use one of $(join(EXPONENTIAL_FITTINGS, ", "))"))
	N >= 1 || throw(ArgumentError("at least one time step is needed, got N = $N"))
	kernel = payoffSmoothing(smoothing)
	values = currentValue(payoff)
	M, L = size(first(values))
	T = lastEvaluationTime(payoff)
	dt = T / N
	for t ∈ eventTimes(payoff)
		isapprox(t, round(t / dt) * dt, atol = 1e-7) || throw(ArgumentError("the time $t of the payoff is not on the time grid of step $dt"))
	end

	center = log(spot / forecastCurve(T)) - p.v0 * T / 2
	averageVariance = p.θ + (p.v0 - p.θ) * (1 - exp(-p.κ * T)) / (p.κ * T)
	span = Sdev * sqrt(max(p.θ, averageVariance) * T) # θ alone truncates too early when v0 is much larger
	if iszero(Smax) || sDisc == "Exp"
		Smax = exp(center + span)
	end
	if iszero(Scenter)
		Scenter = gridCenter(payoff, spot)
		Scenter = 0 < Scenter < Smax ? Scenter : spot
	end
	if iszero(vmax)
		vmax = _varianceQuantile(p, T, epsilonV)
	end
	sAxis = hestonSpotAxis(sDisc, M; Smin = exp(center - span), Smax = Smax, center = Scenter, lambdaS = lambdaS)
	vAxis = hestonVarianceAxis(vDisc, L; vmax = vmax, v0 = p.v0, lambdaV = lambdaV)
	S, V = sAxis.x, vAxis.x
	S[1] <= spot <= S[end] || throw(ArgumentError("the spot $spot is outside of the grid [$(S[1]), $(S[end])]"))
	V[1] <= p.v0 <= V[end] || throw(ArgumentError("the initial variance $(p.v0) is outside of the grid [$(V[1]), $(V[end])]"))

	evaluateFDM2DPayoff(payoff, T, S, V, kernel)
	all(F -> all(isfinite, F), values) || throw(ArgumentError("the payoff is not finite on the grid, a grid without S = 0 (sDisc = \"Exp\") may be needed"))
	lowerBounds = [lowerBound(payoff, iv, S, V) for iv ∈ eachindex(values)]

	# average rate over the time step from t1 down to t0. The discount factor at 0 is not asked to the curve, which may not define it.
	discountFactorAt(curve, t) = iszero(t) ? 1.0 : curve(t)
	stepRate(curve, t0, t1) = log(discountFactorAt(curve, t0) / discountFactorAt(curve, t1)) / dt
	makeStepper(r, g) = hestonStepper(method, makeSystem(exponentialFitting, dt, sAxis, vAxis, p, r, g), M, L, stages = rklStages)
	stepRates(n) = (t0 = T * (n - 1) / N; t1 = T * n / N; (stepRate(discountCurve, t0, t1), stepRate(forecastCurve, t0, t1)))
	rates = stepRates(N)
	stepper = makeStepper(rates...)
	for n ∈ N:-1:1
		newRates = stepRates(n)
		if maximum(abs.(newRates .- rates)) > 1e-10 # beyond the rounding of a flat curve
			rates = newRates
			stepper = makeStepper(rates...)
		end
		t = T * (n - 1) / N
		exercise = exerciseNow(payoff, t, dt)
		for (F, bound) ∈ zip(values, lowerBounds)
			# The stages (or ADI sweeps) run unconstrained. On an exercise step the constraint is applied to the completed step.
			# Applying it inside the stages gave Bermudan values above the American ones when exercise was sparse.
			step!(vec(F), stepper)
			if exercise
				@. F = max(F, bound)
			end
		end
		evaluateFDM2DPayoff(payoff, t, S, V, kernel)
	end
	return S, V, values
end
