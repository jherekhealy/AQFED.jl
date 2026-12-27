# Time stepping of the Heston PDE on the (M, L) grid, with unknowns k = i + (j-1)M, i along the spot and j along the variance.
# A = A0 + A1 + A2 = -dt L is the system of makeSystem: A0 mixed derivative, A1 spot direction, A2 variance direction.
#
#   HestonRKG     Runge-Kutta-Gegenbauer of order 2, explicit. One pass over the grid per stage.
#   HestonEuler   Implicit Euler with a sparse LU factorization, for reference.
#   HestonHV      Hundsdorfer-Verwer ADI with θ = 1 - √2/2. In one dimension its stability function is the one of TR-BDF2.
#   HestonTRBDF2  TR-BDF2 where each stage is solved by a fixed number of ADI corrections,
#                 x ← x + (I + θA2)⁻¹(I + θA1)⁻¹ (b - (I + θA) x),  θ = 1 - √2/2.
#                 Two corrections of the trapezoidal stage are needed for the second order with a mixed derivative.
#
# The ADI schemes are not L-stable: the damping factor tends to 1 when both directions are stiff.

struct HestonStencil
	M::Int
	L::Int
	l1::Vector{Float64} # spot direction: lower, diagonal, upper
	d1::Vector{Float64}
	u1::Vector{Float64}
	l2::Vector{Float64} # variance direction
	d2::Vector{Float64}
	u2::Vector{Float64}
	d::Vector{Float64}   # d1 + d2
	l2j::Vector{Float64} # l2 and u2 depend only on j inside the grid, the mixed coefficient is ri[i] * rj[j]
	u2j::Vector{Float64}
	ri::Vector{Float64}
	rj::Vector{Float64}
end

# arguments in the order of the output of makeSystem
function HestonStencil(rij, l1, d1, u1, l2, d2, u2, M::Int, L::Int)
	column(a) = [a[2+(j-1)*M] for j ∈ 1:L]
	r2 = rij[2+M]
	ri = rij[M+1:2M]
	rj = iszero(r2) ? zeros(L) : column(rij) ./ r2
	return HestonStencil(M, L, l1, d1, u1, l2, d2, u2, d1 .+ d2, column(l2), column(u2), ri, rj)
end

# Y = a F + b G + c H + e K - w A F in one pass
function stencil!(Y, s::HestonStencil, w, F, a, G, b, H, c, K, e)
	M, L = s.M, s.L
	l1, u1, d, ri = s.l1, s.u1, s.d, s.ri
	@inbounds for j ∈ 1:L
		o = (j - 1) * M
		om = j > 1 ? o - M : o # the coefficient is zero on the boundary
		op = j < L ? o + M : o
		l2 = w * s.l2j[j]
		u2 = w * s.u2j[j]
		r = w * s.rj[j]
		k = o + 1
		Y[k] = (a - w * d[k]) * F[k] + b * G[k] + c * H[k] + e * K[k] - w * u1[k] * F[k+1]
		@simd ivdep for i ∈ 2:M-1
			k = o + i
			m = om + i
			p = op + i
			t = muladd(a - w * d[k], F[k], b * G[k])
			t = muladd(c, H[k], t)
			t = muladd(e, K[k], t)
			t -= w * (l1[k] * F[k-1] + u1[k] * F[k+1])
			t -= l2 * F[m] + u2 * F[p]
			t -= r * ri[i] * ((F[p+1] - F[p-1]) - (F[m+1] - F[m-1]))
			Y[k] = t
		end
		k = o + M
		Y[k] = (a - w * d[k]) * F[k] + b * G[k] + c * H[k] + e * K[k] - w * l1[k] * F[k-1]
	end
	return Y
end

# Y = A F
function mulA!(Y, s::HestonStencil, F)
	M, L = s.M, s.L
	l1, u1, d, ri = s.l1, s.u1, s.d, s.ri
	@inbounds for j ∈ 1:L
		o = (j - 1) * M
		om = j > 1 ? o - M : o
		op = j < L ? o + M : o
		l2 = s.l2j[j]
		u2 = s.u2j[j]
		r = s.rj[j]
		k = o + 1
		Y[k] = d[k] * F[k] + u1[k] * F[k+1]
		@simd ivdep for i ∈ 2:M-1
			k = o + i
			m = om + i
			p = op + i
			Y[k] = d[k] * F[k] + l1[k] * F[k-1] + u1[k] * F[k+1] + l2 * F[m] + u2 * F[p] +
				   r * ri[i] * ((F[p+1] - F[p-1]) - (F[m+1] - F[m-1]))
		end
		k = o + M
		Y[k] = d[k] * F[k] + l1[k] * F[k-1]
	end
	return Y
end

# Bound of the spectral radius of A. The mixed term does not enter: with frozen coefficients and |ρ| ≤ 1 its symbol is
# dominated by the ones of the two diffusions, and the maximum is at the highest frequency, where it vanishes.
spectralBound(s::HestonStencil) =
	maximum(s.d[k] + abs(s.l1[k]) + abs(s.u1[k]) + abs(s.l2[k]) + abs(s.u2[k]) for k ∈ eachindex(s.d))

struct HestonRKG
	s::Int
	a::Vector{Float64}
	b::Vector{Float64}
	w1::Float64
	stencil::HestonStencil
	work::NTuple{4, Vector{Float64}}
end

function HestonRKG(stencil::HestonStencil; stages = 0)
	# Explicit Euler is stable up to 2/λ for a pure diffusion. The factor 1.7 (30% more stages) is a margin for the drift: the
	# stability region is thin around the real axis, and long steps with a tiny vol-of-vol blow up without it.
	s, a, b, _, w1 = initRKGCoeffsFromExplicitStepSize(2 / (1.7 * spectralBound(stencil)), 1.0, stages = stages)
	return HestonRKG(s, a, b, w1, stencil, ntuple(_ -> zeros(stencil.M * stencil.L), 4))
end

function step!(F, p::HestonRKG)
	a, b, w1 = p.a, p.b, p.w1
	D, Y2, Y1, Y = p.work
	mulA!(D, p.stencil, F)
	μ1 = 3 * b[2] / b[1] * w1
	@. Y1 = F - μ1 * D
	copyto!(Y2, F)
	for j ∈ 2:p.s
		μ = (2 * j + 1) * b[j+1] / (j * b[j])
		ν = -(j + 1) * b[j+1] / (j * b[j-1])
		stencil!(Y, p.stencil, μ * w1, Y1, μ, Y2, ν, F, 1 - ν - μ, D, a[j] * μ * w1)
		Y2, Y1, Y = Y1, Y, Y2
	end
	return copyto!(F, Y1)
end

# LU factors of I + θA1 and I + θA2
struct ADIFactors
	M::Int
	L::Int
	m1::Vector{Float64}
	i1::Vector{Float64}
	c1::Vector{Float64}
	m2::Vector{Float64}
	i2::Vector{Float64}
	c2::Vector{Float64}
end

function _tridiagonalFactors(l, d, u, θ, stride)
	m = zeros(length(d))
	id = similar(m)
	c = similar(m)
	@inbounds for k ∈ eachindex(d)
		pivot = 1 + θ * d[k]
		if k > stride
			pivot -= θ * l[k] * c[k-stride]
			m[k] = θ * l[k] / pivot
		end
		id[k] = 1 / pivot
		c[k] = θ * u[k] / pivot
	end
	return m, id, c
end

ADIFactors(s::HestonStencil, θ) = ADIFactors(s.M, s.L, _tridiagonalFactors(s.l1, s.d1, s.u1, θ, 1)...,
	_tridiagonalFactors(s.l2, s.d2, s.u2, θ, s.M)...)

# x ← (I + θA2)⁻¹ (I + θA1)⁻¹ x
function solve!(x, f::ADIFactors)
	M, L = f.M, f.L
	m, id, c = f.m1, f.i1, f.c1
	# the systems of the rows j are independent: eight are interleaved to hide the latency of the recurrence
	nBlocks = L ÷ 8
	@inbounds for block ∈ 0:nBlocks-1
		o = 8 * block * M
		Base.Cartesian.@nexprs 8 q -> x[o+1+(q-1)*M] *= id[o+1+(q-1)*M]
		for i ∈ 2:M
			Base.Cartesian.@nexprs 8 q -> (k_q = o + i + (q - 1) * M; x[k_q] = x[k_q] * id[k_q] - m[k_q] * x[k_q-1])
		end
		for i ∈ M-1:-1:1
			Base.Cartesian.@nexprs 8 q -> (k_q = o + i + (q - 1) * M; x[k_q] -= c[k_q] * x[k_q+1])
		end
	end
	@inbounds for j ∈ 8*nBlocks+1:L
		o = (j - 1) * M
		x[o+1] *= id[o+1]
		for k ∈ o+2:o+M
			x[k] = x[k] * id[k] - m[k] * x[k-1]
		end
		for k ∈ o+M-1:-1:o+1
			x[k] -= c[k] * x[k+1]
		end
	end
	m, id, c = f.m2, f.i2, f.c2
	@inbounds @simd for k ∈ 1:M
		x[k] *= id[k]
	end
	@inbounds for j ∈ 1:L-1
		@simd ivdep for k ∈ j*M+1:j*M+M
			x[k] = x[k] * id[k] - m[k] * x[k-M]
		end
	end
	@inbounds for j ∈ L-2:-1:0
		@simd ivdep for k ∈ j*M+1:j*M+M
			x[k] -= c[k] * x[k+M]
		end
	end
	return x
end

struct HestonHV
	stencil::HestonStencil
	factors::ADIFactors
	work::NTuple{3, Vector{Float64}}
end
HestonHV(s::HestonStencil; θ = 1 - sqrt(2) / 2) = HestonHV(s, ADIFactors(s, θ), ntuple(_ -> zeros(s.M * s.L), 3))

# written on the increments: the explicit parts of the ADI sweeps cancel
function step!(F, p::HestonHV)
	D, Y, E = p.work
	mulA!(D, p.stencil, F)
	@. Y = -D
	solve!(Y, p.factors)
	@. Y += F
	mulA!(E, p.stencil, Y)
	@. E = F - (D + E) / 2 - Y
	solve!(E, p.factors)
	@. F = Y + E
	return F
end

struct HestonTRBDF2
	stencil::HestonStencil
	factors::ADIFactors
	corrections::NTuple{2, Int} # of the trapezoidal and BDF2 stages
	work::NTuple{4, Vector{Float64}}
end
HestonTRBDF2(s::HestonStencil; corrections = (3, 3)) =
	HestonTRBDF2(s, ADIFactors(s, 1 - sqrt(2) / 2), corrections, ntuple(_ -> zeros(s.M * s.L), 4))

function _correct!(x, b, θ, p::HestonTRBDF2, E)
	mulA!(E, p.stencil, x)
	@. E = b - x - θ * E
	solve!(E, p.factors)
	@. x += E
	return x
end

function step!(F, p::HestonTRBDF2)
	γ = 2 - sqrt(2)
	θ = γ / 2
	D, G, H, E = p.work
	mulA!(D, p.stencil, F)
	@. H = F - θ * D
	copyto!(G, F)
	for _ ∈ 1:p.corrections[1]
		_correct!(G, H, θ, p, E)
	end
	@. H = (G - (1 - γ)^2 * F) / (γ * (2 - γ))
	@. F += (G - F) / γ # linear extrapolation of the trapezoidal stage as initial guess
	for _ ∈ 1:p.corrections[2]
		_correct!(F, H, θ, p, E)
	end
	return F
end

# Implicit Euler with a sparse LU factorization, of order 1
struct HestonEuler{T}
	lu::T
end
HestonEuler(system, M::Int, L::Int) = HestonEuler(lu(I + sum(makeSparseSystem(system..., L, M))))
step!(F, p::HestonEuler) = ldiv!(F, p.lu, copy(F))

const HESTON_METHODS = ("RKG2", "HV", "TRBDF2", "EU")

# Time stepper for the output of makeSystem
function hestonStepper(method, system, M::Int, L::Int; stages = 0)
	method == "EU" && return HestonEuler(system, M, L)
	stencil = HestonStencil(system..., M, L)
	method == "RKG2" && return HestonRKG(stencil, stages = stages)
	method == "HV" && return HestonHV(stencil)
	method == "TRBDF2" && return HestonTRBDF2(stencil)
	throw(ArgumentError("unknown method \"$method\", use one of $(join(HESTON_METHODS, ", "))"))
end
