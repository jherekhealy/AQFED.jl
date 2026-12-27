# Smoothing of a payoff max(g, 0) on a grid of one or two dimensions.
#
# The value at a node is replaced by the average of the payoff around the node, weighted by a kernel which is a product of
# one kernel per direction. The error of the scheme then does not depend on the position of the kink between the nodes.
# Around a node, g is replaced by its linear part g₀ + a x + b y, where the central differences of g give the variations
# α = |a| h₁ and β = |b| h₂ over one grid step. The averages have a closed form in (g₀, α, β). They are exact when g is linear,
# and equal to max(g₀, 0) when the kink is outside of the kernel. There is thus no kink to detect.

abstract type PayoffSmoothing end

"Value of the payoff at the nodes."
struct NoSmoothing <: PayoffSmoothing end

"Average over the cell of the node, of width h: the smoothing of order 1 of Kreiss, Thomée and Widlund."
struct CellAveraging <: PayoffSmoothing end

"Average weighted by the hat function of support 2h: the smoothing of order 2 of Kreiss, Thomée and Widlund."
struct KreissSmoothing <: PayoffSmoothing end

const PAYOFF_SMOOTHINGS = Dict("None" => NoSmoothing(), "Averaging" => CellAveraging(), "Kreiss" => KreissSmoothing())

payoffSmoothing(s::PayoffSmoothing) = s
payoffSmoothing(name::AbstractString) = get(PAYOFF_SMOOTHINGS, name) do
	throw(ArgumentError("unknown smoothing \"$name\", use one of $(join(sort!(collect(keys(PAYOFF_SMOOTHINGS))), ", "))"))
end

# Largest variation |g - g₀| over the support of the kernel
_reach(::CellAveraging, α, β) = (α + β) / 2
_reach(::KreissSmoothing, α, β) = α + β

_pos(x, n) = x > 0 ? x^n : zero(x)
_δ(f, c, α) = f(c + α / 2) - f(c - α / 2)
_δ²(f, c, α) = f(c + α) - 2 * f(c) + f(c - α)

# Averages of max(c + α x, 0) and of max(c + α x + β y, 0), for x and y distributed as the kernel of step 1
_average(::CellAveraging, c, α) = _δ(u -> _pos(u, 2), c, α) / (2 * α)
_average(::KreissSmoothing, c, α) = _δ²(u -> _pos(u, 3), c, α) / (6 * α^2)
_average(::CellAveraging, c, α, β) = _δ(u -> _δ(v -> _pos(v, 3), u, β), c, α) / (6 * α * β)
_average(::KreissSmoothing, c, α, β) = _δ²(u -> _δ²(v -> _pos(v, 5), u, β), c, α) / (120 * α^2 * β^2)

"""
	smoothedPositivePart(s::PayoffSmoothing, c, α, β = 0)

Average of `max(c + a x + b y, 0)` over the kernel `s` centered on the node, where `α = |a| h₁` and `β = |b| h₂`.
"""
function smoothedPositivePart(s::PayoffSmoothing, c, α, β = zero(α))
	abs(c) >= _reach(s, α, β) && return max(c, zero(c))
	α, β = minmax(α, β)
	# the closed form in two dimensions loses its accuracy to cancellations when one variation is much smaller. Its effect,
	# of order (α/β)², is then negligible.
	return α < 1e-3 * β ? _average(s, c, β) : _average(s, c, α, β)
end
smoothedPositivePart(::NoSmoothing, c, α, β = zero(α)) = max(c, zero(c))

# variation of g over one grid step, zero on the boundary
_variation(g, i, n, at) = 1 < i < n ? abs(at(i + 1) - at(i - 1)) / 2 : zero(eltype(g))

"""
	positivePart!(F, g, s::PayoffSmoothing)

Write in `F` the payoff `max(g, 0)` smoothed by `s`, where the matrix `g` has the values at the nodes of the grid.
"""
function positivePart!(F::AbstractMatrix, g::AbstractMatrix, s::PayoffSmoothing)
	axes(F) == axes(g) || throw(DimensionMismatch("the payoff has the size $(size(F)), its underlying $(size(g))"))
	M, L = size(g)
	for j ∈ 1:L, i ∈ 1:M
		F[i, j] = smoothedPositivePart(s, g[i, j], _variation(g, i, M, k -> g[k, j]), _variation(g, j, L, k -> g[i, k]))
	end
	return F
end

# underlying which does not depend on the second direction
function positivePart!(F::AbstractMatrix, g::AbstractVector, s::PayoffSmoothing)
	M = length(g)
	size(F, 1) == M || throw(DimensionMismatch("the payoff has $(size(F, 1)) rows, its underlying $M values"))
	for i ∈ 1:M
		F[i, :] .= smoothedPositivePart(s, g[i], _variation(g, i, M, k -> g[k]))
	end
	return F
end
