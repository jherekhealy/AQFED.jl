# Axes of the (spot, variance) grid of the Heston PDE.
#
# An axis is the image x = f(u) of a uniform grid of step h in u. The finite differences use the Jacobian f'(u) at the
# nodes (J) and at the midpoints u - h/2 (Jm, where Jm[i] belongs to the interval between the nodes i-1 and i).

struct GridAxis
	x::Vector{Float64}
	J::Vector{Float64}
	Jm::Vector{Float64}
	h::Float64
	function GridAxis(x, J, Jm, h)
		length(x) == length(J) == length(Jm) || throw(DimensionMismatch("the nodes and the Jacobians must have the same length"))
		length(x) >= 3 || throw(ArgumentError("an axis needs at least 3 nodes, got $(length(x))"))
		all(isfinite, x) && all(i -> x[i] > x[i-1], 2:length(x)) || throw(ArgumentError("the nodes of an axis must be finite and increasing"))
		return new(x, J, Jm, h)
	end
end

Base.length(axis::GridAxis) = length(axis.x)

"""
	GridAxis(x)

Axis through arbitrary increasing nodes, for example the output of `makeArray`. The Jacobians are the finite differences
of the nodes. The nodes should vary smoothly, otherwise the scheme loses its second order in space.
"""
function GridAxis(x::AbstractVector{<:Real})
	n = length(x)
	n >= 3 || throw(ArgumentError("an axis needs at least 3 nodes, got $n"))
	J = [(x[min(i + 1, n)] - x[max(i - 1, 1)]) / (min(i + 1, n) - max(i - 1, 1)) for i ∈ 1:n]
	Jm = [x[max(i, 2)] - x[max(i, 2)-1] for i ∈ 1:n]
	return GridAxis(collect(Float64, x), J, Jm, 1.0)
end

function _mappedAxis(f, df, umin, umax, n)
	u = range(umin, stop = umax, length = n)
	h = u[2] - u[1]
	return GridAxis(f.(u), df.(u), df.(u .- h / 2), h)
end

uniformAxis(xmin, xmax, n) = _mappedAxis(identity, one, xmin, xmax, n)

# uniform in log(x)
function logAxis(xmin, xmax, n)
	xmin > 0 || throw(ArgumentError("a logarithmic axis needs xmin > 0, got $xmin"))
	return _mappedAxis(exp, exp, log(xmin), log(xmax), n)
end

"""
	sinhAxis(xmin, xmax, n, center, scale; centerOnNode = false)

Axis `x = center + scale * sinh(u)`: the nodes are almost uniform within `scale` of `center`, and spread out further away.
With `centerOnNode`, `center` is a node, and the last node is moved slightly beyond `xmax` to make it so.
"""
function sinhAxis(xmin, xmax, n, center, scale; centerOnNode = false)
	scale > 0 || throw(ArgumentError("the scale of a sinh axis must be positive, got $scale"))
	umin = asinh((xmin - center) / scale)
	umax = asinh((xmax - center) / scale)
	if centerOnNode
		xmin < center < xmax || throw(ArgumentError("the center $center must be inside ($xmin, $xmax)"))
		nBelow = max(floor(Int, (n - 1) * umin / (umin - umax)), 1) # rounded down: the axis can only extend beyond xmax
		umax = umin - umin * (n - 1) / nBelow
	end
	axis = _mappedAxis(u -> center + scale * sinh(u), u -> scale * cosh(u), umin, umax, n)
	# exact values where rounding matters: a variance of -1e-17 at the boundary would give a negative diffusion
	axis.x[1] = xmin
	if centerOnNode
		axis.x[nBelow+1] = center
	else
		axis.x[end] = xmax
	end
	return axis
end

function _checkAxisLength(axis::GridAxis, n, name)
	length(axis) == n || throw(DimensionMismatch("the $name axis has $(length(axis)) nodes, the payoff has $n"))
	return axis
end

"""
	hestonSpotAxis(disc, M; Smin, Smax, center, lambdaS)

Spot axis with `M` nodes. `disc` is one of
- `"Linear"`: uniform on [0, Smax],
- `"Exp"`: uniform in log(S) on [Smin, Smax],
- `"Sinh"`: on [0, Smax], concentrated around `center`, which is a node. The width of the dense region is `lambdaS * center`,
- a [`GridAxis`](@ref), returned as is.
"""
function hestonSpotAxis(disc::AbstractString, M; Smin, Smax, center, lambdaS)
	if disc == "Linear"
		return uniformAxis(0.0, Smax, M)
	elseif disc == "Exp"
		return logAxis(Smin, Smax, M)
	elseif disc == "Sinh"
		return sinhAxis(0.0, Smax, M, center, lambdaS * center, centerOnNode = true)
	end
	throw(ArgumentError("unknown sDisc \"$disc\", use \"Linear\", \"Exp\", \"Sinh\" or a GridAxis"))
end
hestonSpotAxis(axis::GridAxis, M; kwargs...) = _checkAxisLength(axis, M, "spot")

"""
	hestonVarianceAxis(disc, L; vmax, v0, lambdaV)

Variance axis with `L` nodes on [0, vmax]. `disc` is one of
- `"Linear"`: uniform,
- `"Sinh"`: concentrated around `v0`, with a dense region of width `lambdaV * v0`,
- `"Foulon"`: concentrated around 0, with a dense region of width `lambdaV * vmax`,
- a [`GridAxis`](@ref), returned as is.
"""
function hestonVarianceAxis(disc::AbstractString, L; vmax, v0, lambdaV)
	if disc == "Linear"
		return uniformAxis(0.0, vmax, L)
	elseif disc == "Sinh"
		return sinhAxis(0.0, vmax, L, v0, lambdaV * v0)
	elseif disc == "Foulon"
		return sinhAxis(0.0, vmax, L, 0.0, lambdaV * vmax)
	end
	throw(ArgumentError("unknown vDisc \"$disc\", use \"Linear\", \"Sinh\", \"Foulon\" or a GridAxis"))
end
hestonVarianceAxis(axis::GridAxis, L; kwargs...) = _checkAxisLength(axis, L, "variance")
