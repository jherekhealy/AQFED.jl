# Payoffs of the two-dimensional pricer priceFDM2D, on the grid (S, V).
#
# Interface of a payoff p:
#   currentValue(p)                 vector of the matrices of values, updated in place by the time steps (required)
#   lastEvaluationTime(p)           maturity, where the backward steps start (required)
#   evaluateFDM2DPayoff(p, t, S, V, smoothing)
#                                   write the values at the time t, called at the maturity and after each step (required).
#                                   A payoff without kink may define evaluateFDM2DPayoff(p, t, S, V) instead.
#   eventTimes(p)                   times which must be on the time grid
#   lowerBound(p, index, S, V)      lower bound of the matrix index, anything that broadcasts with it
#   exerciseNow(p, t, dt)           whether the lower bound applies at the time t
#   gridCenter(p, spot)             point where the spot grid is concentrated by default

evaluateFDM2DPayoff(p, t, S, V, ::PayoffSmoothing) = evaluateFDM2DPayoff(p, t, S, V)
eventTimes(::Any) = ()
lowerBound(::Any, index, S, V) = -Inf
exerciseNow(::Any, t, dt) = true
gridCenter(::Any, spot) = spot

# ---- calls and puts ----

mutable struct VanillaFDM2DPayoff
	maturity::Float64
	strikes::Vector{Float64}
	isCall::Vector{Bool}
	value::Vector{Matrix{Float64}} #strike, value(S,V)
end

mutable struct VanillaAmericanFDM2DPayoff
	maturity::Float64
	strikes::Vector{Float64}
	isCall::Vector{Bool}
	value::Vector{Matrix{Float64}} #strike, value(S,V)
end

# Bermudan: the early exercise constraint applies only at the dates exTimes, on the solver's time grid. Between the
# dates the value follows the Heston PDE.
mutable struct BermudanFDM2DPayoff
	maturity::Float64
	exTimes::Vector{Float64}
	strikes::Vector{Float64}
	isCall::Vector{Bool}
	value::Vector{Matrix{Float64}}
end

const StrikeFDM2DPayoff = Union{VanillaFDM2DPayoff, VanillaAmericanFDM2DPayoff, BermudanFDM2DPayoff}

currentValue(p::StrikeFDM2DPayoff) = p.value
lastEvaluationTime(p::StrikeFDM2DPayoff) = p.maturity
gridCenter(p::StrikeFDM2DPayoff, spot) = allequal(p.strikes) ? first(p.strikes) : spot
exerciseNow(p::BermudanFDM2DPayoff, t, dt) = any(e -> abs(t - e) < dt / 2, p.exTimes)

_moneyness(p::StrikeFDM2DPayoff, index, S) = p.isCall[index] ? S .- p.strikes[index] : p.strikes[index] .- S

# The early exercise value is the exact intrinsic value. Only the terminal condition is smoothed.
lowerBound(::VanillaFDM2DPayoff, index, S, V) = 0.0
lowerBound(p::Union{VanillaAmericanFDM2DPayoff, BermudanFDM2DPayoff}, index, S, V) = max.(_moneyness(p, index, S), 0.0)

# The payoff is written at maturity only. The early exercise is enforced in the time steps, through the lower bound.
function evaluateFDM2DPayoff(p::StrikeFDM2DPayoff, t, S, V, smoothing::PayoffSmoothing)
	if t == p.maturity
		for index ∈ eachindex(p.strikes)
			positivePart!(p.value[index], _moneyness(p, index, S), smoothing)
		end
	end
end

# ---- logarithm of the asset price ----

mutable struct LogFDM2DPayoff
	maturity::Float64
	value::Vector{Matrix{Float64}} #strike, value(S,V)
end

currentValue(p::LogFDM2DPayoff) = p.value
lastEvaluationTime(p::LogFDM2DPayoff) = p.maturity

function evaluateFDM2DPayoff(p::LogFDM2DPayoff, t, S, V)
	if t == p.maturity
		p.value[1] .= log.(S)
	end
end

# ---- options on the VIX ----

# From maturitySPX to maturityVIX, the values are the calls, then the puts, on the index. The VIX is their replication
# at maturityVIX, and the values before are the calls, then the puts, on the VIX.
mutable struct VIXFDM2DPayoff
	strikesSPX::Vector{Float64}
	strikesVIX::Vector{Float64}
	maturitySPX::Float64
	maturityVIX::Float64
	forwardSPX::Float64
	value::Vector{Matrix{Float64}} #strike, value(S,V)
	strike0SPX::Float64
	function VIXFDM2DPayoff(strikesSPX, strikesVIX, maturitySPX, maturityVIX, forwardSPX, value, strike0SPX)
		n = 2 * max(length(strikesSPX), length(strikesVIX))
		length(value) >= n || throw(ArgumentError("$n matrices are needed for the calls and the puts, got $(length(value))"))
		0 < maturityVIX < maturitySPX || throw(ArgumentError("the VIX maturity $maturityVIX must be before the one of the index options $maturitySPX"))
		return new(strikesSPX, strikesVIX, maturitySPX, maturityVIX, forwardSPX, value, strike0SPX)
	end
end

const VIX_TIME_TOLERANCE = 1e-6

currentValue(p::VIXFDM2DPayoff) = p.value
lastEvaluationTime(p::VIXFDM2DPayoff) = p.maturitySPX
eventTimes(p::VIXFDM2DPayoff) = (p.maturityVIX,)

function evaluateFDM2DPayoff(p::VIXFDM2DPayoff, t, S, V, smoothing::PayoffSmoothing)
	if abs(t - p.maturitySPX) < VIX_TIME_TOLERANCE
		_callsAndPuts!(p.value, S, p.strikesSPX, smoothing)
	elseif abs(t - p.maturityVIX) < VIX_TIME_TOLERANCE
		vix = _replicatedVolatility(p.value, p.strikesSPX, p.maturitySPX - p.maturityVIX)
		_callsAndPuts!(p.value, vix, p.strikesVIX, smoothing)
	end
end

function _callsAndPuts!(value, underlying, strikes, smoothing)
	n = length(strikes)
	for (k, strike) ∈ enumerate(strikes)
		positivePart!(value[k], underlying .- strike, smoothing)
		positivePart!(value[k+n], strike .- underlying, smoothing)
	end
end

# Widths of the trapezoidal rule on the strikes, with full intervals at the ends as in the VIX
function _strikeWidths(strikes)
	n = length(strikes)
	n >= 2 || throw(ArgumentError("the replication needs at least 2 strikes"))
	return [(strikes[min(k + 1, n)] - strikes[max(k - 1, 1)]) / (1 < k < n ? 2 : 1) for k ∈ 1:n]
end

# At each node, volatility of the log-contract up to τ, replicated with the out-of-the-money options. The forward is the
# intercept of the regression of the calls minus the puts on the strikes.
function _replicatedVolatility(value, strikes, τ)
	n = length(strikes)
	intercept = pinv([strikes ones(n)])[2, :]
	forward = sum(intercept[k] .* (value[k] .- value[k+n]) for k ∈ 1:n)
	variance = zero(forward)
	for (k, (strike, width)) ∈ enumerate(zip(strikes, _strikeWidths(strikes)))
		@. variance += ifelse(strike > forward, value[k], value[k+n]) * width / strike^2
	end
	return @. sqrt(max(2 * variance, 0.0) / τ)
end

"""
	estimateVVIX(p::VIXFDM2DPayoff, S, V, forwardVIX, spot, v0; truncationStart = 1)

Volatility of the VIX from the options interpolated at (`spot`, `v0`), for a known forward of the VIX. If the first strike is
zero, the replication starts at the strike of index `truncationStart`.
"""
function estimateVVIX(p::VIXFDM2DPayoff, S, V, forwardVIX, spot, v0; truncationStart = 1)
	n = length(p.strikesVIX)
	strike0 = p.strikesVIX[searchsortedlast(p.strikesVIX, forwardVIX)]
	start = iszero(p.strikesVIX[1]) ? truncationStart : 1
	strikes = p.strikesVIX[start:end]
	variance = 0.0
	for (k, strike, width) ∈ zip(start:n, strikes, _strikeWidths(strikes))
		price = Dierckx.evaluate(Spline2D(S, V, p.value[strike > forwardVIX ? k : k + n]), spot, v0)
		variance += price * width / strike^2
	end
	return sqrt((2 * variance - (forwardVIX / strike0 - 1)^2) / p.maturityVIX)
end

"""
	estimateVVIXFull(p::VIXFDM2DPayoff, S, V, spot, v0)

Volatility of the VIX replicated at each node of the grid, and interpolated at (`spot`, `v0`).
"""
estimateVVIXFull(p::VIXFDM2DPayoff, S, V, spot, v0) =
	Dierckx.evaluate(Spline2D(S, V, _replicatedVolatility(p.value, p.strikesVIX, p.maturityVIX)), spot, v0)
