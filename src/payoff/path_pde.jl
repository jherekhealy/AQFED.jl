# Backward (finite difference) pricing of the products of the payoff language, on one asset.
#
#   r = priceBackward(product, model, spot)          the same Product as in the Monte Carlo pricers
#   r.price, r.delta, r.gamma, r.S, r.values
#
# A rule run at the date t with the state q gives payments, a new state q' and a termination weight p. Backward, it is
#
#   V(t⁻, S, q) = Σ payments × discount + (1 - p) V(t⁺, S, q')
#
# so a product written once is priced by both engines, and one checks the other. Between the dates, every state follows
# the PDE of the model, independently of the other states.
#
#   models    ConstantBlackModel, TSBlackModel, LocalVolatilityModel, HestonModel
#   schemes   :TRBDF2 (default in one dimension), :HV (Hundsdorfer-Verwer ADI, default for Heston) and :RKG2 (explicit
#             Runge-Kutta-Gegenbauer, for both: smaller errors at the same steps, several times slower)
#
# What the engine does on its own:
#   state grids     a small pilot simulation gives the values reached by each state field at each date. A field that takes
#                   few values (a flag, a number of missed coupons, a reset quantity) gets exactly those, others get
#                   nState points (a past fixing: nState points of the asset grid). The grids change with the date: a reset
#                   or not yet used field costs nothing.
#   discontinuities above(m, a, b) is averaged over the cell of S, also when the level depends on the state.
#   touch rules     monitored continuously: the outcome of the rule is imposed beyond the level, at every stage of :RKG2 (the
#                   scheme used in one dimension) or :HV. The level is on the grid if there is room for it,
#                   otherwise the value at the last node before the level is interpolated from the outcome at the level. If two rules hold at a node, the first one applies.
#   choices         the largest (or smallest) of the values of the options, an early exercise is a choice between two.
#   similarity      a field that only matters through S / field (the previous fixing of a cliquet) needs no grid when the
#                   model is homogeneous in S (Black, Heston). This is tested on the rules, not assumed.
#
# A BackwardScript (explicit action on the matrix V(S, Q)) is priced by the same solver.
module PathPDE

import ForwardDiff
import ForwardDiff: Dual, value, partials
using Random: Xoshiro
using Distributions: NoncentralChisq, quantile
import ..PathLib
import ..PathLib: Product, Bermudan, PathMarket, Digital, compileProduct, initState, effects, _setsOf, _survive, PayEffect,
    TerminateEffect, TouchRule, ChoiceRule, periods, levelAt, on, indicator, validate
import ..FDM: BackwardScript, ScriptEvent, initRKGCoeffsFromExplicitStepSize, conditionedVariance,
    PartialExponentialFittingConditioner, SmoothlyDeformedGrid, UniformGrid, makeArray, stepVariance
import ..TermStructure: ConstantBlackModel, TSBlackModel, LocalVolatilityModel, HestonModel, CapitalizedDividend, discountFactor,
    forward, varianceByLogmoneyness

export priceBackward, BackwardResult

const Model1D = Union{ConstantBlackModel,TSBlackModel,LocalVolatilityModel}

_df(m, t) = discountFactor(m, t)
_df(m::HestonModel, t) = discountFactor(m.discountCurve, t)
_growth(m, t) = forward(m, 1.0, t)
_growth(m::HestonModel, t) = 1 / discountFactor(m.driftCurve, t)
_isHomogeneous(::Union{ConstantBlackModel,TSBlackModel,HestonModel}) = true
_isHomogeneous(m) = false

# The grids of a product: asset, variance, states before each entry, similarity and largest time step. The other fields identify
# the product they are made for.
struct BackwardGrids{G}
    spot::Float64
    S::Vector{Float64}
    V::Vector{Float64}
    iS0::Int
    iV0::Int
    states::G
    reduced::Int
    dtMax::Float64
    names::Tuple
    entries::Vector{Tuple{Float64,Int}}
    touches::Vector{Tuple{Float64,Symbol,Float64,Float64}}
end
Base.show(io::IO, g::BackwardGrids) = print(io, "BackwardGrids(", length(g.S), " asset points, ", length(g.V), " variance points)")

"""
    BackwardResult

`price`, `delta`, `gamma` at the spot, the `values` at time 0 on the asset grid `S` (initial state, and initial variance under
Heston), `grids` to price again on the same grids (see [`priceBackward`](@ref)), and the size of the problem: `nStates` the
largest number of states, `nSteps` the number of time steps, `reduced` the state field removed by similarity (or `nothing`).
"""
struct BackwardResult
    price::Float64
    delta::Float64
    gamma::Float64
    S::Vector{Float64}
    values::Vector{Float64}
    nStates::Int
    nSteps::Int
    reduced::Union{Nothing,Symbol}
    grids::Union{Nothing,BackwardGrids}
end
Base.show(io::IO, r::BackwardResult) = print(io, "BackwardResult(price=", r.price, ", delta=", r.delta, ", gamma=", r.gamma,
    ", ", length(r.S), " asset points, ", r.nStates, " states, ", r.nSteps, " steps",
    r.reduced === nothing ? ")" : ", similarity in $(r.reduced))")

# ---- cell average of the indicator ----

# The asset carries its derivative (a dual number), so the argument x of the indicator gives the position of its zero in the
# cell [S - down, S + up], and the average of 1{x >= 0} over the cell, whatever the quantity compared.
struct CellAverage
    down::Float64
    up::Float64
end
@inline function PathLib.indicator(c::CellAverage, x::Dual)
    v, slope = value(x), partials(x, 1)
    iszero(slope) && return v >= 0 ? 1.0 : 0.0
    zero = -v / slope                       # offset of the discontinuity from the node
    above = slope > 0 ? c.up - zero : zero + c.down
    return clamp(above / (c.up + c.down), 0.0, 1.0)
end
PathLib.indicator(::CellAverage, x::Real) = x >= 0 ? 1.0 : 0.0

# ---- operators ----

# The generator L of V_t + L V = 0 on the grids. An array of values is U[q, i, j]: state, asset, variance. The state is the
# fastest index: the coefficients do not depend on it, so the loops on q are vectorized.
struct Operator1D
    dl::Vector{Float64}
    d::Vector{Float64}
    du::Vector{Float64}
    l::Vector{Float64}      # factorization of I - c L (TR-BDF2)
    ip::Vector{Float64}
    c::Float64
    dt::Float64
    λ::Float64              # bound of the spectral radius
end

# c[k][i, j], k the position in the 3 x 3 stencil (asset fastest)
struct Operator2D
    c::NTuple{9,Matrix{Float64}}
    a1::NTuple{3,Matrix{Float64}}       # the part in the asset, with half of the discounting (lower, diagonal, upper)
    a2::NTuple{3,Vector{Float64}}       # the part in the variance, with the other half
    dt::Float64
    λ::Float64
end

const TRBDF2_GAMMA = 2 - sqrt(2)

# three-point weights of a second derivative times a/2 and of a first derivative times b, exponentially fitted if needed
@inline function _weights(a, b, x, hm, hp)
    a = conditionedVariance(PartialExponentialFittingConditioner(), a, b, x, hm, hp)
    lo = (a - b * hp) / (hm * (hm + hp))
    hi = (a + b * hm) / (hp * (hm + hp))
    return lo, -(lo + hi), hi
end

_localVariance!(σ2, m, S, spot, t0, t1) = (σ2 .= stepVariance(m, spot, S, t0, t1))

function _rates(m, t0, t1)
    dt = t1 - t0
    return log(_df(m, t0) / _df(m, t1)) / dt, log(_growth(m, t1) / _growth(m, t0)) / dt
end
_close(a, b) = abs(a - b) <= 1e-11 * (1 + abs(b))

struct Space{M}
    model::M
    spot::Float64
    S::Vector{Float64}
    V::Vector{Float64}      # variance grid, one point in one dimension
    iS0::Int
    iV0::Int
end

function makeOperator(sp::Space{<:Model1D}, t0, t1, previous)
    S, m = sp.S, sp.model
    n, dt = length(S), t1 - t0
    r, μ = _rates(m, t0, t1)
    σ2 = _localVariance!(zeros(n), m, S, sp.spot, t0, t1)
    if previous !== nothing && !(m isa LocalVolatilityModel)
        op, key = previous
        all(map(_close, key, (r, μ, σ2[1]))) && abs(op.dt - dt) < 1e-11 && return previous
    end
    dl, d, du = zeros(n), zeros(n), zeros(n)
    for i in 2:n-1
        dl[i], d[i], du[i] = _weights(σ2[i] * S[i]^2, μ * S[i], S[i], S[i] - S[i-1], S[i+1] - S[i])
        d[i] -= r
    end
    du[1] = μ * S[1] / (S[2] - S[1])                # linear at the ends
    d[1] = -du[1] - r
    dl[n] = -μ * S[n] / (S[n] - S[n-1])
    d[n] = -dl[n] - r
    c = TRBDF2_GAMMA * dt / 2
    l, ip = zeros(n), zeros(n)
    ip[1] = 1 / (1 - c * d[1])
    for i in 2:n
        l[i] = -c * dl[i] * ip[i-1]
        ip[i] = 1 / (1 - c * d[i] + l[i] * c * du[i-1])
    end
    λ = maximum(abs(dl[i]) + abs(d[i]) + abs(du[i]) for i in 1:n)
    return Operator1D(dl, d, du, l, ip, c, dt, λ), (r, μ, σ2[1])
end

function makeOperator(sp::Space{<:HestonModel}, t0, t1, previous)
    S, V, m = sp.S, sp.V, sp.model
    dt = t1 - t0
    r, μ = _rates(m, t0, t1)
    if previous !== nothing
        op, key = previous
        # the operator does not depend on the time step
        all(map(_close, key, (r, μ))) && return (abs(op.dt - dt) < 1e-11 ? op : Operator2D(op.c, op.a1, op.a2, dt, op.λ)), key
    end
    nS, nV = length(S), length(V)
    c = ntuple(_ -> zeros(nS, nV), 9)
    a1, a2 = ntuple(_ -> zeros(nS, nV), 3), ntuple(_ -> zeros(nV), 3)
    for j in 1:nV
        v = V[j]
        drift = m.κ * (m.θ - v)
        wv = if j == 1
            (0.0, -drift / (V[2] - V[1]), drift / (V[2] - V[1]))
        elseif j == nV
            (-drift / (V[j] - V[j-1]), drift / (V[j] - V[j-1]), 0.0)
        else
            _weights(m.σ^2 * v, drift, v, V[j] - V[j-1], V[j+1] - V[j])
        end
        for k in 1:3
            a2[k][j] = wv[k] - (k == 2 ? r / 2 : 0.0)
        end
        for i in 1:nS
            ws = if i == 1
                (0.0, -μ * S[1] / (S[2] - S[1]), μ * S[1] / (S[2] - S[1]))
            elseif i == nS
                (-μ * S[i] / (S[i] - S[i-1]), μ * S[i] / (S[i] - S[i-1]), 0.0)
            else
                _weights(v * S[i]^2, μ * S[i], S[i], S[i] - S[i-1], S[i+1] - S[i])
            end
            for k in 1:3
                c[3+k][i, j] += ws[k]
                c[3k-1][i, j] += wv[k]
                a1[k][i, j] = ws[k] - (k == 2 ? r / 2 : 0.0)
            end
            c[5][i, j] -= r
            if 1 < i < nS && 1 < j < nV
                ds = _weights(0.0, 1.0, S[i], Val(:central), S[i] - S[i-1], S[i+1] - S[i])
                dv = _weights(0.0, 1.0, v, Val(:central), V[j] - V[j-1], V[j+1] - V[j])
                x = m.ρ * m.σ * v * S[i]
                for kv in 1:3, ks in 1:3
                    c[3(kv-1)+ks][i, j] += x * ds[ks] * dv[kv]
                end
            end
        end
    end
    λ = maximum(sum(abs(c[k][i, j]) for k in 1:9) for i in 1:nS, j in 1:nV)
    return Operator2D(c, a1, a2, dt, λ), (r, μ)
end
@inline function _weights(a, b, x, ::Val{:central}, hm, hp)
    lo = -b * hp / (hm * (hm + hp))
    hi = b * hm / (hp * (hm + hp))
    return lo, -(lo + hi), hi
end

# Y = a X + b Z + c U + e W + h L X, W = L U computed once per step (explicitFirst!)
@inline _index(q, i, j, nq, nS) = q + nq * (i - 1 + nS * (j - 1))

function applyL!(Y, op::Operator1D, X, Z, U, W, a, b, c, e, h, nq, nS, nV)
    @inbounds for i in 1:nS
        lo, di, up = h * op.dl[i], h * op.d[i] + a, h * op.du[i]
        k0 = nq * (i - 1)
        km, kp = i > 1 ? k0 - nq : k0, i < nS ? k0 + nq : k0        # the coefficient is zero at the ends
        @simd ivdep for q in 1:nq
            Y[k0+q] = lo * X[km+q] + di * X[k0+q] + up * X[kp+q] + b * Z[k0+q] + c * U[k0+q] + e * W[k0+q]
        end
    end
    return Y
end

function applyL!(Y, op::Operator2D, X, Z, U, W, a, b, c, e, h, nq, nS, nV)
    C = op.c
    nl = nq * nS
    @inbounds for j in 1:nV
        dm, dp = j > 1 ? nl : 0, j < nV ? nl : 0
        if nq == 1                  # vectorized on the asset
            kj = nS * (j - 1)
            for i in (1, nS)
                _node!(Y, C, X, Z, U, W, a, b, c, e, h, kj + i, kj + i, i > 1 ? 1 : 0, i < nS ? 1 : 0, dm, dp)
            end
            @simd ivdep for i in 2:nS-1
                _node!(Y, C, X, Z, U, W, a, b, c, e, h, kj + i, kj + i, 1, 1, dm, dp)
            end
        else
            for i in 1:nS
                n = i + nS * (j - 1)
                k0 = nq * (n - 1)
                sm, sp = i > 1 ? nq : 0, i < nS ? nq : 0
                w = ntuple(s -> h * C[s][n], Val(9))
                @simd ivdep for q in 1:nq
                    k = k0 + q
                    Y[k] = a * X[k] + b * Z[k] + c * U[k] + e * W[k] +
                           w[1] * X[k-dm-sm] + w[2] * X[k-dm] + w[3] * X[k-dm+sp] +
                           w[4] * X[k-sm] + w[5] * X[k] + w[6] * X[k+sp] +
                           w[7] * X[k+dp-sm] + w[8] * X[k+dp] + w[9] * X[k+dp+sp]
                end
            end
        end
    end
    return Y
end
@inline function _node!(Y, C, X, Z, U, W, a, b, c, e, h, k, n, sm, sp, dm, dp)
    @inbounds Y[k] = a * X[k] + b * Z[k] + c * U[k] + e * W[k] + h * (
        C[1][n] * X[k-dm-sm] + C[2][n] * X[k-dm] + C[3][n] * X[k-dm+sp] +
        C[4][n] * X[k-sm] + C[5][n] * X[k] + C[6][n] * X[k+sp] +
        C[7][n] * X[k+dp-sm] + C[8][n] * X[k+dp] + C[9][n] * X[k+dp+sp])
    return nothing
end

# ---- time steps ----

struct StepWork
    A::Vector{Float64}
    B::Vector{Float64}
    C::Vector{Float64}
    W::Vector{Float64}
    D::Vector{Float64}      # start of the ADI steps, allocated when used
end
StepWork(n::Int) = StepWork(zeros(n), zeros(n), zeros(n), zeros(n), Float64[])

struct RKGCoefficients
    s::Int
    a::Vector{Float64}
    b::Vector{Float64}
    w1::Float64
end
# the number of stages follows from the step and from the operator of this step
function RKGCoefficients(op)
    s, a, b, _, w1 = initRKGCoeffsFromExplicitStepSize(2 / op.λ, op.dt)
    s >= 3 && return RKGCoefficients(s, a, b, w1)
    s, a, b, _, w1 = initRKGCoeffsFromExplicitStepSize(2 / op.λ, op.dt; stages=3)
    return RKGCoefficients(s, a, b, w1)
end

# second-order Runge-Kutta-Gegenbauer step (α = 3/2): U is replaced by its value one step earlier
function step!(U, wk::StepWork, op, rk::RKGCoefficients, nq, nS, nV, links, kStep, first)
    a, b, s = rk.a, rk.b, rk.s
    Y0, Y1, Y2, W = wk.A, wk.B, wk.C, wk.W
    n = nq * nS * nV
    applyL!(W, op, U, U, U, U, 0.0, 0.0, 0.0, 0.0, op.dt, nq, nS, nV)          # dt L U
    μ1 = 3 * b[2] / b[1] * rk.w1
    @inbounds @simd for k in 1:n
        Y0[k] = U[k]
        Y1[k] = U[k] + μ1 * W[k]
    end
    impose!(Y1, links, kStep, rk.w1, first, nq, nS, nV)
    for j in 2:s
        μ = (2j + 1) * b[j+1] / (j * b[j])
        ν = -(j + 1) * b[j+1] / (j * b[j-1])
        μt = μ * rk.w1
        applyL!(Y2, op, Y1, Y0, U, W, μ, ν, 1 - μ - ν, -a[j] * μt, μt * op.dt, nq, nS, nV)
        impose!(Y2, links, kStep, (j + 4) * (j - 1) / ((s + 4) * (s - 1)), first, nq, nS, nV)
        Y0, Y1, Y2 = Y1, Y2, Y0
    end
    copyto!(U, 1, Y1, 1, n)
    return U
end

# TR-BDF2 step: the two stages share the factorized matrix
function step!(U, wk::StepWork, op::Operator1D, ::Nothing, nq, nS, nV, links, kStep, first)
    X = wk.A
    applyL!(X, op, U, U, U, U, 1.0, 0.0, 0.0, 0.0, op.c, nq, nS, nV)
    _solve!(X, op, nq, nS)
    γ = TRBDF2_GAMMA
    f, g = 1 / (γ * (2 - γ)), (1 - γ)^2 / (γ * (2 - γ))
    @inbounds @simd for k in 1:nq*nS
        U[k] = f * X[k] - g * U[k]
    end
    return _solve!(U, op, nq, nS)
end
function _solve!(X, op::Operator1D, nq, nS)
    l, ip, c = op.l, op.ip, op.c
    @inbounds for i in 2:nS
        k, li = nq * (i - 1), l[i]
        @simd ivdep for q in 1:nq
            X[k+q] -= li * X[k-nq+q]
        end
    end
    k = nq * (nS - 1)
    @inbounds @simd for q in 1:nq
        X[k+q] *= ip[nS]
    end
    @inbounds for i in nS-1:-1:1
        k, u, p = nq * (i - 1), c * op.du[i], ip[i]
        @simd ivdep for q in 1:nq
            X[k+q] = (X[k+q] + u * X[k+nq+q]) * p
        end
    end
    return X
end

# ---- a rule at a date, or at a level ----

struct EntryContext{M,K,D}
    sp::Space{M}
    before::NTuple{D,Vector{Float64}}   # state grids before and after the date
    after::NTuple{D,Vector{Float64}}
    names::Val{K}
    reduced::Int                        # state field removed by similarity, 0 if none
end

# ---- continuous monitoring ----

# The values imposed on the nodes beyond the touch levels: V[q, i] = cash + Σ w V[idx, i]. The cash is given at the ends of the
# steps, and interpolated at the stages. The nodes are ordered such that the values used are already imposed.
# A level between two nodes: the last node before it is interpolated between its other neighbour and the outcome at the level.
struct Links
    q::Vector{Int}
    i::Vector{Int}
    first::Vector{Int}          # range of idx and w of each node (the next one starts at first[l+1])
    idx::Vector{Int}            # state and asset node of the values used
    is::Vector{Int}
    w::Vector{Float64}
    cash::Matrix{Float64}       # node, end of step (1 is the end of the interval)
    near::Vector{Tuple{Int,Float64}}    # neighbour of the same state and its weight, (0, 0.0) if none. Also among the idx.
    linked::Bool                # some values come from another state
end
hasStates(l::Links) = l.linked
hasStates(::Nothing) = false
impose!(Y, ::Nothing, args...) = Y
function impose!(Y, l::Links, kStep, θ, first, nq, nS, nV)
    # without links between states, the nodes are sorted by state: only those of this chunk
    range = hasStates(l) ? eachindex(l.q) : searchsortedfirst(l.q, first + 1):searchsortedlast(l.q, first + nq)
    @inbounds for k in range
        cash = (1 - θ) * l.cash[k, kStep] + θ * l.cash[k, kStep+1]
        for j in 1:nV
            v = cash
            for r in l.first[k]:l.first[k+1]-1
                v += l.w[r] * Y[_index(l.idx[r] - first, l.is[r], j, nq, nS)]
            end
            Y[_index(l.q[k] - first, l.i[k], j, nq, nS)] = v
        end
    end
    return Y
end

const isBeyond = PathLib._isBeyond

const LinkNode = NamedTuple{(:q, :i, :idx, :is, :w, :cash, :near),Tuple{Int,Int,Vector{Int},Vector{Int},Vector{Float64},Vector{Float64},Tuple{Int,Float64}}}

function makeLinks(touches, sp::Space, grids::NTuple{D,Vector{Float64}}, names::Val{K}, t0, t1, nSteps) where {D,K}
    active = [(r, levelAt(r, (t0 + t1) / 2)) for r in touches if levelAt(r, (t0 + t1) / 2) !== nothing]
    isempty(active) && return nothing
    cx = EntryContext(sp, grids, grids, names, 0)
    times = [k == nSteps ? t0 : t1 - k * (t1 - t0) / nSteps for k in 0:nSteps]
    dfs = [Discount(sp.model, t) for t in times]
    nodes = LinkNode[]
    taken = falses(prod_(map(length, grids)), length(sp.S))
    for (r, level) in active                    # the first rule applies where two of them hold
        _linkNodes!(nodes, taken, r.f, r, level, cx, times, dfs, false)
    end
    for (r, level) in active
        _linkNodes!(nodes, taken, r.f, r, level, cx, times, dfs, true)
    end
    isempty(nodes) && return nothing
    linked = any(x -> any(!=(x.q), x.idx), nodes)
    nodes = linked ? _ordered(nodes) : sort!(nodes; by=x -> x.q)
    first = cumsum(vcat(1, [length(x.idx) for x in nodes]))
    return Links([x.q for x in nodes], [x.i for x in nodes], first, reduce(vcat, [x.idx for x in nodes]), reduce(vcat, [x.is for x in nodes]),
        reduce(vcat, [x.w for x in nodes]), Float64[nodes[l].cash[k] for l in eachindex(nodes), k in eachindex(times)], [x.near for x in nodes], linked)
end

# The nodes imposed by one rule: those beyond the level, or (atLevel) the last one before it when no node is on the level.
function _linkNodes!(nodes, taken, f::F, r, level, cx::EntryContext{M,K,D}, times, dfs, atLevel) where {F,M,K,D}
    S = cx.sp.S
    nS = length(S)
    if atLevel
        S[1] < level < S[nS] || return
        any(x -> abs(x - level) <= 1e-10 * level, S) && return
        i, near = r.dir === :up ? (l = searchsortedlast(S, level); (l, l - 1)) : (l = searchsortedfirst(S, level); (l, l + 1))
        1 <= near <= nS || return
        a = (S[i] - S[near]) / (level - S[near])        # weight of the level
        targets = i:i
    else
        a, near, targets = 1.0, 0, (i for i in 1:nS if isBeyond(r.dir, level, S[i]))
    end
    idx, is, w = zeros(Int, 3^(D + 1)), zeros(Int, 3^(D + 1)), zeros(3^(D + 1))
    for (q, I) in enumerate(CartesianIndices(map(length, cx.before)))
        st = NamedTuple{K}(ntuple(d -> cx.before[d][I[d]], Val(D)))
        for i in targets
            taken[q, i] && continue
            s = atLevel ? level : S[i]
            outcome(k) = _outcome(effects(f(st, PathMarket(Digital(), (s,), (cx.sp.spot,), (t=times[k], tp=times[k] + r.lag, j=1, last=false), ()))),
                st, times[k], dfs[k])
            new, cash, live = outcome(1)
            new == st && live == 1 && cash == 0 && continue         # the rule does nothing in this state
            n = live == 0 ? 0 : _nodes!(idx, is, w, cx, values(new), i, s)
            keep = [k for k in 1:n if w[k] != 0]
            q in idx[keep] && error("a touch rule must terminate, or move to another state (state $st)")
            node = (q=q, i=i, idx=idx[keep], is=is[keep], w=a * live .* w[keep], cash=[a * outcome(k)[2] for k in eachindex(times)],
                near=atLevel ? (near, 1 - a) : (0, 0.0))
            if atLevel
                push!(node.idx, q); push!(node.is, near); push!(node.w, 1 - a)
            end
            push!(nodes, node)
            taken[q, i] = true
        end
    end
end
# each node after the imposed nodes it depends on
function _ordered(nodes)
    out = similar(nodes, 0)
    waiting = Set((x.q, x.i) for x in nodes)
    while length(out) < length(nodes)
        ready = [x for x in nodes if (x.q, x.i) in waiting && !any(p -> p in waiting, zip(x.idx, x.is))]
        isempty(ready) && error("the touch rules move between states in a cycle")
        append!(out, ready)
        foreach(x -> delete!(waiting, (x.q, x.i)), ready)
    end
    return out
end

# ---- ADI steps (Hundsdorfer-Verwer), with the values imposed by the touch rules ----

# The states solved together in the direction of the asset: those with the same imposed nodes, after the states that give them
# their values. The rows of the imposed nodes are those of the identity, or of the interpolation with a neighbour.
struct StateBatch
    ranges::Vector{UnitRange{Int}}
    nodes::Vector{Int}                  # positions in Links
    imposed::Vector{Tuple{Int,Int,Float64}}     # asset node, neighbour and its weight
end

# Nothing if two states depend on each other, at different levels: they would have to be solved together.
stateBatches(::Nothing, nQ, nS) = [StateBatch([1:nQ], Int[], Tuple{Int,Int,Float64}[])]
function stateBatches(l::Links, nQ, nS)
    nodes = [Int[] for _ in 1:nQ]
    foreach(k -> push!(nodes[l.q[k]], k), eachindex(l.q))
    needs(q) = Iterators.flatten((l.idx[r] for r in l.first[k]:l.first[k+1]-1 if l.idx[r] != q) for k in nodes[q])
    rank = zeros(Int, nQ)               # -1 when being visited
    function visit(q)
        rank[q] > 0 && return true
        rank[q] < 0 && return false
        rank[q] = -1
        all(visit, needs(q)) || return false
        rank[q] = 1 + maximum(p -> rank[p], needs(q); init=0)
        return true
    end
    all(visit, 1:nQ) || return nothing
    groups = Dict{Tuple{Int,Vector{Tuple{Int,Int,Float64}}},Vector{Int}}()
    for q in 1:nQ
        push!(get!(groups, (rank[q], sort([(l.i[k], l.near[k]...) for k in nodes[q]])), Int[]), q)
    end
    out = StateBatch[]
    for g in sort!(collect(keys(groups)))
        qs, ranges = groups[g], UnitRange{Int}[]
        for q in qs
            !isempty(ranges) && last(ranges[end]) == q - 1 ? (ranges[end] = first(ranges[end]):q) : push!(ranges, q:q)
        end
        push!(out, StateBatch(ranges, reduce(vcat, nodes[qs]), g[2]))
    end
    return out
end

# factors of I - a A1 for each batch, and of I - a A2
struct ADIStep
    a::Float64
    batches::Vector{StateBatch}
    factors::Vector{NTuple{3,Matrix{Float64}}}
    l::Vector{Float64}
    ip::Vector{Float64}
    u::Vector{Float64}
end
const HV_THETA = 1 - sqrt(2) / 2

function _factorize!(l, ip, u, lo, di, up, a, imposed=())
    n = length(di)
    m = 1                               # the imposed nodes are sorted
    @inbounds for i in 1:n
        x, y, z = -a * lo[i], 1 - a * di[i], -a * up[i]
        if m <= length(imposed) && imposed[m][1] == i
            _, near, w = imposed[m]
            x, y, z = near == i - 1 ? -w : 0.0, 1.0, near == i + 1 ? -w : 0.0
            m += 1
        end
        l[i] = i == 1 ? 0.0 : x * ip[i-1]
        ip[i] = 1 / (y - (i == 1 ? 0.0 : l[i] * u[i-1]))
        u[i] = i == n ? 0.0 : z
    end
end
function ADIStep(op::Operator2D, batches)
    nS, nV = size(op.a1[1])
    a = HV_THETA * op.dt
    factors = map(batches) do b
        f = ntuple(_ -> zeros(nS, nV), 3)
        for j in 1:nV
            _factorize!((@view(x[:, j]) for x in f)..., (@view(x[:, j]) for x in op.a1)..., a, b.imposed)
        end
        f
    end
    l, ip, u = zeros(nV), zeros(nV), zeros(nV)
    _factorize!(l, ip, u, op.a2..., a)
    return ADIStep(a, batches, factors, l, ip, u)
end
function _adiSteps(ops, batches)
    steps = ADIStep[]
    for k in eachindex(ops)
        push!(steps, k > 1 && ops[k].c === ops[k-1].c && ops[k].dt == ops[k-1].dt ? steps[end] : ADIStep(ops[k], batches))
    end
    return steps
end

# Y ← (I - a A1)⁻¹ (Y - a A1 X) on the free nodes, the outcome of the touch rules on the others
function _solveAsset!(Y, X, op, s::ADIStep, links, kStep, first, nq, nS, nV)
    lo, di, up = op.a1
    a = s.a
    @inbounds for j in 1:nV, i in 1:nS
        n = i + nS * (j - 1)
        k0 = nq * (n - 1)
        km, kp = i > 1 ? k0 - nq : k0, i < nS ? k0 + nq : k0
        wl, wd, wu = a * lo[n], a * di[n], a * up[n]
        @simd ivdep for q in 1:nq
            Y[k0+q] -= wl * X[km+q] + wd * X[k0+q] + wu * X[kp+q]
        end
    end
    for (b, (l, ip, u)) in zip(s.batches, s.factors)
        isempty(b.nodes) || _imposeNodes!(Y, links, b.nodes, kStep, first, nq, nS, nV)
        for range in b.ranges
            qs = max(range[1] - first, 1):min(range[end] - first, nq)
            isempty(qs) && continue
            @inbounds for j in 1:nV
                m = nS * (j - 1)
                for i in 2:nS
                    k, w = nq * (m + i - 1), l[m+i]
                    @simd ivdep for q in qs
                        Y[k+q] -= w * Y[k-nq+q]
                    end
                end
                k, p = nq * (m + nS - 1), ip[m+nS]
                @simd ivdep for q in qs
                    Y[k+q] *= p
                end
                for i in nS-1:-1:1
                    k, w, p = nq * (m + i - 1), u[m+i], ip[m+i]
                    @simd ivdep for q in qs
                        Y[k+q] = (Y[k+q] - w * Y[k+nq+q]) * p
                    end
                end
            end
        end
    end
    return Y
end
# at the end of the step: all the stages of the scheme are approximations there
function _imposeNodes!(Y, l::Links, nodes, kStep, first, nq, nS, nV)
    @inbounds for k in nodes
        q = l.q[k] - first
        1 <= q <= nq || continue
        for j in 1:nV
            v = l.cash[k, kStep+1]
            for r in l.first[k]:l.first[k+1]-1
                l.idx[r] == l.q[k] || (v += l.w[r] * Y[_index(l.idx[r] - first, l.is[r], j, nq, nS)])
            end
            Y[_index(q, l.i[k], j, nq, nS)] = v
        end
    end
end

# Y ← (I - a A2)⁻¹ (Y - a A2 X), then the outcome of the touch rules
function _solveVariance!(Y, X, op, s::ADIStep, links, kStep, first, nq, nS, nV)
    lo, di, up = op.a2
    n, a = nq * nS, s.a
    @inbounds for j in 1:nV
        k0 = n * (j - 1)
        km, kp = j > 1 ? k0 - n : k0, j < nV ? k0 + n : k0
        wl, wd, wu, l = a * lo[j], a * di[j], a * up[j], s.l[j]
        @simd ivdep for q in 1:n
            Y[k0+q] -= wl * X[km+q] + wd * X[k0+q] + wu * X[kp+q] + l * Y[km+q]
        end
    end
    @inbounds for j in nV:-1:1
        k0, u, p = n * (j - 1), s.u[j], s.ip[j]
        kp = j < nV ? k0 + n : k0
        @simd ivdep for q in 1:n
            Y[k0+q] = (Y[k0+q] - u * Y[kp+q]) * p
        end
    end
    return impose!(Y, links, kStep, 1.0, first, nq, nS, nV)
end

# Hundsdorfer-Verwer step with θ = 1 - √2/2: in one dimension, the damping of TR-BDF2
function step!(U, wk::StepWork, op::Operator2D, s::ADIStep, nq, nS, nV, links, kStep, first)
    Y0, Y, Z, W = wk.A, wk.B, wk.C, wk.W
    n = nq * nS * nV
    applyL!(W, op, U, U, U, U, 0.0, 0.0, 0.0, 0.0, op.dt, nq, nS, nV)          # dt L U
    @inbounds @simd for k in 1:n
        Y0[k] = U[k] + W[k]
        Y[k] = Y0[k]
    end
    _solveAsset!(Y, U, op, s, links, kStep, first, nq, nS, nV)
    _solveVariance!(Y, U, op, s, links, kStep, first, nq, nS, nV)
    applyL!(Z, op, Y, Y0, U, W, 0.0, 1.0, 0.0, -0.5, op.dt / 2, nq, nS, nV)    # Y0 + dt (L Y - L U) / 2
    _solveAsset!(Z, Y, op, s, links, kStep, first, nq, nS, nV)
    _solveVariance!(Z, Y, op, s, links, kStep, first, nq, nS, nV)
    copyto!(U, 1, Z, 1, n)
    return U
end

# The first step after a date: with R the step, R + (I - R)³/8. The factor of R is close to -1 for the modes that a discontinuity
# excites (it oscillates in gamma), and the filter sends it to 0. The change is of third order in the step for a smooth solution.
function _startStep!(U, wk::StepWork, op::Operator2D, s::ADIStep, nq, nS, nV, links, kStep, first)
    n = nq * nS * nV
    length(wk.D) >= n || resize!(wk.D, n)
    D = wk.D
    @inbounds @simd for k in 1:n
        D[k] = U[k] / 8
    end
    for c in (5 / 8, 3 / 8, -1 / 8)
        step!(U, wk, op, s, nq, nS, nV, links, kStep, first)
        @inbounds @simd for k in 1:n
            D[k] += c * U[k]
        end
    end
    copyto!(U, 1, D, 1, n)
    return impose!(U, links, kStep, 1.0, first, nq, nS, nV)
end

const CHUNK = 16        # states marched together

# From t1 back to t0. The states are independent: a task takes a few of them through all the steps.
# links(t0, t1, n) gives the values imposed by the touch rules on the interval, or nothing.
function march!(U::Array{Float64,3}, sp::Space, t0, t1, dtMax, scheme, cache::Ref, parallel::Bool, links=(t0, t1, n) -> nothing)
    t1 - t0 < 1e-10 && return 0
    n = max(1, ceil(Int, (t1 - t0) / dtMax - 1e-9))
    dt = (t1 - t0) / n
    prev = cache[]
    ops = map(1:n) do k
        prev = makeOperator(sp, k == n ? t0 : t1 - k * dt, t1 - (k - 1) * dt, prev)
        prev[1]
    end
    cache[] = prev
    ls = links(t0, t1, n)
    # the explicit scheme when the touch rules link two states both ways
    batches = scheme === :HV ? stateBatches(ls, size(U, 1), size(U, 2)) : nothing
    steps = batches !== nothing ? _adiSteps(ops, batches) : scheme === :TRBDF2 ? fill(nothing, n) : _stages(ops)
    _march!(U, ops, steps, parallel, ls)
    return n
end
function _stages(ops)
    rks = RKGCoefficients[]
    for k in eachindex(ops)
        push!(rks, k > 1 && ops[k].λ == ops[k-1].λ && ops[k].dt == ops[k-1].dt ? rks[end] : RKGCoefficients(ops[k]))
    end
    return rks
end
function _march!(U, ops, rks, parallel, links)
    nQ, nS, nV = size(U)
    chunk = hasStates(links) ? nQ : CHUNK         # linked states are marched together
    nc = cld(nQ, chunk)
    counter = Threads.Atomic{Int}(0)
    work() = begin
        wk = StepWork(min(nQ, chunk) * nS * nV)
        X = zeros(min(nQ, chunk) * nS * nV)
        while (c = Threads.atomic_add!(counter, 1) + 1) <= nc
            first = (c - 1) * chunk
            _marchStates!(U, X, wk, ops, rks, first, min(chunk, nQ - first), nS, nV, links)
        end
    end
    _run(work, parallel ? min(nc, Threads.nthreads()) : 1)
    return U
end
_startStep!(X, wk, op, s, args...) = step!(X, wk, op, s, args...)
function _marchStates!(U, X, wk, ops, rks, first, nq, nS, nV, links)
    @inbounds for j in 1:nV, i in 1:nS, q in 1:nq
        X[_index(q, i, j, nq, nS)] = U[first+q, i, j]
    end
    impose!(X, links, 1, 0.0, first, nq, nS, nV)
    for k in eachindex(ops)
        (k == 1 ? _startStep! : step!)(X, wk, ops[k], rks[k], nq, nS, nV, links, k, first)
    end
    @inbounds for j in 1:nV, i in 1:nS, q in 1:nq
        U[first+q, i, j] = X[_index(q, i, j, nq, nS)]
    end
end
function _run(work, nTasks)
    nTasks <= 1 && return work()
    @sync for _ in 1:nTasks
        Threads.@spawn work()
    end
end

# ---- interpolation ----

# first node, number of nodes and weights: quadratic around the nearest node, linear outside of the grid
@inline function stencil(g::Vector{Float64}, x::Float64)
    n = length(g)
    n == 1 && return 1, 1, (1.0, 0.0, 0.0)
    @inbounds begin
        if n == 2 || x <= g[1] || x >= g[n]
            j = x >= g[n] ? n - 1 : 1
            w = (x - g[j]) / (g[j+1] - g[j])
            return j, 2, (1 - w, w, 0.0)
        end
        j = searchsortedlast(g, x)
        x - g[j] > g[j+1] - x && (j += 1)
        j = clamp(j, 2, n - 1)
        a, b, c = g[j-1], g[j], g[j+1]
        return j - 1, 3, ((x - b) * (x - c) / ((a - b) * (a - c)), (x - a) * (x - c) / ((b - a) * (b - c)),
            (x - a) * (x - b) / ((c - a) * (c - b)))
    end
end

# ---- rules, backward ----

@inline _outcome(fx::Tuple, st, t, df) = (map(_value, merge(st, _setsOf((;), fx))), _cash(0.0, fx, df), _value(_survive(1.0, fx)))
@inline _value(x::Dual) = value(x)
@inline _value(x::Real) = Float64(x)
@inline _cash(acc, ::Tuple{}, df) = acc
@inline _cash(acc, fx::Tuple, df) = _cash(first(fx) isa PayEffect ? acc + _value(first(fx).amount) * df(first(fx).date) : acc, Base.tail(fx), df)

@inline function _market(::Val{L}, S, i, spot, e, aux) where {L}
    n = length(S)
    down, up = i > 1 ? (S[i] - S[i-1]) / 2 : 0.0, i < n ? (S[i+1] - S[i]) / 2 : 0.0
    s = Dual{Nothing}(S[i], 1.0)
    return PathMarket{L}(CellAverage(down, up), (s,), (Dual{Nothing}(spot, 0.0),), e.t, e.tp, aux, e.j, L)
end

# discount factor from the date of the entry to a payment date, the last one is kept
mutable struct Discount{M}
    model::M
    t::Float64
    dft::Float64
    date::Float64
    df::Float64
end
Discount(model, t) = Discount(model, t, _df(model, t), t, 1.0)
function (d::Discount)(date)
    if date != d.date
        PathLib._isLate(date, d.t) && error("a rule pays at $date, before its own date $(d.t)")
        d.date, d.df = date, _df(d.model, date) / d.dft
    end
    return d.df
end

# An early exercise is a choice of the holder: go on, or take the value and end the product.
struct ExerciseChoice{F}
    f::F
end
@inline (c::ExerciseChoice)(st, m) = (), (PayEffect(m.t, c.f(st, m)[1]), TerminateEffect(1.0))

# the function of an entry, and who chooses
function _ruleOf(rules, exercise, k)
    k > length(rules) && return ExerciseChoice(exercise.f), Val(:holder)
    return rules[k].f, Val(rules[k] isa ChoiceRule ? rules[k].by : :none)
end
@inline _options(out, ::Val{:none}) = (effects(out),)
@inline _options(out, by) = map(effects, out)

# one date of one rule: Vnew on the grids `before` from Vold on the grids `after`
function applyEntry!(Vnew, Vold, cx::EntryContext{M,K,D}, f::F, e, last::Val, by::Val, usesAux::Bool, parallel) where {M,K,D,F}
    nS = length(cx.sp.S)
    counter = Threads.Atomic{Int}(0)
    block = 8
    work() = begin
        idx, is, w = zeros(Int, 3^(D + 1)), zeros(Int, 3^(D + 1)), zeros(3^(D + 1))
        df = Discount(cx.sp.model, e.t)
        while (c = Threads.atomic_add!(counter, 1) + 1) <= cld(nS, block)
            _applyRows!(Vnew, Vold, cx, f, e, last, by, usesAux, (c-1)*block+1:min(c * block, nS), idx, is, w, df)
        end
    end
    _run(work, parallel && size(Vnew, 1) > 1 ? min(cld(nS, block), Threads.nthreads()) : 1)
    return Vnew
end

function _applyRows!(Vnew, Vold, cx::EntryContext{M,K,D}, f::F, e, last, by, usesAux, rows, idx, is, w, df) where {M,K,D,F}
    sp = cx.sp
    nV = length(sp.V)
    shape = CartesianIndices(map(length, cx.before))
    for i in rows, jr in (usesAux ? (1:nV) : (1:1))
        js = usesAux ? (jr:jr) : (1:nV)
        m = _market(last, sp.S, i, sp.spot, e, (sp.V[jr],))
        for (q, I) in enumerate(shape)
            st = NamedTuple{K}(ntuple(d -> @inbounds(cx.before[d][I[d]]), Val(D)))
            _applyOptions!(Vnew, Vold, cx, _options(f(st, m), by), by, true, st, e.t, q, i, js, idx, is, w, df)
        end
    end
end
@inline _best(::Val{:issuer}, a, b) = min(a, b)
@inline _best(by, a, b) = max(a, b)
@inline _applyOptions!(Vnew, Vold, cx, ::Tuple{}, args...) = nothing
@inline function _applyOptions!(Vnew, Vold, cx, options::Tuple, by, isFirst, st, t, q, i, js, idx, is, w, df)
    sp = cx.sp
    new, cash, live = _outcome(first(options), st, t, df)
    n = 0
    if live != 0
        s = cx.reduced == 0 ? sp.S[i] : sp.S[i] * sp.spot / values(new)[cx.reduced]
        n = _nodes!(idx, is, w, cx, values(new), i, s)
    end
    @inbounds for j in js
        acc = 0.0
        for k in 1:n
            acc += w[k] * Vold[idx[k], is[k], j]
        end
        v = cash + live * acc
        Vnew[q, i, j] = isFirst ? v : _best(by, Vnew[q, i, j], v)
    end
    return _applyOptions!(Vnew, Vold, cx, Base.tail(options), by, false, st, t, q, i, js, idx, is, w, df)
end

# nodes and weights of the tensor product stencil at the new state (and at the asset s, when moved by similarity)
@inline function _nodes!(idx, is, w, cx::EntryContext{M,K,D}, new, i, s) where {M,K,D}
    n = 1
    if s == cx.sp.S[i]
        idx[1], is[1], w[1] = 1, i, 1.0
    else
        j, n, ws = stencil(cx.sp.S, s)
        for k in 1:n
            idx[k], is[k], w[k] = 1, j + k - 1, ws[k]
        end
    end
    stride = 1
    @inbounds for d in 1:D
        g = cx.after[d]
        if length(g) > 1
            j, nd, ws = stencil(g, new[d])
            for k in nd:-1:1, p in 1:n
                r = (k - 1) * n + p
                idx[r], is[r], w[r] = idx[p] + (j + k - 2) * stride, is[p], w[p] * ws[k]
            end
            n *= nd
        end
        stride *= length(g)
    end
    return n
end

# ---- pilot simulation and state grids ----

# State of the pilot paths before every entry (and which are alive). One third of the paths have twice the volatility: they
# show the rare values of the discrete fields, and do not enter the ranges of the others.
struct Pilot{ST}
    states::Matrix{ST}          # path, entry
    spots::Matrix{Float64}      # at the date of the entry
    alive::BitMatrix
    isWide::BitVector
end

_v0(m) = 0.0
_v0(m::HestonModel) = m.v0

# The paths of the pilot in x = log S (and v) at the times ts, step first. The draws of a path are consecutive.
function _pilotPaths(m, spot, ts, isWide, dividends)
    n, h = length(ts), diff(vcat(0.0, ts))
    g = [log(_growth(m, ts[k]) / _growth(m, k == 1 ? 0.0 : ts[k-1])) for k in 1:n]
    w(t) = m isa Model1D ? varianceByLogmoneyness(m, 0.0, t) * t : 0.0
    dw = [max(w(ts[k]) - (k == 1 ? 0.0 : w(ts[k-1])), 0.0) for k in 1:n]
    ds = [[(d.isProportional, d.amount) for d in (c.dividend for c in dividends) if (k == 1 ? 0.0 : ts[k-1]) < d.exDate <= ts[k]] for k in 1:n]
    X, V = zeros(n, length(isWide)), zeros(m isa HestonModel ? n : 0, length(isWide))
    _pilotPaths!(X, V, m, spot, h, g, dw, ds, isWide, Xoshiro(20240229))
    return X, V
end
function _pilotPaths!(X, V, m, spot, h, g, dw, ds, isWide, rng)
    for p in axes(X, 2)
        x, v, scale = log(spot), _v0(m), isWide[p] ? 2.0 : 1.0
        for k in axes(X, 1)
            z, zv = scale * randn(rng), scale * randn(rng)
            if m isa HestonModel
                vp = max(v, 0.0)
                x += g[k] - vp * h[k] / 2 + sqrt(vp * h[k]) * (m.ρ * zv + sqrt(1 - m.ρ^2) * z)
                v += m.κ * (m.θ - vp) * h[k] + m.σ * sqrt(vp * h[k]) * zv
                V[k, p] = max(v, 0.0)
            else
                x += g[k] - dw[k] / 2 + sqrt(dw[k]) * z
            end
            for (isProportional, amount) in ds[k]
                x = isProportional ? x + log(1 - amount) : log(max(exp(x) - amount, 1e-6 * spot))
            end
            X[k, p] = x
        end
    end
end

function runPilot(rules, touches, exIndex, st0::ST, entries, model, spot, dividends, nPaths) where {ST}
    ne = length(entries)
    states = Matrix{ST}(undef, nPaths, ne)
    spots = fill(Float64(spot), nPaths, ne)
    alive = falses(nPaths, ne)
    isWide = BitVector(p % 3 == 0 for p in 1:nPaths)
    # steps up to each entry, of 1/50 of the life at most
    hmax = max(entries[end].t / 50, 1e-8)
    ts, stop = Float64[], zeros(Int, ne)
    t = 0.0
    for (k, e) in enumerate(entries)
        n = ceil(Int, (e.t - t) / hmax)
        append!(ts, (t + (e.t - t) * l / n for l in 1:n))
        stop[k], t = length(ts), e.t
    end
    X, V = _pilotPaths(model, spot, ts, isWide, dividends)
    st, live = fill(st0, nPaths), trues(nPaths)
    aux(k, p) = (k == 0 ? max(_v0(model), 0.0) : isempty(V) ? 0.0 : V[k, p],)
    pick = Xoshiro(7)                                           # the options taken
    bias = [rand(pick) for _ in 1:nPaths]
    for (k, e) in enumerate(entries)
        for l in (k == 1 ? 1 : stop[k-1] + 1):stop[k], r in touches
            level = levelAt(r, ((l == 1 ? 0.0 : ts[l-1]) + ts[l]) / 2)
            level === nothing || _pilotTouch!(st, live, r.f, r.dir, level, r.lag, X, l, ts[l], spot, aux)
        end
        for p in 1:nPaths
            states[p, k], alive[p, k] = st[p], live[p]
            stop[k] > 0 && (spots[p, k] = exp(X[stop[k], p]))
        end
        e.k == exIndex || _pilotRule!(st, live, _ruleOf(rules, nothing, e.k)..., e, spots, k, stop[k], spot, aux, pick, bias)
    end
    return Pilot(states, spots, alive, isWide)
end
function _pilotTouch!(st, live, f::F, dir, level, lag, X, l, t, spot, aux::A) where {F,A}
    beyond = dir === :up ? log(level * (1 - 1e-10)) : log(level * (1 + 1e-10))
    for p in eachindex(st)
        live[p] && (dir === :up ? X[l, p] >= beyond : X[l, p] <= beyond) || continue
        m = PathMarket(Digital(), (exp(X[l, p]),), (spot,), t, t + lag, aux(l, p))
        st[p], live[p] = _afterRule(st[p], effects(f(st[p], m)))
    end
end
function _pilotRule!(st, live, f::F, by, e, spots, k, l, spot, aux::A, pick, bias) where {F,A}
    for p in eachindex(st)
        live[p] || continue
        options = _options(f(st[p], PathMarket(Digital(), (spots[p, k],), (spot,), e, aux(l, p))), by)
        n = length(options)
        # a third of the paths always take the same option, the others take the last one with their own probability: the
        # number of times an option is taken is spread over all its values
        c = n == 1 ? 1 : p % 3 == 0 ? 1 + (p ÷ 3) % n : rand(pick) < bias[p] ? n : rand(pick, 1:n-1)
        st[p], live[p] = _afterRule(st[p], options[c])
    end
end
function _afterRule(st::ST, fx) where {ST}
    return convert(ST, map(_value, merge(st, _setsOf((;), fx)))), _survive(1.0, fx) > 0
end

const MAX_DISCRETE = 24     # a field with at most this number of values is discrete

function _distinct(x::Vector{Float64}, nMax)
    s = sort(x)
    tol = 1e-9 * max(abs(s[1]), abs(s[end]), 1e-300)
    out = [s[1]]
    for v in s
        v - out[end] > tol && push!(out, v)
        length(out) > nMax && return nothing
    end
    return out
end

# n points between the extremes, halfway between equally spaced and equally likely, with the likely values on the grid
function _continuousGrid(x::Vector{Float64}, n)
    s = sort(x)
    lo, hi = s[1], s[end]
    m = length(s)
    g = [((lo + (hi - lo) * (k - 1) / (n - 1)) + s[1+round(Int, (m - 1) * (k - 1) / (n - 1))]) / 2 for k in 1:n]
    tol = 1e-9 * max(abs(lo), abs(hi))
    k = 1
    while k <= m
        l = searchsortedlast(s, s[k] + tol)
        if l - k + 1 > 0.02 * m
            i = argmin(abs.(g .- s[k]))
            1 < i < n && (g[i] = s[k])
        end
        k = l + 1
    end
    out = [g[1]]
    for v in g
        v - out[end] > 1e-6 * (hi - lo) && push!(out, v)
    end
    return out
end

_makeGrid(g::AbstractVector, all, usual) = sort(unique(Float64.(collect(g))))
function _makeGrid(n::Integer, all, usual)
    d = _distinct(all, max(MAX_DISCRETE, n))
    d !== nothing && return length(d) <= max(MAX_DISCRETE, n) ? d : collect(range(d[1], d[end], length=n))
    n == 1 && return [sum(usual) / length(usual)]
    lo, hi = extrema(usual)
    return n == 2 ? [lo, hi] : _continuousGrid(usual, n)
end

# Is the field a past fixing: at every entry unchanged, or set to the asset?
function isFixing(pilot::Pilot, d)
    moved = false
    for k in 2:size(pilot.states, 2), p in axes(pilot.states, 1)
        pilot.alive[p, k] || continue
        x, old = pilot.states[p, k][d], pilot.states[p, k-1][d]
        x == pilot.spots[p, k-1] ? (moved |= x != old) : (x == old || return false)
    end
    return moved
end
# n nodes of the asset grid, with its ends and the spot
function _fixingGrid(sp, n)
    a = clamp(round(Int, (n - 1) * (sp.iS0 - 1) / (length(sp.S) - 1)), 1, n - 2)
    return sp.S[unique(vcat(round.(Int, range(1, sp.iS0, length=a + 1)), round.(Int, range(sp.iS0, length(sp.S), length=n - a))))]
end

# grids of the fields before every entry, and the initial state before the first. A past fixing takes its values on the asset
# grid: the paths which start there are all solved, also those the pilot does not reach.
function stateGrids(pilot::Pilot{ST}, st0::ST, sp, spec, reduced) where {ST}
    K = fieldnames(ST)
    ne = size(pilot.states, 2)
    grids = Vector{NTuple{length(K),Vector{Float64}}}(undef, ne)
    grids[1] = Tuple(Float64[v] for v in values(st0))
    fixing = ntuple(d -> d != reduced && spec[d] isa Integer && spec[d] >= 5 && isFixing(pilot, d), length(K))
    for k in 2:ne
        rows = findall(@view pilot.alive[:, k])
        isempty(rows) && (rows = collect(axes(pilot.states, 1)))
        usual = filter(p -> !pilot.isWide[p], rows)
        isempty(usual) && (usual = rows)
        grids[k] = ntuple(length(K)) do d
            d == reduced && return [sp.spot]
            fixing[d] && any(p -> pilot.states[p, k][d] != st0[d], rows) && return _fixingGrid(sp, spec[d])
            _makeGrid(spec[d], [pilot.states[p, k][d] for p in rows], [pilot.states[p, k][d] for p in usual])
        end
    end
    return grids
end

# ---- similarity ----

_same(a, b) = a == b || abs(a - b) <= 1e-10 * max(abs(a), abs(b))
function _sameEffects(fx, gx)
    length(fx) == length(gx) || return false
    return all(zip(fx, gx)) do (x, y)
        x isa PayEffect && y isa PayEffect ? x.date == y.date && _same(x.amount, y.amount) :
        x isa TerminateEffect && y isa TerminateEffect ? _same(x.p, y.p) : typeof(x).name === typeof(y).name
    end
end

# The value after the first entry depends on S / st[d] only if the rules do not change when S and st[d] are scaled together.
# Tested on the states and spots of the pilot paths: a scale of 2 is exact in floating point.
function isScaled(rules, exercise, exIndex, entries, pilot::Pilot{ST}, d, spot) where {ST}
    K = fieldnames(ST)
    name = K[d]
    paths = 1:min(size(pilot.states, 1), 300)
    any(pilot.states[p, k][d] != pilot.states[1, k][d] for p in paths for k in 2:length(entries)) || return false
    for (k, e) in enumerate(entries), p in paths
        (k == 1 || !pilot.alive[p, k]) && continue
        st = pilot.states[p, k]
        st[d] > 0 || return false
        for λ in (0.5, 2.0)
            scaled = merge(st, NamedTuple{(name,)}((λ * st[d],)))
            m1 = PathMarket(Digital(), (pilot.spots[p, k],), (spot,), e, (0.04,))
            m2 = PathMarket(Digital(), (λ * pilot.spots[p, k],), (spot,), e, (0.04,))
            f, by = _ruleOf(rules, exercise, e.k)
            for (fx, gx) in zip(_options(f(st, m1), by), _options(f(scaled, m2), by))
                _sameEffects(fx, gx) || return false
                a, b = merge(st, _setsOf((;), fx)), merge(scaled, _setsOf((;), gx))
                all(x -> _same(x == name ? λ * a[x] : a[x], b[x]), K) || return false
            end
        end
    end
    return true
end

# ---- asset and variance grids ----

function _logRange(m::Model1D, spot, T, ndev)
    sd = sqrt(varianceByLogmoneyness(m, 0.0, T) * T)
    lo, hi = ndev * sd, ndev * sd
    if m isa LocalVolatilityModel       # the volatility of the wings
        lo = clamp(ndev * sqrt(varianceByLogmoneyness(m, -lo, T) * T), lo, 2lo)
        hi = clamp(ndev * sqrt(varianceByLogmoneyness(m, hi, T) * T), hi / 2, 2hi)
    end
    return lo, hi
end
function _logRange(m::HestonModel, spot, T, ndev)
    w = m.θ * T + (m.v0 - m.θ) * -expm1(-m.κ * T) / m.κ
    return 1.3 * ndev * sqrt(w), ndev * sqrt(w)
end

# Sinh grid in the logarithm, concentrated around the spot over the width `scale` standard deviations, and smoothly
# deformed to have the spot and the points on the grid.
# It ends at a level which terminates the product during its whole life. The other levels are on the grid only if they are far enough
# from the other points: many levels would deform it too much, and they do not need a node.
function assetGrid(m, spot, T, nS, ndev, points, scale, ends, levels=Float64[])
    lo, hi = _logRange(m, spot, T, ndev)
    g = log(_growth(m, T))
    α = scale * hi / ndev
    u(x) = asinh((x - log(spot)) / α)
    a, b = u(log(spot) + min(g, 0.0) - lo), u(log(spot) + max(g, 0.0) + hi)
    for (level, dir) in ends
        dir === :up ? (b = min(b, u(log(level)))) : (a = max(a, u(log(level))))
    end
    inside(xs) = unique(u(log(p)) for p in xs if p > 0 && a < u(log(p)) < b)
    stars, du = [0.0], (b - a) / (nS - 1)
    far(x, d) = all(y -> abs(x - y) >= d, stars)
    for x in inside(points)
        far(x, du) ? push!(stars, x) : far(x, 1e-9) && @warn "the point $(spot * exp(α * sinh(x))) is closer than one step to another point of the grid, and is ignored"
    end
    for x in inside(levels)
        length(stars) < 12 && far(x, 4du) && push!(stars, x)
    end
    sort!(stars)
    us = makeArray(SmoothlyDeformedGrid(UniformGrid(false)), collect(range(0.0, 1.0, length=nS)), a, b, stars, zeros(Bool, length(stars)))
    S = spot .* exp.(α .* sinh.(us))
    i = argmin(abs.(us))
    S[i] = spot
    all(>(0), diff(S)) || error("the asset grid is not increasing: use fewer points, or a larger nS")
    return S, i
end

function varianceGrid(m::HestonModel, T, nV; ε=1e-4)
    vmax = 1.5 * m.v0
    for t in (T / 16, T / 4, T)
        c = m.σ^2 * -expm1(-m.κ * t) / (4m.κ)
        vmax = max(vmax, c * quantile(NoncentralChisq(4m.κ * m.θ / m.σ^2, m.v0 * exp(-m.κ * t) / c), 1 - ε))
    end
    # v = c sinh²(u): uniform in the volatility near 0, where the density may be singular, then wider. v0 is on the grid.
    u0, u1 = asinh(1.0), asinh(sqrt(vmax / m.v0))
    k = clamp(round(Int, u0 / u1 * (nV - 1)), 2, nV - 3)
    V = [m.v0 * sinh(u0 * l / k)^2 for l in 0:nV-1]
    V[1], V[k+1] = 0.0, m.v0
    return V, k + 1
end

function makeSpace(model, spot, T, nS, nV, ndev, points, scale=1.0, ends=(), levels=Float64[])
    S, i = assetGrid(model, spot, T, nS, ndev, points, scale, ends, levels)
    V, j = model isa HestonModel ? varianceGrid(model, T, nV) : ([0.0], 1)
    return Space(model, Float64(spot), S, V, i, j)
end

# ---- dividends ----

function applyDividend!(U, sp::Space, c::CapitalizedDividend)
    d = c.dividend
    old = copy(U)
    for i in eachindex(sp.S)
        s = d.isProportional ? sp.S[i] * (1 - d.amount) : max(sp.S[i] - d.amount, 0.0)
        j, n, w = stencil(sp.S, s)
        for v in axes(U, 3), q in axes(U, 1)
            U[q, i, v] = sum(w[k] * old[q, j+k-1, v] for k in 1:n)
        end
    end
    return U
end

# from t1 to t0, stopping at the ex-dates in [t0, t1): the asset falls before the rules of the same date see it
function _backTo!(U, sp, t0, t1, dividends, args...)
    n = 0
    for c in reverse(dividends)
        x = c.dividend.exDate
        t0 <= x < t1 || continue
        n += march!(U, sp, x, t1, args...)
        t1 = x
        x > t0 && applyDividend!(U, sp, c)
    end
    return n + march!(U, sp, t0, t1, args...)
end

function _dividends(dividends, model, T)
    ds = sort([c for c in dividends if 0 < c.dividend.exDate <= T]; by=c -> c.dividend.exDate)
    model isa LocalVolatilityModel && any(c -> !c.dividend.isProportional, ds) &&
        error("cash dividends are not supported with a local volatility: the surface would need the dividend policy")
    return ds
end
defaultSteps(scheme) = scheme === :HV ? 200 : 100
function _scheme(model, scheme)
    s = scheme === :auto ? (model isa HestonModel ? :HV : :TRBDF2) : scheme
    s in (:TRBDF2, :RKG2, :HV) || error("unknown scheme $s, use :TRBDF2, :RKG2 or :HV")
    model isa HestonModel && s === :TRBDF2 && error("Heston is solved with :RKG2 or :HV")
    model isa HestonModel || s !== :HV || error("the scheme :HV is for the Heston model")
    return s
end

function _result(U, sp, nStates, nSteps, reduced, grids=nothing)
    # on given grids, the initial variance may be between the nodes
    j, n, w = sp.model isa HestonModel ? stencil(sp.V, Float64(sp.model.v0)) : (1, 1, (1.0, 0.0, 0.0))
    v = [sum(w[k] * U[1, i, j+k-1] for k in 1:n) for i in axes(U, 2)]
    i, S = sp.iS0, sp.S
    hm, hp = S[i] - S[i-1], S[i+1] - S[i]
    a, b = (v[i] - v[i-1]) / hm, (v[i+1] - v[i]) / hp
    return BackwardResult(v[i], (a * hp + b * hm) / (hm + hp), 2 * (b - a) / (hm + hp), S, v, nStates, nSteps, reduced, grids)
end

# ---- pricer ----

"""
    priceBackward(product, model, spot; nS=201, nV=51, nT=100 or 200, nState=41, states=(;), scheme=:auto, points=[], dividends=[], ndev=5)

Price of a `Product` or `Bermudan` of `PathLib` (or of an `FDM.BackwardScript`) on one asset by finite differences, under a
`ConstantBlackModel`, `TSBlackModel`, `LocalVolatilityModel` or `HestonModel`. Returns a [`BackwardResult`](@ref).

- `nS`, `nV`: asset and variance points, `nT`: time steps over the life of the product (every date is also a step), 200 by default with
  the scheme `:HV` and 100 with the others.
- `nState`: points of a state field that takes many values. `states` sets it by field, as a number of points or as a grid, for
  example `states=(Q=2,)` when the price is affine in `Q`.
- `scheme`: `:TRBDF2`, `:RKG2` or `:HV`. In one dimension the default is `:TRBDF2`, and `:RKG2` for the products with `touch`
  rules. For Heston it is `:HV` (ADI), or `:RKG2` which is slower, with a smaller error for the same `nT`.
- `concentration`: width of the fine part of the asset grid around the spot, in standard deviations.
- `similarity=false` keeps the grid of a field that the similarity would remove.
- `points`: asset levels to have on the grid, typically the strikes. The spot always is, and the discontinuities written with
  `above` do not need it.
- `grids`: the `grids` of a previous result, to price the same product on the same grids under another model of the same type. The
  arguments that define the grids are then not used. The sensitivities to the parameters of the model must be computed that way:
  the default grids depend on the model, and their change is a noise in a difference of two prices.
- `dividends`: `CapitalizedDividend`s, paid between the dates. The cash ones are not supported with a local volatility.
"""
function priceBackward(product::Union{Product,Bermudan}, model, spot::Real; nS::Int=201, nV::Int=51, nT::Int=-1, nState::Int=41,
    states::NamedTuple=(;), scheme::Symbol=:auto, points=Float64[], dividends=CapitalizedDividend{Float64}[], ndev::Real=5.0,
    concentration::Real=1.0, nPilot::Int=3000, similarity::Bool=true, parallel::Bool=true, grids::Union{Nothing,BackwardGrids}=nothing)
    scheme_, scheme = scheme, _scheme(model, scheme)
    nT = nT > 0 ? nT : defaultSteps(scheme)
    x0 = Float64(spot)
    aux0 = (_v0(model),)
    prod, exercise = product isa Bermudan ? (product.prod, product.ex) : (product, nothing)
    validate(product, x0; aux=aux0)
    touches = filter(r -> r isa TouchRule, prod.rules)
    if !isempty(touches)
        scheme_ === :TRBDF2 && error("touch rules need the scheme :RKG2")
        model isa HestonModel || (scheme = :RKG2)
        # a date at the start and at the ends of the windows, where nothing happens: the monitoring and the states reached
        # are then the same over each interval
        window = on((st, m) -> (), sort(unique(vcat(0.0, [r.from for r in touches]..., [r.to for r in touches]...))))
        prod = Product(prod.state, (window, filter(r -> !(r isa TouchRule), prod.rules)...))
        product = exercise === nothing ? prod : Bermudan(prod, exercise)
    end
    rules, exIndex = prod.rules, length(prod.rules) + 1
    dates, entries = compileProduct(product; backward=true)
    dates[1] >= 0 || error("the date $(dates[1]) is in the past: use seasoned(product, τ, fixings)")
    T = dates[end]
    T > 0 || error("the last date of the product must be after time 0")
    st0 = initState(prod.state, PathMarket(Digital(), (x0,), (x0,), 0.0, 0.0, aux0), Float64)
    names = keys(st0)
    all(v -> v isa Float64, values(st0)) || error("a state field must be a number to be priced backward, not a tuple")
    for k in keys(states)
        k in names || error("states sets $k, which is not a state field (fields: $(join(names, ", ")))")
    end
    ds = _dividends(dividends, model, T)
    isScalable = isempty(touches) && _isHomogeneous(model) && all(c -> c.dividend.isProportional, ds)
    if grids === nothing
        grids = _buildGrids(rules, touches, exercise, exIndex, st0, entries, dates, model, x0, ds, nS, nV, nT, nState, states, points, ndev,
            concentration, nPilot, similarity && isScalable)
    else
        _checkGrids(grids, names, entries, touches, x0, model, isScalable)
    end
    return _solve(grids, rules, touches, exercise, exIndex, st0, entries, model, ds, scheme, parallel)
end

# the grids of the asset, of the variance and of the state at each date, and the largest time step
function _buildGrids(rules, touches, exercise, exIndex, st0, entries, dates, model, x0, ds, nS, nV, nT, nState, states, points, ndev,
    concentration, nPilot, similarity)
    names, T = keys(st0), dates[end]
    pilot = runPilot(rules, touches, exIndex, st0, entries, model, x0, ds, nPilot)
    reduced = 0
    if similarity
        candidates = findall(k -> !haskey(states, k), collect(names))
        i = findfirst(d -> isScaled(rules, exercise, exIndex, entries, pilot, d, x0), candidates)
        i === nothing || (reduced = candidates[i])
    end
    # with the similarity, every period starts from the spot: the scale is the one of a period
    scale = concentration / (reduced == 0 ? 1.0 : sqrt(length(dates)))
    # nothing is alive beyond the last of the levels of a rule
    last_(r) = r.dir === :up ? maximum(r.level) : minimum(r.level)
    ends = [(last_(r), r.dir) for r in touches if r.from <= 0 && r.to[end] >= T && !isBeyond(r.dir, last_(r), x0) && _terminates(r, st0, names, pilot, x0)]
    levels = reduce(vcat, [r.level for r in touches]; init=Float64[])
    sp = makeSpace(model, x0, T, nS, nV, Float64(ndev), collect(Float64, points), scale, ends, levels)
    grids = stateGrids(pilot, st0, sp, map(k -> get(states, k, nState), names), reduced)
    return BackwardGrids(sp.spot, sp.S, sp.V, sp.iS0, sp.iV0, grids, reduced, T / nT, names, _signature(entries), _signature(touches))
end
_signature(entries::Vector) = Tuple{Float64,Int}[(e.t, e.k) for e in entries]
_signature(touches::Tuple) = Tuple{Float64,Symbol,Float64,Float64}[(l, r.dir, a, b) for r in touches for (l, a, b) in periods(r)]

function _checkGrids(g::BackwardGrids, names, entries, touches, spot, model, isScalable)
    g.names == names && g.entries == _signature(entries) && g.touches == _signature(touches) ||
        error("the grids are those of another product: the state fields, the dates and the touch levels must be the same")
    g.spot == spot || error("the grids are built for the spot $(g.spot), not $spot: the delta and the gamma are in the result")
    (length(g.V) > 1) == (model isa HestonModel) || error("the grids are those of another type of model")
    g.reduced == 0 || isScalable ||
        error("the grids use the similarity in $(g.names[g.reduced]), which this model does not have: build them with similarity=false")
    return nothing
end

function _solve(g::BackwardGrids, rules, touches, exercise, exIndex, st0, entries, model, ds, scheme, parallel)
    names, reduced, grids, dtMax, x0, T = keys(st0), g.reduced, g.states, g.dtMax, g.spot, entries[end].t
    sp = Space(model, g.spot, g.S, g.V, g.iS0, g.iV0)
    n1, n2 = length(sp.S), length(sp.V)
    size_ = maximum(g -> prod_(map(length, g)), grids)
    size_ * n1 * n2 > 5e7 && @warn "large problem: $size_ states on $n1 x $n2 points, consider a smaller nState, or Monte Carlo" map(length, grids[argmax([prod_(map(length, g)) for g in grids])])
    after = map(_ -> [0.0], names)
    U = zeros(1, n1, n2)
    cache = Ref{Any}(nothing)
    nSteps, nStates, t = 0, 1, T
    for k in length(entries):-1:1
        e = entries[k]
        links = isempty(touches) ? (t0, t1, n) -> nothing :
                let grid = after
            (t0, t1, n) -> makeLinks(touches, sp, grid, Val(names), t0, t1, n)
        end
        nSteps += _backTo!(U, sp, e.t, t, ds, dtMax, scheme, cache, parallel, links)
        # a dividend detached on this date comes before the rules, forward
        t = e.t
        before = grids[k]
        cx = EntryContext(sp, before, after, Val(names), k == length(entries) ? 0 : reduced)
        New = zeros(prod_(map(length, before)), n1, n2)
        f, by = _ruleOf(rules, exercise, e.k)
        applyEntry!(New, U, cx, f, e, Val(e.last), by, n2 > 1 && _usesAux(f, st0, x0, e), parallel)
        U, after = New, before
        nStates = max(nStates, size(U, 1))
        if k == 1 || entries[k-1].t < e.t
            for c in ds
                c.dividend.exDate == e.t && applyDividend!(U, sp, c)
            end
        end
    end
    nSteps += _backTo!(U, sp, 0.0, t, ds, dtMax, scheme, cache, parallel)
    return _result(U, sp, nStates, nSteps, reduced == 0 ? nothing : names[reduced], g)
end
# does the rule terminate in all the states of the pilot paths?
_terminates(r, st0, names, pilot, spot) = all(unique(pilot.states)) do st
    _survive(1.0, effects(r.f(st, PathMarket(Digital(), (r.level[1],), (spot,), 0.0, 0.0)))) == 0
end
prod_(x::Tuple) = Base.prod(x; init=1)

# does the rule read the variance (m.aux)?
function _usesAux(f, st, spot, e)
    try
        f(st, PathMarket(Digital(), (spot,), (spot,), e, ()))
        return false
    catch
        return true
    end
end

# The matrix form: the actions see V(S, Q) for each variance.
function priceBackward(script::BackwardScript, model, spot::Real; nS::Int=201, nV::Int=51, nT::Int=-1, scheme::Symbol=:auto,
    points=script.specialPoints, dividends=CapitalizedDividend{Float64}[], ndev::Real=5.0, parallel::Bool=true)
    scheme = _scheme(model, scheme)
    nT = nT > 0 ? nT : defaultSteps(scheme)
    dates = sort(unique(vcat((e.times for e in script.events)...)))
    T = dates[end]
    ds = _dividends(dividends, model, T)
    sp = makeSpace(model, Float64(spot), T, nS, nV, Float64(ndev), points)
    n1, n2, nQ = length(sp.S), length(sp.V), length(script.stateGrid)
    U = zeros(nQ, n1, n2)
    M = zeros(n1, nQ)
    cache = Ref{Any}(nothing)
    nSteps, t = 0, T
    for date in reverse(dates)
        nSteps += _backTo!(U, sp, date, t, ds, T / nT, scheme, cache, parallel)
        t = date
        for j in 1:n2
            permutedims!(M, @view(U[:, :, j]), (2, 1))
            _applyScript!(M, sp.S, script.stateGrid, date, script.events...)
            permutedims!(@view(U[:, :, j]), M, (2, 1))
        end
        for c in ds
            c.dividend.exDate == date && applyDividend!(U, sp, c)
        end
    end
    nSteps += _backTo!(U, sp, 0.0, t, ds, T / nT, scheme, cache, parallel)
    return _result(U, sp, nQ, nSteps, nothing)
end
_applyScript!(M, S, Q, t) = nothing
function _applyScript!(M, S, Q, t, event::ScriptEvent, events...)
    for (k, ti) in enumerate(event.times)
        ti == t && event.action!(M, S, Q, k)
    end
    _applyScript!(M, S, Q, t, events...)
end

end # module
