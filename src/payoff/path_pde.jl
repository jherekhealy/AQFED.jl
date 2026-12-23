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
#   schemes   :TRBDF2 (default in one dimension) and :RKG2 (Runge-Kutta-Gegenbauer, the only one for Heston)
#
# What the engine does on its own:
#   state grids     a small pilot simulation gives the values reached by each state field at each date. A field that takes
#                   few values (a flag, a number of missed coupons, a reset quantity) gets exactly those, others get
#                   nState points. The grids change with the date: a reset or not yet used field costs nothing.
#   discontinuities above(m, a, b) is averaged over the cell of S, also when the level depends on the state.
#   touch rules     monitored continuously: the outcome of the rule is imposed beyond the level, at every stage of :RKG2 (which
#                   is then the scheme used). The level is on the grid. If two rules hold at a node, the first one applies.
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
    TerminateEffect, TouchRule, on, indicator, validate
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

"""
    BackwardResult

`price`, `delta`, `gamma` at the spot, the `values` at time 0 on the asset grid `S` (initial state, and initial variance under
Heston), and the size of the problem: `nStates` the largest number of states, `nSteps` the number of time steps, `reduced` the
state field removed by similarity (or `nothing`).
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
        all(map(_close, key, (r, μ))) && return (abs(op.dt - dt) < 1e-11 ? op : Operator2D(op.c, dt, op.λ)), key
    end
    nS, nV = length(S), length(V)
    c = ntuple(_ -> zeros(nS, nV), 9)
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
    return Operator2D(c, dt, λ), (r, μ)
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
end
StepWork(n::Int) = StepWork(zeros(n), zeros(n), zeros(n), zeros(n))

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

# ---- continuous monitoring ----

# The values imposed on the nodes beyond the touch levels: V[q, i] = cash + Σ w V[idx, i]. The cash is given at the ends of the
# steps, and interpolated at the stages. The nodes are ordered such that the values used are already imposed.
struct Links
    q::Vector{Int}
    i::Vector{Int}
    first::Vector{Int}          # range of idx and w of each node (the next one starts at first[l+1])
    idx::Vector{Int}
    w::Vector{Float64}
    cash::Matrix{Float64}       # node, end of step (1 is the end of the interval)
end
hasStates(l::Links) = !isempty(l.idx)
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
                v += l.w[r] * Y[_index(l.idx[r] - first, l.i[k], j, nq, nS)]
            end
            Y[_index(l.q[k] - first, l.i[k], j, nq, nS)] = v
        end
    end
    return Y
end

isBeyond(r::TouchRule, S) = r.dir === :up ? S >= r.level * (1 - 1e-10) : S <= r.level * (1 + 1e-10)
isActive(r::TouchRule, t0, t1) = r.from <= t0 + 1e-10 && r.to >= t1 - 1e-10

function makeLinks(touches, sp::Space, grids::NTuple{D,Vector{Float64}}, names::Val{K}, t0, t1, nSteps) where {D,K}
    active = filter(r -> isActive(r, t0, t1), touches)
    isempty(active) && return nothing
    shape = CartesianIndices(map(length, grids))
    cx = EntryContext(sp, grids, grids, names, 0)
    idx, is, w = zeros(Int, 3^(D + 1)), zeros(Int, 3^(D + 1)), zeros(3^(D + 1))
    times = [k == nSteps ? t0 : t1 - k * (t1 - t0) / nSteps for k in 0:nSteps]
    dfs = [Discount(sp.model, t) for t in times]
    nodes = NamedTuple{(:q, :i, :idx, :w, :cash),Tuple{Int,Int,Vector{Int},Vector{Float64},Vector{Float64}}}[]
    for (q, I) in enumerate(shape), i in eachindex(sp.S)
        st = NamedTuple{K}(ntuple(d -> grids[d][I[d]], Val(D)))
        for r in active
            isBeyond(r, sp.S[i]) || continue
            outcome(k) = _outcome(effects(r.f(st, PathMarket(Digital(), (sp.S[i],), (sp.spot,), (t=times[k], tp=times[k], j=1, last=false), ()))),
                st, times[k], dfs[k])
            new, cash, live = outcome(1)
            new == st && live == 1 && cash == 0 && continue         # the rule does nothing in this state
            n = live == 0 ? 0 : _nodes!(idx, is, w, cx, values(new), i, sp.S[i])
            keep = [k for k in 1:n if w[k] != 0]
            q in idx[keep] && error("a touch rule must terminate, or move to another state (state $st)")
            push!(nodes, (q=q, i=i, idx=idx[keep], w=live .* w[keep], cash=[outcome(k)[2] for k in eachindex(times)]))
            break
        end
    end
    nodes = _ordered(nodes)
    first = cumsum(vcat(1, [length(x.idx) for x in nodes]))
    return Links([x.q for x in nodes], [x.i for x in nodes], first, reduce(vcat, [x.idx for x in nodes]; init=Int[]),
        reduce(vcat, [x.w for x in nodes]; init=Float64[]), Float64[nodes[l].cash[k] for l in eachindex(nodes), k in eachindex(times)])
end
# each node after the imposed nodes it depends on
function _ordered(nodes)
    all(x -> isempty(x.idx), nodes) && return nodes
    out = similar(nodes, 0)
    waiting = Set((x.q, x.i) for x in nodes)
    while length(out) < length(nodes)
        ready = [x for x in nodes if (x.q, x.i) in waiting && !any(p -> (p, x.i) in waiting, x.idx)]
        isempty(ready) && error("the touch rules move between states in a cycle")
        append!(out, ready)
        foreach(x -> delete!(waiting, (x.q, x.i)), ready)
    end
    return out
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
    rks = scheme === :RKG2 ? _stages(ops) : fill(nothing, n)
    _march!(U, ops, rks, parallel, links(t0, t1, n))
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
function _marchStates!(U, X, wk, ops, rks, first, nq, nS, nV, links)
    @inbounds for j in 1:nV, i in 1:nS, q in 1:nq
        X[_index(q, i, j, nq, nS)] = U[first+q, i, j]
    end
    impose!(X, links, 1, 0.0, first, nq, nS, nV)
    for k in eachindex(ops)
        step!(X, wk, ops[k], rks[k], nq, nS, nV, links, k, first)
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

struct EntryContext{M,K,D}
    sp::Space{M}
    before::NTuple{D,Vector{Float64}}   # state grids before and after the date
    after::NTuple{D,Vector{Float64}}
    names::Val{K}
    reduced::Int                        # state field removed by similarity, 0 if none
end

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
        d.date, d.df = date, _df(d.model, date) / d.dft
    end
    return d.df
end

# one date of one rule: Vnew on the grids `before` from Vold on the grids `after`. An exercise clause returns its value.
function applyEntry!(Vnew, Vold, cx::EntryContext{M,K,D}, f::F, e, last::Val, isExercise::Bool, usesAux::Bool, parallel) where {M,K,D,F}
    nS = length(cx.sp.S)
    counter = Threads.Atomic{Int}(0)
    block = 8
    work() = begin
        idx, is, w = zeros(Int, 3^(D + 1)), zeros(Int, 3^(D + 1)), zeros(3^(D + 1))
        df = Discount(cx.sp.model, e.t)
        while (c = Threads.atomic_add!(counter, 1) + 1) <= cld(nS, block)
            _applyRows!(Vnew, Vold, cx, f, e, last, isExercise, usesAux, (c-1)*block+1:min(c * block, nS), idx, is, w, df)
        end
    end
    _run(work, parallel && size(Vnew, 1) > 1 ? min(cld(nS, block), Threads.nthreads()) : 1)
    return Vnew
end

function _applyRows!(Vnew, Vold, cx::EntryContext{M,K,D}, f::F, e, last, isExercise, usesAux, rows, idx, is, w, df) where {M,K,D,F}
    sp = cx.sp
    nV = length(sp.V)
    shape = CartesianIndices(map(length, cx.before))
    for i in rows, jr in (usesAux ? (1:nV) : (1:1))
        js = usesAux ? (jr:jr) : (1:nV)
        m = _market(last, sp.S, i, sp.spot, e, (sp.V[jr],))
        for (q, I) in enumerate(shape)
            st = NamedTuple{K}(ntuple(d -> @inbounds(cx.before[d][I[d]]), Val(D)))
            if isExercise
                new, cash, live, ex = st, 0.0, 1.0, _value(f(st, m)[1])
            else
                new, cash, live = _outcome(effects(f(st, m)), st, e.t, df)
                ex = -Inf
            end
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
                Vnew[q, i, j] = max(cash + live * acc, ex)
            end
        end
    end
end

# nodes and weights of the tensor product stencil at the new state (and at the asset s, when moved by similarity)
@inline function _nodes!(idx, is, w, cx::EntryContext{M,K,D}, new, i, s) where {M,K,D}
    n = 1
    if cx.reduced == 0 || s == cx.sp.S[i]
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

_pilotStep(m::Model1D, x, v, t0, t1, z, zv) = begin
    v = max((varianceByLogmoneyness(m, 0.0, t1) * t1 - varianceByLogmoneyness(m, 0.0, t0) * t0) / (t1 - t0), 0.0)
    x + log(_growth(m, t1) / _growth(m, t0)) - v * (t1 - t0) / 2 + sqrt(v * (t1 - t0)) * z, v
end
function _pilotStep(m::HestonModel, x, v, t0, t1, z, zv)
    h, vp = t1 - t0, max(v, 0.0)
    x += log(_growth(m, t1) / _growth(m, t0)) - vp * h / 2 + sqrt(vp * h) * (m.ρ * zv + sqrt(1 - m.ρ^2) * z)
    return x, v + m.κ * (m.θ - vp) * h + m.σ * sqrt(vp * h) * zv
end
_v0(m) = 0.0
_v0(m::HestonModel) = m.v0

function runPilot(rules, touches, exIndex, st0::ST, entries, model, spot, dividends, nPaths) where {ST}
    ne = length(entries)
    states = Matrix{ST}(undef, nPaths, ne)
    spots = zeros(nPaths, ne)
    alive = falses(nPaths, ne)
    isWide = BitVector(p % 3 == 0 for p in 1:nPaths)
    rng = Xoshiro(20240229)
    hmax = max(entries[end].t / 50, 1e-8)
    for p in 1:nPaths
        x, v, t, st, live, scale = log(spot), _v0(model), 0.0, st0, true, isWide[p] ? 2.0 : 1.0
        for (k, e) in enumerate(entries)
            n = ceil(Int, (e.t - t) / hmax)
            t0 = t
            for l in 1:n
                t1 = t0 + (e.t - t0) * l / n
                x, v = _pilotStep(model, x, v, t, t1, scale * randn(rng), scale * randn(rng))
                for c in dividends
                    d = c.dividend
                    t < d.exDate <= t1 && (x = d.isProportional ? x + log(1 - d.amount) : log(max(exp(x) - d.amount, 1e-6 * spot)))
                end
                for r in touches
                    if live && isActive(r, t, t1) && isBeyond(r, exp(x))
                        st, live = _pilotRule(r.f, st, PathMarket(Digital(), (exp(x),), (spot,), t1, t1, (max(v, 0.0),)))
                    end
                end
                t = t1
            end
            states[p, k], alive[p, k], spots[p, k] = st, live, exp(x)
            if live && e.k != exIndex
                S = exp(x)
                m = PathMarket(Digital(), (S,), (spot,), e, (max(v, 0.0),))
                st, live = _pilotRule(rules[e.k].f, st, m)
            end
        end
    end
    return Pilot(states, spots, alive, isWide)
end
function _pilotRule(f, st::ST, m) where {ST}
    fx = effects(f(st, m))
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

# grids of the fields before every entry, and the initial state before the first
function stateGrids(pilot::Pilot{ST}, st0::ST, spot, spec, reduced) where {ST}
    K = fieldnames(ST)
    ne = size(pilot.states, 2)
    grids = Vector{NTuple{length(K),Vector{Float64}}}(undef, ne)
    grids[1] = Tuple(Float64[v] for v in values(st0))
    for k in 2:ne
        rows = findall(@view pilot.alive[:, k])
        isempty(rows) && (rows = collect(axes(pilot.states, 1)))
        usual = filter(p -> !pilot.isWide[p], rows)
        isempty(usual) && (usual = rows)
        grids[k] = ntuple(length(K)) do d
            d == reduced && return [spot]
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
            if e.k == exIndex
                _same(exercise.f(st, m1)[1], exercise.f(scaled, m2)[1]) || return false
                continue
            end
            fx, gx = effects(rules[e.k].f(st, m1)), effects(rules[e.k].f(scaled, m2))
            _sameEffects(fx, gx) || return false
            a, b = merge(st, _setsOf((;), fx)), merge(scaled, _setsOf((;), gx))
            all(x -> _same(x == name ? λ * a[x] : a[x], b[x]), K) || return false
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
# It ends at a level which terminates the product during its whole life.
function assetGrid(m, spot, T, nS, ndev, points, scale, ends)
    lo, hi = _logRange(m, spot, T, ndev)
    g = log(_growth(m, T))
    α = scale * hi / ndev
    u(x) = asinh((x - log(spot)) / α)
    a, b = u(log(spot) + min(g, 0.0) - lo), u(log(spot) + max(g, 0.0) + hi)
    for (level, dir) in ends
        dir === :up ? (b = min(b, u(log(level)))) : (a = max(a, u(log(level))))
    end
    stars = sort(unique(vcat(0.0, [u(log(p)) for p in points if p > 0 && a < u(log(p)) < b])))
    us = makeArray(SmoothlyDeformedGrid(UniformGrid(false)), collect(range(0.0, 1.0, length=nS)), a, b, stars, zeros(Bool, length(stars)))
    S = spot .* exp.(α .* sinh.(us))
    i = argmin(abs.(us))
    S[i] = spot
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

function makeSpace(model, spot, T, nS, nV, ndev, points, scale=1.0, ends=())
    S, i = assetGrid(model, spot, T, nS, ndev, points, scale, ends)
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
function _scheme(model, scheme)
    s = scheme === :auto ? (model isa HestonModel ? :RKG2 : :TRBDF2) : scheme
    s in (:TRBDF2, :RKG2) || error("unknown scheme $s, use :TRBDF2 or :RKG2")
    model isa HestonModel && s !== :RKG2 && error("Heston is only solved with :RKG2")
    return s
end

function _result(U, sp, nStates, nSteps, reduced)
    v = U[1, :, sp.iV0]
    i, S = sp.iS0, sp.S
    hm, hp = S[i] - S[i-1], S[i+1] - S[i]
    a, b = (v[i] - v[i-1]) / hm, (v[i+1] - v[i]) / hp
    return BackwardResult(v[i], (a * hp + b * hm) / (hm + hp), 2 * (b - a) / (hm + hp), S, v, nStates, nSteps, reduced)
end

# ---- pricer ----

"""
    priceBackward(product, model, spot; nS=201, nV=51, nT=100, nState=41, states=(;), scheme=:auto, points=[], dividends=[], ndev=5)

Price of a `Product` or `Bermudan` of `PathLib` (or of an `FDM.BackwardScript`) on one asset by finite differences, under a
`ConstantBlackModel`, `TSBlackModel`, `LocalVolatilityModel` or `HestonModel`. Returns a [`BackwardResult`](@ref).

- `nS`, `nV`: asset and variance points, `nT`: time steps over the life of the product (every date is also a step).
- `nState`: points of a state field that takes many values. `states` sets it by field, as a number of points or as a grid, for
  example `states=(Q=2,)` when the price is affine in `Q`.
- `scheme`: `:TRBDF2` or `:RKG2`. Heston and the products with `touch` rules use `:RKG2`.
- `concentration`: width of the fine part of the asset grid around the spot, in standard deviations.
- `similarity=false` keeps the grid of a field that the similarity would remove.
- `points`: asset levels to have on the grid, typically the strikes. The spot always is, and the discontinuities written with
  `above` do not need it.
- `dividends`: `CapitalizedDividend`s, paid between the dates. The cash ones are not supported with a local volatility.
"""
function priceBackward(product::Union{Product,Bermudan}, model, spot::Real; nS::Int=201, nV::Int=51, nT::Int=100, nState::Int=41,
    states::NamedTuple=(;), scheme::Symbol=:auto, points=Float64[], dividends=CapitalizedDividend{Float64}[], ndev::Real=5.0,
    concentration::Real=1.0, nPilot::Int=3000, similarity::Bool=true, parallel::Bool=true)
    scheme_, scheme = scheme, _scheme(model, scheme)
    x0 = Float64(spot)
    aux0 = (_v0(model),)
    prod, exercise = product isa Bermudan ? (product.prod, product.ex) : (product, nothing)
    touches = filter(r -> r isa TouchRule, prod.rules)
    if !isempty(touches)
        scheme_ === :TRBDF2 && error("touch rules need the scheme :RKG2")
        scheme = :RKG2
        # a date at the start and at the ends of the windows, where nothing happens: the monitoring and the states reached
        # are then the same over each interval
        window = on((st, m) -> (), sort(unique(vcat(0.0, [r.from for r in touches], [r.to for r in touches]))))
        prod = Product(prod.state, (window, filter(r -> !(r isa TouchRule), prod.rules)...))
        product = exercise === nothing ? prod : Bermudan(prod, exercise)
    end
    validate(product, x0; aux=aux0)
    rules, exIndex = prod.rules, length(prod.rules) + 1
    dates, entries = compileProduct(product)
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
    pilot = runPilot(rules, touches, exIndex, st0, entries, model, x0, ds, nPilot)
    reduced = 0
    if similarity && isempty(touches) && _isHomogeneous(model) && all(c -> c.dividend.isProportional, ds)
        candidates = findall(k -> !haskey(states, k), collect(names))
        i = findfirst(d -> isScaled(rules, exercise, exIndex, entries, pilot, d, x0), candidates)
        i === nothing || (reduced = candidates[i])
    end
    grids = stateGrids(pilot, st0, x0, map(k -> get(states, k, nState), names), reduced)
    # with the similarity, every period starts from the spot: the scale is the one of a period
    scale = concentration / (reduced == 0 ? 1.0 : sqrt(length(dates)))
    ends = [(r.level, r.dir) for r in touches if r.from <= 0 && r.to >= T && !isBeyond(r, x0) && _terminates(r, st0, names, pilot, x0)]
    sp = makeSpace(model, x0, T, nS, nV, Float64(ndev), vcat(collect(Float64, points), [r.level for r in touches]), scale, ends)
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
        nSteps += _backTo!(U, sp, e.t, t, ds, T / nT, scheme, cache, parallel, links)
        # a dividend detached on this date comes before the rules, forward
        t = e.t
        before = grids[k]
        cx = EntryContext(sp, before, after, Val(names), k == length(entries) ? 0 : reduced)
        New = zeros(prod_(map(length, before)), n1, n2)
        f = e.k == exIndex ? exercise.f : rules[e.k].f
        applyEntry!(New, U, cx, f, e, Val(e.last), e.k == exIndex, n2 > 1 && _usesAux(f, st0, x0, e), parallel)
        U, after = New, before
        nStates = max(nStates, size(U, 1))
        if k == 1 || entries[k-1].t < e.t
            for c in ds
                c.dividend.exDate == e.t && applyDividend!(U, sp, c)
            end
        end
    end
    nSteps += _backTo!(U, sp, 0.0, t, ds, T / nT, scheme, cache, parallel)
    return _result(U, sp, nStates, nSteps, reduced == 0 ? nothing : names[reduced])
end
# does the rule terminate in all the states of the pilot paths?
_terminates(r, st0, names, pilot, spot) = all(unique(pilot.states)) do st
    _survive(1.0, effects(r.f(st, PathMarket(Digital(), (r.level,), (spot,), 0.0, 0.0)))) == 0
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
function priceBackward(script::BackwardScript, model, spot::Real; nS::Int=201, nV::Int=51, nT::Int=100, scheme::Symbol=:auto,
    points=script.specialPoints, dividends=CapitalizedDividend{Float64}[], ndev::Real=5.0, parallel::Bool=true)
    scheme = _scheme(model, scheme)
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
