# ==== evaluation on lanes: W paths at a time ====
#
# The rules are run on Lanes{W,T}, a tuple of W numbers with elementwise arithmetic, in place of the number of one
# path: m.S, m.Ss, the state and the payments hold W paths. The loop over the dates is outside and the loop over the
# groups of W paths inside (date-major): the rule of a date is chosen once per block, and isLast is a constant of
# the compiled rule. The state of the block is kept in one array per field.
#
# Every operation is the elementwise operation of the per-path engine, in the same order, so the values are those of
# the per-path engine exactly. A path that has terminated keeps its value, as the per-path engine stops it.
#
# A branch on a date (m.k, m.t, m.isLast) is the same for all the lanes and stays an ordinary `if`. A branch on a
# path value (`if m.S >= B`) cannot run on lanes: a comparison of lanes is W booleans. Such a rule is either written
# without branches (above, between, ifelse), or wrapped in @lanes, which turns its branches into masks, or it is left
# to the per-path engine: a product whose rules do not run on lanes falls back to it (lanesOK).
#
# Lanes is a plain tuple, not an LLVM vector (SIMD.jl): LLVM vectorizes the elementwise operations, Enzyme and
# ForwardDiff differentiate it as any tuple. With threads, the generation of the paths dominates and an explicit
# vector type made no difference.

const LANE_WIDTH = 8
const LANE_TILE = 512          # paths per tile (a multiple of LANE_WIDTH)

struct Lanes{W,T}
    v::NTuple{W,T}
end
@inline _mk(t::NTuple{W,T}) where {W,T} = Lanes{W,T}(t)
@inline _mk(t::Tuple) = _mk(promote(t...))
@inline Lanes{W,T}(x::Number) where {W,T} = Lanes{W,T}(ntuple(_ -> convert(T, x), Val(W)))
Base.length(::Type{<:Lanes{W}}) where {W} = W
@inline Base.getindex(a::Lanes, j::Int) = a.v[j]
@inline Base.zero(::Type{Lanes{W,T}}) where {W,T} = Lanes{W,T}(zero(T))
@inline Base.one(::Type{Lanes{W,T}}) where {W,T} = Lanes{W,T}(one(T))
@inline Base.zero(a::Lanes) = zero(typeof(a))
@inline Base.one(a::Lanes) = one(typeof(a))
Base.convert(::Type{Lanes{W,T}}, a::Lanes{W,T}) where {W,T} = a
Base.convert(::Type{Lanes{W,T}}, a::Lanes{W}) where {W,T} = Lanes{W,T}(map(x -> convert(T, x), a.v))
Base.convert(::Type{Lanes{W,T}}, x::Number) where {W,T} = Lanes{W,T}(x)

# the scalar is not converted: x op b is the operation of the per-path engine, promotions included
for op in (:+, :-, :*, :/, :^, :max, :min, :>=, :>, :<=, :<, :(==), :!=, :&, :|, :xor)
    @eval begin
        @inline Base.$op(a::Lanes{W}, b::Lanes{W}) where {W} = _mk(map($op, a.v, b.v))
        @inline Base.$op(a::Lanes, b::Number) = _mk(map(x -> $op(x, b), a.v))
        @inline Base.$op(a::Number, b::Lanes) = _mk(map(x -> $op(a, x), b.v))
    end
end
@inline Base.:^(a::Lanes, n::Integer) = _mk(map(x -> x^n, a.v))
@inline Base.literal_pow(::typeof(^), a::Lanes, ::Val{p}) where {p} = _mk(map(x -> Base.literal_pow(^, x, Val(p)), a.v))
for op in (:-, :!, :exp, :log, :sqrt, :abs, :abs2, :inv, :log1p, :expm1, :sign)
    @eval @inline Base.$op(a::Lanes) = _mk(map($op, a.v))
end
@inline Base.all(a::Lanes{W,Bool}) where {W} = all(a.v)
@inline Base.any(a::Lanes{W,Bool}) where {W} = any(a.v)
@inline Base.clamp(x::Lanes, lo, hi) = ifelse(x > hi, hi, ifelse(x < lo, lo, x))     # Base.clamp, lane by lane
@inline _at(x::Lanes, j) = x.v[j]
@inline _at(x, j) = x
@inline Base.ifelse(c::Lanes{W,Bool}, a, b) where {W} = _mk(ntuple(j -> ifelse(c.v[j], _at(a, j), _at(b, j)), Val(W)))

# the indicators: the per-path formulas, both sides computed and the side of each lane selected
indicator(::Digital, x::Lanes) = ifelse(x >= 0, 1.0, 0.0)
function indicator(c::Logistic, x::Lanes)
    z = x / c.eps
    e = exp(-abs(z))                            # exp(-z) where z >= 0, exp(z) elsewhere: never overflows
    return ifelse(x >= 0, inv(1 + e), e / (1 + e))
end
_level(b::Lanes) = ifelse(b == 0, one(b), abs(b))

# ---- @lanes: branches on path values as masks ----
#
# @lanes rewrites each `if c ... elseif ... else ... end` and `c ? a : b` into _select(c, () -> a, () -> b). On one
# path (c a Bool) this is the branch: only the taken side runs. On lanes (c holds W booleans) both sides run and are
# combined lane by lane (predication): numbers by ifelse, a payment of a side kept where its side holds (amount 0
# elsewhere), terminate(p) as terminate(p on its side, 0 elsewhere), set(...) as a set that keeps the old value of the
# lanes of the other side. A branch that assigns a variable, returns, or breaks a loop is left as it is (the rule then
# runs on the per-path engine).

const _SKIP_HEADS = (:(=), :+=, :-=, :*=, :/=, :^=, :return, :break, :continue, :local, :global, :function, :macro)
_impure(ex) = ex isa Expr && (ex.head in _SKIP_HEADS || ex.head === :(->) || any(_impure, ex.args))
_cond(c) = c isa Expr && c.head === :block ? c.args[end] : c
function _predicate(ex)
    ex isa Expr || return ex
    if ex.head === :if || ex.head === :elseif
        branches = ex.args[2:end]
        if !any(_impure, branches) && !(ex.args[1] isa Expr && ex.args[1].head === :block && length(ex.args[1].args) > 2)
            c = _predicate(_cond(ex.args[1]))
            a = _predicate(ex.args[2])
            b = length(ex.args) == 3 ? (ex.args[3] isa Expr && ex.args[3].head === :elseif ?
                                        _predicate(Expr(:if, ex.args[3].args...)) : _predicate(ex.args[3])) : :nothing
            return :($(@__MODULE__)._select($c, () -> $a, () -> $b))
        end
    end
    return Expr(ex.head, map(_predicate, ex.args)...)
end
"""
    @lanes expr

Rewrites the branches of the rules in `expr` (`if`, `elseif`, `?:`) so that a branch on a path value runs on lanes,
as masks. On one path the rules are unchanged. Usage: `Product(rules = @lanes [on(dates) do st, m ... end])`.
"""
macro lanes(ex)
    return esc(_predicate(ex))
end

@inline _select(c::Bool, a, b) = c ? a() : b()
@inline _select(c::Lanes{W,Bool}, a, b) where {W} = _merge(c, a(), b())

struct CondSet{C,X}            # set the fields of vals on the lanes where c holds
    c::C
    vals::X
end
const _Effect = Union{PayEffect,SetEffect,TerminateEffect,CondSet,Nothing}
_isEffects(::_Effect) = true
_isEffects(t::Tuple) = all(_isEffects, t)
_isEffects(x) = false

@inline _merge(c, x, y) = _isEffects(x) && _isEffects(y) ? (_masked(c, effects(x), true)..., _masked(c, effects(y), false)...) :
                          _mergeValue(c, x, y)
@inline _mergeValue(c, x::Tuple, y::Tuple) = map((a, b) -> _merge(c, a, b), x, y)
@inline _mergeValue(c, x, y) = ifelse(c, x, y)
effects(::Nothing) = ()
_masked(c, ::Tuple{}, side) = ()
_masked(c, t::Tuple, side) = (_mask1(c, first(t), side)..., _masked(c, Base.tail(t), side)...)
_mask1(c, ::Nothing, side) = ()
@inline _onSide(c, side, x) = side ? ifelse(c, x, zero(x)) : ifelse(c, zero(x), x)
_mask1(c, e::PayEffect, side) = (PayEffect(e.date, _onSide(c, side, e.amount)),)
_mask1(c, e::TerminateEffect, side) = (TerminateEffect(_onSide(c, side, e.p)),)
_mask1(c, e::SetEffect, side) = (CondSet(side ? c : !c, e.vals),)
_mask1(c, e::CondSet, side) = (CondSet(side ? (c & e.c) : (!c & e.c), e.vals),)

# the state after the effects of a rule: sets in order, a conditional set keeps the old value off its lanes
_applySets(st, ::Tuple{}) = st
_applySets(st, t::Tuple) = _applySets(_apply1(st, first(t)), Base.tail(t))
_apply1(st, e::SetEffect) = merge(st, e.vals)
_apply1(st, e::CondSet{C,<:NamedTuple{K}}) where {C,K} =
    merge(st, NamedTuple{K}(map(k -> _condField(e.c, e.vals[k], st[k]), K)))
_apply1(st, e) = st
_condField(c, v::AbstractVector, old::Tuple) = _condField(c, Tuple(v), old)
_condField(c, v::Tuple, old::Tuple) = map((a, b) -> _condField(c, a, b), v, old)
_condField(c, v, old) = ifelse(c, v, old)

# One rule on W paths: as step1, with the conditional sets of @lanes.
@inline function stepLanes(f, st::S, m, acc, w::T, model, X, IX, gi, lw) where {S,T}
    fx = effects(f(st, m))
    return convert(S, _applySets(st, fx)), _paid(acc, w * lw, fx, model, m.t, X, IX, gi), convert(T, _survive(w, fx))
end

# ---- the engine ----

@inline _ld(::Val{W}, A::AbstractArray{<:Any,3}, r, g, i) where {W} = _mk(ntuple(j -> @inbounds(A[r+j-1, g, i]), Val(W)))
@inline _ld(::Val{W}, A::AbstractMatrix, r, g) where {W} = _mk(ntuple(j -> @inbounds(A[r+j-1, g]), Val(W)))
@inline _ld(::Val{W}, ::Nothing, r, g) where {W} = nothing
@inline _ld(::Val{W}, a::AbstractVector, r) where {W} = _mk(ntuple(j -> @inbounds(a[r+j-1]), Val(W)))
@inline _ld(vw::Val, a::Tuple, r) = map(x -> _ld(vw, x, r), a)
@inline function _st!(a::AbstractVector, v::Lanes{W}, r) where {W}
    @inbounds for j in 1:W
        a[r+j-1] = v.v[j]
    end
end
@inline _st!(a::Tuple, v::Tuple, r) = (map((x, y) -> _st!(x, y, r), a, v); nothing)
@inline _lwLanes(::Nothing, vw, r, g, w) = one(w)
@inline _lwLanes(LW, vw, r, g, w) = convert(typeof(w), _ld(vw, LW, r, g))
# The arrays of the state, of the payments and of the survival weights: the task's own vectors when pricing (no
# allocation per block, which slows every thread down through the garbage collector), new arrays otherwise (AD).
_laneWork() = get!(() -> Vector{Float64}[], task_local_storage(), :PathLibLanes)::Vector{Vector{Float64}}
function _arr(work, cnt::Base.RefValue{Int}, v::T, n) where {T}
    work isa Vector{Vector{Float64}} && T === Float64 || return fill(v, n)
    i = (cnt[] += 1)
    i > length(work) && push!(work, Float64[])
    a = work[i]
    length(a) < n && resize!(a, n)
    fill!(a, v)
    return a
end
_fieldArray(work, cnt, v::Tuple, n) = map(x -> _fieldArray(work, cnt, x, n), v)
_fieldArray(work, cnt, v, n) = _arr(work, cnt, v, n)

"""
    evalLanes!(pv, cfg, prod, entries, model, S, X, IX, S0s, LW=nothing; W=LANE_WIDTH)

Values of the paths 1:length(pv) of a block (S[r, g, i] spot of asset i at date g, X and IX the rate state, LW the
likelihood ratio weight or nothing), W paths at a time, date by date: the values of evalPaths! exactly. The paths past
the last multiple of W are evaluated one at a time.
"""
function evalLanes!(pv::AbstractVector, cfg, prod::Product, entries, model, S, X, IX, S0s::NTuple{N,T}, LW=nothing;
    W::Int=LANE_WIDTH, work=nothing) where {N,T}
    rows = length(pv)
    nl = rows - rows % W
    st1 = initState(prod.state, PathMarket(cfg, S0s, S0s, 0.0, 0.0), T)
    if nl > 0
        _laneBlock!(pv, cfg, prod, entries, model, S, X, IX, S0s, LW, st1, nl, Val(W), work)
    end
    @inbounds for r in nl+1:rows
        pv[r] = pathValue(cfg, prod, entries, model, S, X, IX, r, S0s, st1, LW)
    end
    return pv
end

function _laneBlock!(pv, cfg, prod, entries, model, S, X, IX, S0s::NTuple{N,T}, LW, st1::NamedTuple{K}, nl,
    vw::Val{W}, work) where {N,T,K,W}
    V = Lanes{W,T}
    S0v = map(x -> V(x), S0s)
    cnt = Ref(0)
    stA = NamedTuple{K}(map(v -> _fieldArray(work, cnt, v, nl), values(st1)))
    acc = _arr(work, cnt, zero(T), nl)
    w = _arr(work, cnt, one(T), nl)
    # tiles of LANE_TILE paths, all the dates of a tile before the next: the arrays of a tile stay in the L1 cache
    for r0 in 1:LANE_TILE:nl
        rr = r0:W:min(r0 + LANE_TILE - 1, nl)
        for e in entries
            if e.last                              # two static calls: isLast is a constant of the compiled rule
                _laneEntry!(prod.rules, e.k, e, cfg, stA, acc, w, model, S, X, IX, LW, S0v, rr, vw, Val(true))
            else
                _laneEntry!(prod.rules, e.k, e, cfg, stA, acc, w, model, S, X, IX, LW, S0v, rr, vw, Val(false))
            end
        end
    end
    copyto!(pv, 1, acc, 1, nl)
    return pv
end
@inline _laneEntry!(rules::Tuple, k, args...) =
    k == 1 ? _laneRule!(first(rules).f, args...) : _laneEntry!(Base.tail(rules), k - 1, args...)
_laneEntry!(::Tuple{}, k, args...) = error("no rule $k")

function _laneRule!(f::F, e, cfg, stA::NamedTuple{K}, acc, w, model, S, X, IX, LW, S0v::NTuple{N,V}, rr, vw::Val{W},
    ::Val{L}) where {F,K,N,V,W,L}
    g = e.g
    for r in rr
        wv = _ld(vw, w, r)
        alive = wv != 0
        any(alive) || continue                     # every path of the group has terminated
        st = NamedTuple{K}(_ld(vw, values(stA), r))
        Ss = ntuple(i -> convert(V, _ld(vw, S, r, g, i)), Val(N))
        m = PathMarket{L}(cfg, Ss, S0v, e.t, e.tp, (), e.j, e.last)
        a0 = _ld(vw, acc, r)
        st2, a2, w2 = stepLanes(f, st, m, a0, wv, model, _ld(vw, X, r, g), _ld(vw, IX, r, g), g,
            _lwLanes(LW, vw, r, g, wv))
        _st!(values(stA), values(st2), r)
        _st!(acc, ifelse(alive, a2, a0), r)        # a terminated path is not evaluated any more
        _st!(w, ifelse(alive, w2, wv), r)
    end
    return nothing
end

# ---- which products run on lanes ----

"""
    lanesOK(prod, spots; cfg=Digital(), W=LANE_WIDTH)

Whether the rules of `prod` run on lanes: a trial block of W paths (the time-0 spots on every date) is evaluated on
lanes and one path at a time, and must give the same values. A rule that branches on a path value (outside @lanes),
or calls a function that has no method for lanes, makes it false.
"""
function lanesOK(prod::Product, spots; cfg=Digital(), W::Int=LANE_WIDTH)
    S0s = Tuple(Float64.(spots))
    entries = compileProduct(prod)[2]
    ng = isempty(entries) ? 0 : maximum(e -> e.g, entries)
    S = Array{Float64}(undef, W, ng, length(S0s))
    for i in eachindex(S0s)
        S[:, :, i] .= S0s[i]
    end
    X, IX = zeros(W, ng), zeros(W, ng)
    return _lanesTrial(prod, entries, cfg, S, X, IX, S0s, W)
end
lanesOK(p, spots; kwargs...) = false
function _lanesTrial(prod, entries, cfg, S, X, IX, S0s, W)
    model = _TrialDiscount()
    try
        a = evalLanes!(zeros(W), cfg, prod, entries, model, S, X, IX, S0s; W=W)
        b = evalPaths!(zeros(W), cfg, prod, entries, model, S, X, IX, S0s)
        return isequal(a, b)
    catch
        return false
    end
end
struct _TrialDiscount end
dfTo(::_TrialDiscount, t, W, IW, T, gi) = 1.0

# The lane flags of the products of a book on a generator (validateBook has run: the rules are correct per path).
lanesFlags(book, src; cfg=Digital(), mode::Bool=true) =
    mode ? Bool[lanesOK(p, src.spots; cfg=cfg) for p in book.prods] : falses(length(book.prods))
