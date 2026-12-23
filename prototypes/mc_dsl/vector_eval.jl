# Prototype: evaluate the rules of a product on W paths at once (SIMD lanes), instead of one path at a time.
#
# The engine is the one of PathLib (stepRule, effects, survival weight, discounting by the generator), run with the
# number type Vec{W,Float64} of SIMD.jl: every market field of a rule (m.S, m.perf, m.aux, the state) holds W paths.
# Branches on the date (m.t, m.k, m.isLast) are the same for all the lanes and stay ordinary `if`s. A branch on a path
# value (`if m.S >= B`) cannot run on lanes: the rule must use ifelse or the indicators (above, between), which are
# branch-free here. A product whose rules branch on path values falls back to the per-path engine.
include(joinpath(@__DIR__, "setup.jl"))
using SIMD, BenchmarkTools, Printf
include(joinpath(@__DIR__, "tuple_lanes.jl"))
# The lane type: Vec of SIMD.jl (LANES=simd, default) or the plain tuple TL (LANES=tuple, differentiable by Enzyme).
const LANE = get(ENV, "LANES", "simd") == "tuple" ? TL : Vec
using AQFED.PathLib: Product, on, pay, set, terminate, above, PathMarket, stepRule, initState, pathValue, evalPaths!

# ---- indicators without branches on lanes ----
NL.indicator(::Digital, x::LANE) = ifelse(x >= zero(x), one(x), zero(x))
NL.indicator(c::Logistic, x::LANE) = inv(one(x) + exp(-x / c.eps))
NL._level(b::LANE) = ifelse(b == zero(b), one(b), abs(b))

@inline _li(A::AbstractArray, I...) = LinearIndices(A)[I...]
# W consecutive rows of a column (the paths are the first, contiguous, dimension of the block arrays)
# Loads and stores element by element (no raw pointers, so Enzyme can differentiate them); LLVM merges them into
# vector loads and stores.
@inline _vl(::Type{V}, A::AbstractArray, i::Int) where {V} = @inbounds V(ntuple(j -> A[i+j-1], Val(length(V))))
# SIMD.jl vectors: one vector load or store from the pointer (only for the price, Enzyme does not take these)
@inline _vl(::Type{V}, A::Array{Float64}, i::Int) where {V<:Vec} = vload(V, pointer(A, i))
@inline _vs!(A::Vector{Float64}, v::Vec, i::Int) = vstore(v, A, i)
@inline function _vs!(A::AbstractArray, v::LANE{W}, i::Int) where {W}
    @inbounds for j in 1:W
        A[i+j-1] = v[j]
    end
end

# Value of the W paths r, ..., r + W - 1 of a filled block.
@inline function laneValue(cfg, prod, entries, model, S, X, IX, LW, r, S0s::NTuple{N,V}, st0) where {N,V<:LANE}
    st = st0
    acc = zero(V)
    w = one(V)
    for e in entries
        all(w == zero(V)) && break                     # every lane terminated
        Ss = ntuple(i -> _vl(V, S, _li(S, r, e.g, i)), Val(N))
        x = _vl(V, X, _li(X, r, e.g))
        ix = _vl(V, IX, _li(IX, r, e.g))
        lw = LW === nothing ? one(V) : _vl(V, LW, _li(LW, r, e.g))
        st, acc, w = _stepRuleL(prod.rules, e.k, st, PathMarket(cfg, Ss, S0s, e), acc, w, model, x, ix, e.g, lw)
    end
    return acc
end

@inline _stepRuleL(rules::Tuple, k, args...) = k == 1 ? stepLanes(first(rules).f, args...) : _stepRuleL(Base.tail(rules), k - 1, args...)
_stepRuleL(::Tuple{}, k, args...) = error("no rule $k")

# Values of the first rows of a block, W paths at a time (the rows past the last multiple of W one at a time).
function laneValues!(pv::Vector{Float64}, cfg, prod::Product, entries, model, buf, rows::Int, ::Val{W}) where {W}
    V = LANE{W,Float64}
    N = length(model.spots)
    S0 = Tuple(Float64.(model.spots))
    S0v = ntuple(i -> V(S0[i]), N)
    st0 = initState(prod.state, PathMarket(cfg, S0v, S0v, 0.0, 0.0), V)
    S, X, IX, LW = buf.S, buf.W, buf.IW, buf.buf.LW
    nl = rows - rows % W
    GC.@preserve S X IX LW @inbounds for r in 1:W:nl
        _vs!(pv, laneValue(cfg, prod, entries, model, S, X, IX, LW, r, S0v, st0), r)
    end
    if nl < rows
        st1 = initState(prod.state, PathMarket(cfg, S0, S0, 0.0, 0.0), Float64)
        for r in nl+1:rows
            pv[r] = pathValue(cfg, prod, entries, model, view(S, 1:rows, :, :), view(buf.W, 1:rows, :),
                view(buf.IW, 1:rows, :), r, S0, st1, view(LW, 1:rows, :))
        end
    end
    return pv
end

# The market of a date with isLast a type parameter: `m.isLast ? pay(...) : set(...)` is then decided when the rule
# is compiled for the date, and the rule returns one type of effects (a run-time Bool makes it a Union).
struct DateMarket{L,M}
    m::M
end
DateMarket{L}(m::M) where {L,M} = DateMarket{L,M}(m)
@inline Base.getproperty(d::DateMarket{L}, s::Symbol) where {L} = s === :isLast ? L : getproperty(getfield(d, :m), s)
NL.above(d::DateMarket, a, b) = NL.above(getfield(d, :m), a, b)
NL.between(d::DateMarket, x, lo, hi) = NL.between(getfield(d, :m), x, lo, hi)
NL.anyBelow(d::DateMarket, x::Tuple, b) = NL.anyBelow(getfield(d, :m), x, b)
NL.allAbove(d::DateMarket, x::Tuple, b) = NL.allAbove(getfield(d, :m), x, b)

# ---- date-major lanes ----
# The loop over the dates is outside and the loop over the lane groups inside: the rule of a date is chosen once per
# block (not once per lane group), and the inner loop runs one rule, inlined, over the block. The state lives in one
# array per field (structure of arrays), the discounted payments and the survival weight in two more arrays.
laneValuesDM!(pv::Vector{Float64}, cfg, prod::Product, entries, model, buf, rows::Int, vw::Val) =
    laneValuesDM!(pv, cfg, prod, entries, model, buf, rows, vw, Tuple(Float64.(model.spots)))   # spots as a tuple
function laneValuesDM!(pv::Vector{Float64}, cfg, prod::Product, entries, model, buf, rows::Int, ::Val{W},
    S0::NTuple{N,Float64}) where {W,N}
    V = LANE{W,Float64}
    S0v = ntuple(i -> V(S0[i]), Val(N))
    nl = rows - rows % W
    st1 = initState(prod.state, PathMarket(cfg, S0, S0, 0.0, 0.0), Float64)
    stA = map(v -> fill(v, nl), st1)                   # scalar state fields only in this prototype
    acc = zeros(nl)
    w = ones(nl)
    for e in entries
        if e.last                                       # two static calls, no dispatch at run time
            _entry!(prod.rules, e.k, e, cfg, stA, acc, w, model, buf, S0v, nl, Val(true))
        else
            _entry!(prod.rules, e.k, e, cfg, stA, acc, w, model, buf, S0v, nl, Val(false))
        end
    end
    copyto!(pv, 1, acc, 1, nl)
    for r in nl+1:rows
        pv[r] = pathValue(cfg, prod, entries, model, view(buf.S, 1:rows, :, :), view(buf.W, 1:rows, :),
            view(buf.IW, 1:rows, :), r, S0, st1, view(buf.buf.LW, 1:rows, :))
    end
    return pv
end
@inline _entry!(rules::Tuple, k, args...) = k == 1 ? _run!(first(rules).f, args...) : _entry!(Base.tail(rules), k - 1, args...)
_entry!(::Tuple{}, k, args...) = error("no rule $k")

function _run!(f::F, e, cfg, stA::NamedTuple{KS}, acc, w, model, buf, S0v::NTuple{N,V}, nl, ::Val{L}) where {F,KS,N,V,L}
    S, X, IX, LW = buf.S, buf.W, buf.IW, buf.buf.LW
    W = length(V)
    g = e.g
    GC.@preserve S X IX LW stA acc w @inbounds for r in 1:W:nl
        wv = _vl(V, w, r)
        all(wv == zero(V)) && continue
        st = NamedTuple{KS}(map(a -> _vl(V, a, r), values(stA)))
        Ss = ntuple(i -> _vl(V, S, _li(S, r, g, i)), Val(N))
        x = _vl(V, X, _li(X, r, g))
        ix = _vl(V, IX, _li(IX, r, g))
        lw = _vl(V, LW, _li(LW, r, g))
        st2, a2, w2 = stepLanes(f, st, DateMarket{L}(PathMarket(cfg, Ss, S0v, e)), _vl(V, acc, r), wv, model, x, ix, g, lw)
        map((a, v) -> _vs!(a, v, r), values(stA), values(st2))
        _vs!(acc, a2, r)
        _vs!(w, w2, r)
    end
    return nothing
end

# ---- if-conversion: rules with branches on path values ----
# @lanes rewrites every `if c ... elseif ... else ... end` and `c ? a : b` of the rules into _select(c, () -> a, () -> b).
# On one path (c a Bool) this is the ordinary branch, only the taken side runs. On lanes (c a Vec{W,Bool}) both sides
# run and the results are combined path by path: numbers by ifelse, payments masked (ifelse, not a product, so a
# NaN of the side not taken does not leak), terminate(p) as terminate(mask * p), set(...) as a conditional set that
# keeps the old value where the side was not taken. The rules must be free of side effects, which they are.
_cond(c) = c isa Expr && c.head === :block ? c.args[end] : c
function _predicate(ex)
    ex isa Expr || return ex
    if ex.head === :if || ex.head === :elseif
        c = _predicate(_cond(ex.args[1]))
        a = _predicate(ex.args[2])
        b = length(ex.args) == 3 ? _predicate(ex.head === :if && ex.args[3] isa Expr && ex.args[3].head === :elseif ?
                                               Expr(:if, ex.args[3].args...) : ex.args[3]) : :nothing
        return :(_select($c, () -> $a, () -> $b))
    end
    return Expr(ex.head, map(_predicate, ex.args)...)
end
macro lanes(ex)
    return esc(_predicate(ex))
end

@inline _select(c::Bool, a, b) = c ? a() : b()
@inline _select(c::LANE{W,Bool}, a, b) where {W} = _merge(c, a(), b())

struct CondSet{C,X}           # set the fields of vals on the lanes where c holds
    c::C
    vals::X
end
const VecLike = Union{Real,LANE}
@inline _lane(c::LANE{W,Bool}, x::Real) where {W} = LANE{W,Float64}(Float64(x))
@inline _lane(c::LANE, x::LANE) = x
_merge(c::LANE, x::VecLike, y::VecLike) = ifelse(c, _lane(c, x), _lane(c, y))
_merge(c::LANE, x, y) = (_masked(c, NL.effects(x), true)..., _masked(c, NL.effects(y), false)...)
_masked(c, ::Tuple{}, side) = ()
_masked(c, t::Tuple, side) = (_mask1(c, first(t), side)..., _masked(c, Base.tail(t), side)...)
_mask1(c, ::Nothing, side) = ()
_on(c, side, x) = side ? ifelse(c, _lane(c, x), zero(_lane(c, x))) : ifelse(c, zero(_lane(c, x)), _lane(c, x))
_mask1(c, e::NL.PayEffect, side) = (NL.PayEffect(e.date, _on(c, side, e.amount)),)
_mask1(c, e::NL.TerminateEffect, side) = (NL.TerminateEffect(_on(c, side, e.p)),)
_mask1(c, e::NL.SetEffect, side) = (CondSet(side ? c : !c, e.vals),)
_mask1(c, e::CondSet, side) = (CondSet(side ? (c & e.c) : (!c & e.c), e.vals),)

# the state after the effects of a rule on lanes: plain sets, then conditional sets
_applySets(st, ::Tuple{}) = st
_applySets(st, t::Tuple) = _applySets(_apply1(st, first(t)), Base.tail(t))
_apply1(st, e::NL.SetEffect) = merge(st, e.vals)
_apply1(st, e::CondSet) = merge(st, map((k, v) -> ifelse(e.c, _lane(e.c, v), st[k]), keys(e.vals), values(e.vals)) |>
                                   x -> NamedTuple{keys(e.vals)}(x))
_apply1(st, e) = st
@inline function stepLanes(f, st::S, m, acc, w::T, model, x, ix, gi, lw) where {S,T}
    fx = NL.effects(f(st, m))
    return convert(S, _applySets(st, fx)), NL._paid(acc, w * lw, fx, model, m.t, x, ix, gi), convert(T, NL._survive(w, fx))
end

# Lanes when the rules allow it, else the per-path engine (decided once per product type).
const LANES_OK = Dict{DataType,Bool}()
function blockValuesAuto!(pv, cfg, prod::Product, entries, model, buf, rows, vw::Val)
    ok = get!(LANES_OK, typeof(prod)) do
        try
            laneValues!(zeros(rows), cfg, prod, entries, model, buf, min(rows, 64), vw)
            true
        catch err
            err isa TypeError || rethrow()
            false                                       # a rule branches on a path value
        end
    end
    return ok ? laneValues!(pv, cfg, prod, entries, model, buf, rows, vw) :
           blockValues!(pv, cfg, prod, entries, model, buf, rows)
end

# ---- products: the per-path form and the branch-free form of the same payoff ----
const K = 100.0
const obs = collect(1:12) ./ 12
const acD = [0.25, 0.5, 0.75, 1.0]
call = Product(rules=[on(1.0) do st, m
    pay(1.0, max(m.S - K, 0.0))
end])
asian = Product(state=(sum=0.0,), rules=[on(obs) do st, m
    s = st.sum + m.S
    m.isLast ? pay(1.0, max(s / 12 - K, 0.0)) : set(sum=s)     # a branch on the date: fine on lanes
end])
autocallIf = Product(rules=[on(acD) do st, m                     # branches on the path: per path only
    if m.S >= K
        (pay(m.t, 100 * (1 + 0.02 * m.k)), terminate(1.0))
    elseif m.isLast
        pay(1.0, m.S >= 70 ? 100.0 : m.S)
    end
end])
autocall = Product(rules=[on(acD) do st, m                       # the same payoff without path branches
    hit = above(m, m.S, K)
    if m.isLast
        (pay(m.t, hit * 100 * (1 + 0.02 * m.k) + (1 - hit) * ifelse(m.S >= 70, 100.0, m.S)),)
    else
        (pay(m.t, hit * 100 * (1 + 0.02 * m.k)), terminate(hit))
    end
end])
# the autocall with if, as written by a user, wrapped in @lanes
autocallLanes = Product(rules=@lanes [on(acD) do st, m
    if m.S >= K
        (pay(m.t, 100 * (1 + 0.02 * m.k)), terminate(1.0))
    elseif m.isLast
        pay(1.0, m.S >= 70 ? 100.0 : m.S)
    end
end])
# a state set in one branch only: a coupon memory that is paid when the spot is above the barrier
memory = Product(state=(missed=0.0,), rules=@lanes [on(acD) do st, m
    if m.S >= 95.0
        (pay(m.t, 2.0 * (1 + st.missed)), set(missed=0.0))
    else
        set(missed=st.missed + 1)
    end
end])
# a knock-out call with a running maximum, cliquet-like capped returns, a worst-of style digital
kocall = Product(state=(alive=1.0,), rules=[on(obs) do st, m
    a = st.alive * (1 - above(m, m.S, 130.0))
    m.isLast ? pay(1.0, a * max(m.S - K, 0.0)) : set(alive=a)
end])
cliquet = Product(state=(sum=0.0, last=100.0), rules=[on(obs) do st, m
    s = st.sum + min(max(m.S / st.last - 1, -0.02), 0.03)
    m.isLast ? pay(1.0, 100 * max(s, 0.0)) : set(sum=s, last=m.S)
end])

const r0 = 0.03
prods = [("call", call), ("Asian, 12 dates", asian), ("autocall with if", autocallIf), ("autocall, branch-free", autocall),
    ("knock-out call", kocall), ("cliquet, 12 dates", cliquet), ("autocall with if, @lanes", autocallLanes),
    ("coupon memory, @lanes", memory)]
book = Book([p for (_, p) in prods])
g = MC.blackPathGen([100.0], [0.2], r0, [0.0], ones(1, 1), book.ds)
B = 4096
buf = newBlock(g, length(book.ds), B)
fillBook!(buf, g, book.ds, 0, B, B; seed=1, qmc=true)
pv1 = zeros(B); pv2 = zeros(B)

println("block of $B paths, lognormal generator, $(length(book.ds)) dates; ns per path")
@printf("%-24s %9s %9s %9s %11s %9s   %s\n", "product", "per path", "W = 4", "W = 8", "date-major 8", "speedup", "max |lanes - per path|")
for (k, (name, p)) in enumerate(prods)
    e = book.entries[k]
    per = () -> blockValues!(pv1, Digital(), p, e, g, buf, B)
    per()
    t1 = @belapsed $per()
    ts = Float64[]
    for W in (4, 8)
        f = () -> blockValuesAuto!(pv2, Digital(), p, e, g, buf, B, Val(W))
        f()
        push!(ts, @belapsed $f())
    end
    lanes = LANES_OK[typeof(p)]
    td = NaN; dd = NaN
    if lanes
        pv3 = zeros(B)
        fd = () -> laneValuesDM!(pv3, Digital(), p, e, g, buf, B, Val(8))
        fd(); td = @belapsed $fd(); dd = maximum(abs.(pv1 .- pv3))
        push!(ts, td)
    end
    @printf("%-24s %9.1f %9.1f %9.1f %11.1f %8.1fx   %s\n", name, 1e9t1 / B, 1e9ts[1] / B, 1e9ts[2] / B, 1e9td / B,
        t1 / minimum(ts), lanes ? @sprintf("%.1e, %.1e", maximum(abs.(pv1 .- pv2)), dd) : "per path (branches on the path)")
end
# the smoothed indicator on lanes
pl = () -> blockValues!(pv1, Logistic(0.005), autocall, book.entries[4], g, buf, B)
pv = () -> blockValuesAuto!(pv2, Logistic(0.005), autocall, book.entries[4], g, buf, B, Val(8))
pl(); pv()
@printf("%-24s %9.1f %9s %9.1f %8.1fx   %.1e\n", "autocall, Logistic", 1e9 * @belapsed($pl()) / B, "", 1e9 * @belapsed($pv()) / B,
    @belapsed($pl()) / @belapsed($pv()), maximum(abs.(pv1 .- pv2)))
tg = @belapsed fillBook!($buf, $g, $(book.ds), 0, $B, $B; seed=1, qmc=true)
@printf("generation of the block: %.0f ns per path\n", 1e9tg / B)
