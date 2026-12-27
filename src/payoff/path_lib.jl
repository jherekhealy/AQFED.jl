# Payoff library in the per-path grammar. A rule is plain Julia on the numbers of one path.
#
#   on(dates; lag = 0.0) do st, m ... end      a rule, run on each of its dates
#   m.S, m.Ss        spot of asset 1, tuple of all spots on this date
#   m.S0, m.S0s      the same at time 0
#   m.perf, m.perfs  S / S0 for asset 1, the tuple S_i / S_i(0)
#   m.t, m.payDate   this date, this date plus the rule's lag
#   m.aux            auxiliary model state on this date, a tuple (the variance under Heston, () otherwise)
#   st.x             state field: a number or a tuple
#   above(m, a, b)   1 if a >= b; digital, or smoothed for AD (Logistic(eps): over a fraction eps of the level b)
#   anyBelow(m, x, b), allAbove(m, x, b)   for a tuple x: 1 if some x_i <= b, 1 if every x_i >= b
#   between(m, x, lo, hi)                1 if lo <= x <= hi
#   touch(level; dir = :up, from = 0, to, lag = 0) do st, m ... end   a rule run when S reaches the level, monitored continuously
#                    (backward pricer only, PathPDE; discretize(product, dates) monitors it on dates for Monte Carlo)
#   touch([115, 130]; dir = :up, to = [0.5, 1.0]) do ...  a step barrier: 115 up to 0.5, then 130 up to 1
#   choice(dates; by = :holder, lag = 0) do st, m ... end   the rule returns a tuple of options, each one an effect, a tuple of
#                    effects or () (nothing happens). The holder (or the :issuer) takes the best one for him (backward only)
#   m.k, m.isLast    position of this date in the rule's schedule, and whether it is the last one
#   set(x = ...), pay(date, amount)       new state value, cash flow (discounted by the engine)
#   terminate(p)     the product ends (p = 1, or a smoothed indicator): later payments are scaled by the survival
#                    weight, so rules never carry a knock-out flag of their own
#
# A state field starts from a number, a tuple (or vector) of numbers, or a function of the time-0 market, such as
# Sprev = m -> m.S0. Product parameters are prepared outside the rules, so the rules only do path work.
# No dots are needed except for elementwise operations on two tuples (weights .* m.Ss).
#
# For AD: do not branch on path values (use above), and pass the parameters to differentiate as model inputs.
#
# The engine evaluates 8 paths at a time (lanes, path_lanes.jl) when the rules allow it, with the same values. A branch on
# a path value (`if m.S >= B`) runs one path at a time, unless the rules are wrapped in @lanes (the branches become masks)
# or written with above/ifelse.
#
# After the start date: seasoned(prod, τ, fixings) replays the past on the fixings and gives the product to price on a
# generator started at τ (see the section on seasoned products).
module PathLib

import ForwardDiff
using Statistics
import Random: seed!
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import AQFED.TermStructure: HestonModel, DoubleHestonModel, LocalVolatilityModel
import AQFED.MonteCarlo as MC
export Product, on, touch, choice, discretize, set, pay, terminate, above, anyBelow, allAbove, between, poly, bermudan, exercise, seasoned
export Digital, Logistic

# ---- run options: digital or smoothed indicators ----

struct Digital end
struct Logistic
    eps::Float64
end
indicator(::Digital, x) = x >= 0 ? 1.0 : 0.0
# Overflow-safe logistic: exp is only taken of a non-positive argument, so AD never sees Inf/Inf
indicator(c::Logistic, x) = x >= 0 ? inv(1 + exp(-x / c.eps)) : (e = exp(x / c.eps); e / (1 + e))

# ---- effects of a rule: new state values and payments (terminate is below) ----

struct SetEffect{V}
    vals::V
end
set(; kw...) = SetEffect((; kw...))
struct PayEffect{A}
    date::Float64
    amount::A
end
pay(date::Real, amount) = PayEffect(Float64(date), amount)

# ---- rules and products ----

struct PRule{F}
    dates::Vector{Float64}
    lag::Float64
    f::F
end
# A rule run at the first time S reaches the level, monitored continuously between `from` and `to`. As for `on`, the payment
# date m.payDate is the time of the hit m.t plus the lag. A step barrier has one level by period: level[k] is monitored from
# to[k-1] (from, for the first one) to to[k].
struct TouchRule{F}
    level::Vector{Float64}
    dir::Symbol
    from::Float64
    to::Vector{Float64}
    lag::Float64
    f::F
end
touch(f, level::Real; dir::Symbol, from::Real=0.0, to::Real, lag::Real=0.0) = touch(f, [level]; dir=dir, from=from, to=[to], lag=lag)
function touch(f, levels::AbstractVector{<:Real}; dir::Symbol, from::Real=0.0, to::AbstractVector{<:Real}, lag::Real=0.0)
    dir in (:up, :down) || error("dir must be :up or :down")
    length(levels) == length(to) > 0 || error("a step barrier needs one end of period by level: $(length(levels)) levels, $(length(to)) ends")
    issorted(vcat(from, to); lt=<=) || error("the monitoring window [$from, $(join(to, ", "))] is empty or not increasing")
    return TouchRule(Float64.(collect(levels)), dir, Float64(from), Float64.(collect(to)), Float64(lag), f)
end
# (level, from, to) of each period
periods(r::TouchRule) = [(r.level[k], k == 1 ? r.from : r.to[k-1], r.to[k]) for k in eachindex(r.level)]
# the level at a date, the one reached first between two periods. Nothing outside of the window.
function levelAt(r::TouchRule, t)
    ls = [l for (l, a, b) in periods(r) if a - 1e-10 <= t <= b + 1e-10]
    return isempty(ls) ? nothing : r.dir === :up ? minimum(ls) : maximum(ls)
end

# A rule which returns several options: the holder takes the one with the largest value, the issuer the one with the smallest.
struct ChoiceRule{F}
    dates::Vector{Float64}
    lag::Float64
    f::F
    by::Symbol
end
function choice(f, dates; by::Symbol=:holder, lag=0.0)
    by in (:holder, :issuer) || error("by must be :holder or :issuer")
    return ChoiceRule(sort(Float64.(vcat(collect(dates)))), Float64(lag), f, by)
end

on(f, dates::Real; lag=0.0) = PRule([Float64(dates)], Float64(lag), f)
on(f, dates::AbstractVector{<:Real}; lag=0.0) = PRule(sort(Float64.(collect(dates))), Float64(lag), f)

struct Product{S<:NamedTuple,R<:Tuple}
    state::S
    rules::R
end
Product(; state=(;), rules) = Product(state, Tuple(rules))

const Entry = NamedTuple{(:g, :t, :tp, :k, :j, :last),Tuple{Int,Float64,Float64,Int,Int,Bool}}

# Entries in the order they run: by date, then by declaration order of the rule. j is the position of the date in
# the rule's schedule (m.k in the rule) and last marks its final date (m.isLast).
function rawEntries(rules; backward=false)
    raw = NamedTuple{(:t, :k, :tp, :j, :last),Tuple{Float64,Int,Float64,Int,Bool}}[]
    any(r -> r isa TouchRule, rules) &&
        error("touch rules are monitored continuously: use PathPDE.priceBackward, or discretize(product, dates) to monitor on dates")
    backward || !any(r -> r isa ChoiceRule, rules) || error("a choice is priced backward only: use PathPDE.priceBackward")
    for (k, r) in enumerate(rules), (j, t) in enumerate(r.dates)
        push!(raw, (t=t, k=k, tp=t + r.lag, j=j, last=j == length(r.dates)))
    end
    return raw
end
function finishEntries(raw)
    sort!(raw; by=e -> (e.t, e.k))
    ds = sort(unique([e.t for e in raw]))
    return ds, Entry[(g=findfirst(==(e.t), ds), t=e.t, tp=e.tp, k=e.k, j=e.j, last=e.last) for e in raw]
end
compileProduct(prod::Product; kw...) = finishEntries(rawEntries(prod.rules; kw...))

# ---- the market of one path at one date ----

# L is nothing, or the value of isLast known when the rule is compiled for the date (the engine on lanes): then
# `m.isLast ? pay(...) : set(...)` is decided at compile time and the rule returns one type of effects.
struct PathMarket{C,N,T,X<:Tuple,L}
    cfg::C
    Ss::NTuple{N,T}
    S0s::NTuple{N,T}
    t::Float64
    payDate::Float64
    aux::X            # auxiliary model state on this date (the Heston variance), () if none
    k::Int            # position of the date in the rule's schedule
    isLast::Bool      # the last date of the rule's schedule
end
PathMarket{L}(cfg::C, Ss::NTuple{N,T}, S0s::NTuple{N,T}, t, payDate, aux::X, k, isLast) where {L,C,N,T,X} =
    PathMarket{C,N,T,X,L}(cfg, Ss, S0s, t, payDate, aux, k, isLast)
PathMarket(cfg, Ss, S0s, t, payDate, aux, k, isLast) = PathMarket{nothing}(cfg, Ss, S0s, t, payDate, aux, k, isLast)
PathMarket(cfg, Ss, S0s, t, payDate, aux=()) = PathMarket(cfg, Ss, S0s, t, payDate, aux, 0, false)
PathMarket(cfg, Ss, S0s, e::NamedTuple, aux=()) = PathMarket(cfg, Ss, S0s, e.t, e.tp, aux, e.j, e.last)

@inline function Base.getproperty(m::PathMarket{C,N,T,X,L}, s::Symbol) where {C,N,T,X,L}
    s === :isLast && L isa Bool && return L
    s === :S && return getfield(m, :Ss)[1]
    s === :S0 && return getfield(m, :S0s)[1]
    s === :perfs && return getfield(m, :Ss) ./ getfield(m, :S0s)
    s === :perf && return getfield(m, :Ss)[1] / getfield(m, :S0s)[1]
    return getfield(m, s)
end

# The smoothing is relative to the level b: Logistic(0.005) smooths over 0.5% of b, so a barrier gives the same
# price written in spot units (above(m, m.S, B * m.S0)) or in performance units (above(m, m.perf, B)).
# A zero level is smoothed in absolute units. With Digital the scale changes nothing.
above(m::PathMarket, a, b) = indicator(m.cfg, (a - b) / _level(b))
_level(b) = iszero(b) ? one(b) : abs(b)
anyBelow(m::PathMarket, x::Tuple, b) = 1 - prod(map(xi -> 1 - above(m, b, xi), x))
allAbove(m::PathMarket, x::Tuple, b) = prod(map(xi -> above(m, xi, b), x))
between(m::PathMarket, x, lo, hi) = above(m, x, lo) * above(m, hi, x)
# Regression basis 1, x, ..., x^d as a tuple.
# Inlined, so a literal degree fixes the length of the tuple when the rule is compiled.
@inline poly(x, d::Int) = ntuple(i -> x^(i - 1), Val(d + 1))

# ---- effects ----

# terminate(p): the product ends with weight p (1 ends it, 0 does nothing, a smoothed indicator ends a fraction).
# The engine keeps the survival weight of the path and scales every later payment by it; the payments of the rule
# that terminates are made in full. A terminated path stops being evaluated.
struct TerminateEffect{P}
    p::P
end
terminate(p) = TerminateEffect(p)

effects(out::Tuple) = out
effects(out) = (out,)

_setsOf(acc, ::Tuple{}) = acc
_setsOf(acc, t::Tuple) = _setsOf(first(t) isa SetEffect ? merge(acc, first(t).vals) : acc, Base.tail(t))

_paid(acc, w, ::Tuple{}, model, t, W, IW, gi) = acc
_paid(acc, w, t::Tuple, model, tm, W, IW, gi) = _paid(first(t) isa PayEffect ?
    acc + w * first(t).amount * dfTo(model, tm, W, IW, first(t).date, gi) : acc, w, Base.tail(t), model, tm, W, IW, gi)

_survive(w, ::Tuple{}) = w
_survive(w, t::Tuple) = _survive(first(t) isa TerminateEffect ? w * (1 - first(t).p) : w, Base.tail(t))

# ---- continuous monitoring, on dates ----

# The product with its touch rules monitored on `dates` only (those in the window of each rule), for the Monte Carlo pricers.
discretize(prod::Product, dates) = Product(prod.state, map(r -> _discretize(r, dates), prod.rules))
_discretize(r, dates) = r
function _discretize(r::TouchRule, dates)
    ds = sort(filter(t -> levelAt(r, t) !== nothing, Float64.(collect(dates))))
    isempty(ds) && error("no date in the monitoring window [$(r.from), $(r.to[end])]")
    levels = [levelAt(r, t) for t in ds]
    return on(ds; lag=r.lag) do st, m
        hit = r.dir === :up ? above(m, m.S, levels[m.k]) : above(m, levels[m.k], m.S)
        map(x -> _onHit(x, hit, st), effects(r.f(st, m)))
    end
end
_onHit(x::PayEffect, hit, st) = PayEffect(x.date, hit * x.amount)
_onHit(x::TerminateEffect, hit, st) = TerminateEffect(hit * x.p)
_onHit(x::SetEffect, hit, st) = SetEffect(NamedTuple{keys(x.vals)}(map((v, old) -> old + hit * (v - old), values(x.vals),
    values(st[keys(x.vals)]))))

# ---- state ----

initField(v::Function, m0, T) = convertField(v(m0), T)
initField(v, m0, T) = convertField(v, T)
convertField(v::Union{Tuple,AbstractVector}, T) = Tuple(T.(v))
convertField(v, T) = T(v)

initState(state::NamedTuple{K}, m0, T) where {K} = NamedTuple{K}(map(v -> initField(v, m0, T), values(state)))

# ---- checks when a product is priced ----

# Runs every rule once on a trial path (the time-0 spots on its first date), so mistakes show at once with the
# rule named: an error in the rule, a field that is not in the state, a value of the wrong kind, an unknown effect.
function validate(rules::Tuple, state::NamedTuple, spots; aux=())
    S0s = Tuple(Float64.(spots))
    m0 = PathMarket(Digital(), S0s, S0s, 0.0, 0.0, aux)
    st0 = try
        initState(state, m0, Float64)
    catch err
        error("the initial state cannot be built: ", sprint(showerror, err))
    end
    for (k, r) in enumerate(rules)
        dates = r isa TouchRule ? [r.from] : r.dates
        market(j) = PathMarket(Digital(), S0s, S0s, dates[j], dates[j] + r.lag, aux, j, !(r isa TouchRule) && j == length(dates))
        m = market(1)
        out = try
            r.f(st0, m)
        catch err
            error("rule $k (first date $(dates[1])) fails on a trial path: ", sprint(showerror, err))
        end
        if r isa ChoiceRule
            out isa Tuple && length(out) > 1 || error("rule $k is a choice, it returns a tuple of two options or more, not a $(typeof(out))")
        end
        options = r isa ChoiceRule ? map(effects, out) : (effects(out),)
        for x in Iterators.flatten(options)
            x isa Union{SetEffect,PayEffect,TerminateEffect} ||
                error("rule $k returns a $(typeof(x)); a rule ends with set(...), pay(...), terminate(...) or a tuple of them")
            x isa PayEffect && !(x.amount isa Real) && error("rule $k pays a $(typeof(x.amount)), not a number")
            x isa TerminateEffect && !(x.p isa Real) && error("rule $k terminates with a $(typeof(x.p)), not a number")
        end
        for fx in options, (key, v) in pairs(_setsOf((;), fx))
            haskey(st0, key) || error("rule $k sets $key, which is not a state field (fields: $(join(keys(st0), ", ")))")
            f = st0[key]
            ok = (f isa Tuple && v isa Union{Tuple,AbstractVector} && length(v) == length(f)) || (f isa Real && v isa Real)
            ok || error("rule $k sets $key to a $(typeof(v)), but the field is a $(typeof(f))")
        end
        # the payment dates, on the other dates too. The state is the initial one there: a rule may fail for that reason.
        foreach(fx -> _checkPayments(fx, k, dates[1]), options)
        for j in 2:length(dates)
            later = try
                r.f(st0, market(j))
            catch
                break
            end
            foreach(fx -> _checkPayments(fx, k, dates[j]), r isa ChoiceRule ? map(effects, later) : (effects(later),))
        end
    end
    return nothing
end
_isLate(date, t) = date < t - 1e-9
_checkPayments(fx, k, t) = foreach(x -> x isa PayEffect && _isLate(x.date, t) &&
    error("rule $k pays at $(x.date), before its own date $t"), fx)
validate(prod::Product, spots; aux=()) = validate(prod.rules, prod.state, spots; aux=aux)

# ---- per-path engine ----

# Discount factor from the generator at date t to the payment date T (W, IW the rate state of the path), gi the index
# of t in the generator's dates (it may tabulate its discount factors there). The methods are with the generators.
dfTo(model, t, W, IW, T, gi) = dfTo(model, t, W, IW, T)      # a source without tables

# One rule on one path: the new state (same type as the old one), the discounted payments added to acc (scaled by
# the survival weight w and by the likelihood ratio weight lw of the generator at this date), and the new survival weight.
@inline function step1(f, st::S, m, acc, w::T, model, W, IW, gi, lw=one(T)) where {S,T}
    fx = effects(f(st, m))
    return convert(S, merge(st, _setsOf((;), fx))), _paid(acc, w * lw, fx, model, m.t, W, IW, gi), convert(T, _survive(w, fx))
end
# The rule of index k, chosen by a chain of tests on a tuple of rules, so each call is compiled for its rule.
# Generated, and every step inlined into the path loop: a recursive chain left step1 as a call, and Enzyme (0.13.221)
# then lost the derivative carried by the state from one date to the next (a rule that sets and pays).
@generated function stepRule(rules::R, k, st, m, acc, w, model, W, IW, gi, lw) where {R<:Tuple}
    ex = :(error("no rule ", k))
    for i in fieldcount(R):-1:1
        ex = :(k == $i ? (@inline step1(rules[$i].f, st, m, acc, w, model, W, IW, gi, lw)) : $ex)
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
@inline stepRule(rules::Tuple, k, st, m, acc, w, model, W, IW, gi) = stepRule(rules, k, st, m, acc, w, model, W, IW, gi, one(w))

# Likelihood ratio weight of row r at date g: LW of the generator (1 with the score as derivative), or 1.
@inline _lw(::Nothing, r, g, ::Type{T}) where {T} = one(T)
@inline _lw(LW, r, g, ::Type{T}) where {T} = convert(T, LW[r, g])

# Value of one path: S[r, g, i] spot of asset i at date g, W and IW the rate state (ignored by curve models), LW the
# likelihood ratio weight of the generator (nothing: 1).
@inline function pathValue(cfg, prod::Product, entries, model, S, W, IW, r, S0s::NTuple{N,T}, st0, LW=nothing) where {N,T}
    st = st0
    acc = zero(T)
    w = one(T)
    for e in entries
        iszero(w) && break                           # terminated: nothing more is paid
        Ss = ntuple(i -> convert(T, S[r, e.g, i]), Val(N))
        st, acc, w = @inline stepRule(prod.rules, e.k, st, PathMarket(cfg, Ss, S0s, e), acc, w, model, W[r, e.g], IW[r, e.g],
            e.g, _lw(LW, r, e.g, T))
    end
    return acc
end

# Values of the rows of a block, one path at a time.
function evalPaths!(pv::AbstractVector, cfg, prod::Product, entries, model, S, W, IW, S0s::NTuple{N,T}, LW=nothing) where {N,T}
    st0 = initState(prod.state, PathMarket(cfg, S0s, S0s, 0.0, 0.0), T)
    @inbounds for r in eachindex(pv)
        pv[r] = pathValue(cfg, prod, entries, model, S, W, IW, r, S0s, st0, LW)
    end
    return pv
end

# Values of the first rows of a filled block of a generator.
function evalBlock(cfg, prod::Product, entries, model, buf, rows::Int)
    pv = Vector{Float64}(undef, rows)
    return blockValues!(pv, cfg, prod, entries, model, buf, rows)
end

# ---- early exercise (Longstaff-Schwartz) ----
#
#   bermudan(state = ..., rules = [...], exercise = exercise(dates) do st, m
#       value, (basis...)          # the exercise value paid at m.t, and the regression variables
#   end)
#
# The exercise clause sees the state, so early exercise combines with path-dependent rules (coupons, knock-outs,
# averages). On an exercise date the rules of that date run first (a coupon of that date is paid), then the holder
# chooses. Exercising pays the value and ends the product: the cash flows of the rules after that date are lost.
# A terminated path (terminate in a rule) has nothing left to exercise.
# The holder exercises when the value is positive and at least the regressed continuation value. The regression is
# fitted on the paths with a positive exercise value of a training set (the first paths); the other paths price,
# so the rule is out of sample.

struct Exercise{F}
    dates::Vector{Float64}
    f::F
end
exercise(f, dates) = Exercise(sort(Float64.(collect(dates))), f)

struct Bermudan{P<:Product,E<:Exercise}
    prod::P
    ex::E
end
bermudan(; state=(;), rules=(), exercise) = Bermudan(Product(state, Tuple(rules)), exercise)

# Entries of the rules and of the exercise (rule index length(rules) + 1, after the rules of the same date).
function compileProduct(bd::Bermudan; kw...)
    nr = length(bd.prod.rules)
    raw = rawEntries(bd.prod.rules; kw...)
    K = length(bd.ex.dates)
    append!(raw, [(t=t, k=nr + 1, tp=t, j=j, last=j == K) for (j, t) in enumerate(bd.ex.dates)])
    return finishEntries(raw)
end

function validate(bd::Bermudan, spots; aux=())
    validate(bd.prod, spots; aux=aux)
    S0s = Tuple(Float64.(spots))
    m = PathMarket(Digital(), S0s, S0s, bd.ex.dates[1], bd.ex.dates[1], aux, 1, length(bd.ex.dates) == 1)
    out = try
        bd.ex.f(initState(bd.prod.state, m, Float64), m)
    catch err
        error("the exercise clause fails on a trial path: ", sprint(showerror, err))
    end
    (out isa Tuple && length(out) == 2 && out[1] isa Real && out[2] isa Tuple && all(x -> x isa Real, out[2])) ||
        error("the exercise clause must return (value, (basis...)), a number and a tuple of numbers; it returns a $(typeof(out))")
    return length(out[2])
end

# Forward pass of one path: on exercise date k, the exercise value in time 0 units I[k], the basis B[k, :] and the
# time 0 value A[k] of the rule cash flows so far; the value of all the rule cash flows is returned.
# With an exercise rule (MC.ExerciseRule), the path stops at its first exercise and the value is returned instead.
function runPath!(I, B, A, p, cfg, bd, entries, model, S, W, IW, V, r, S0s::NTuple{N,T}, ::Val{NV}, st0,
    rule) where {N,T,NV}
    nr = length(bd.prod.rules)
    st = st0
    acc = zero(T)
    w = one(T)
    for e in entries
        Ss = ntuple(i -> S[r, e.g, i], Val(N))
        aux = ntuple(i -> V[r, e.g, i], Val(NV))
        m = PathMarket(cfg, Ss, S0s, e, aux)
        if e.k == nr + 1
            k = e.j
            val, basis = bd.ex.f(st, m)
            ex = w * val * dfTo(model, e.t, W[r, e.g], IW[r, e.g], e.t, e.g)
            if rule === nothing
                I[p, k] = ex
                for l in eachindex(basis)
                    B[p, k, l] = basis[l]
                end
                A[p, k] = acc
            elseif MC.exercises(rule, k, ex, basis)
                return acc + ex
            end
        elseif !iszero(w)
            st, acc, w = stepRule(bd.prod.rules, e.k, st, m, acc, w, model, W[r, e.g], IW[r, e.g], e.g)
        end
    end
    return acc
end

# Price of a Bermudan product on any path source (Gaussian, Heston, local volatility), by the least squares engine of
# the library (MC.simulateEarlyExercise): the rule cash flows enter the continuation values through A.
#   nTrain   training paths, the first ones (by default half the paths, at most maxTrain); they are stored on the
#            exercise dates only: value, basis and rule cash flows, nTrain * dates * (basis + 2) numbers
#   pricing  the other paths are streamed: each path stops at its first exercise, nothing is stored
# Both passes run over self-scheduled blocks of the same block grid as every other pricer, so the paths do not
# depend on nTrain or on the number of threads. regMethod: MC.NormalEquations() (threaded, the default) or any
# regression of the library (MC.QRRegression(), ...). isTsitsiklisVanRoy, estimator: as MC.simulateEarlyExercise.
# Returns the mean and the standard error over the pricing paths.
function priceBermudan(cfg, bd::Bermudan, src, nPaths::Integer; seed::Integer=1234, qmc::Bool=false,
    block::Integer=4096, nW::Integer=Threads.nthreads(), maxTrain::Integer=2^17, nTrain::Integer=min(nPaths ÷ 2, maxTrain),
    regMethod=MC.NormalEquations(), useAllPaths::Bool=false, isTsitsiklisVanRoy::Bool=false,
    estimator::Symbol=(isTsitsiklisVanRoy ? :value : :policy))
    ds, entries = compileProduct(bd)
    nv = auxWidth(src)
    nb = validate(bd, src.spots; aux=ntuple(_ -> 1.0, nv))
    S0s = Tuple(Float64.(src.spots))
    st0 = initState(bd.prod.state, PathMarket(cfg, S0s, S0s, 0.0, 0.0), Float64)
    run(I, B, A, p, buf, r, rule) = runPath!(I, B, A, p, cfg, bd, entries, src, buf.S, buf.W, buf.IW, buf.V, r, S0s,
        Val(nv), st0, rule)
    mu, se = MC.simulateEarlyExercise(Int(nPaths), Int(nTrain), length(bd.ex.dates), nb;
        newBuffer=() -> newBuffer(src, length(ds), block),
        fillBlock! = (buf, s, rows) -> fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=qmc, nTotal=nPaths),
        trainPath! = (I, B, A, p, buf, r) -> run(I, B, A, p, buf, r, nothing),
        pricePath=(rule, buf, r) -> run(nothing, nothing, nothing, 0, buf, r, rule),
        block=Int(block), nT=Int(nW), regMethod=regMethod, useAllPaths=useAllPaths, isTsitsiklisVanRoy=isTsitsiklisVanRoy,
        estimator=estimator)
    return mu, se
end

# ---- seasoned products: pricing after the start date ----
#
#   seasoned(prod, τ, fixings)      prod written on its own clock (start date 0), valued at time τ after the start
#
# fixings maps the past dates of the product (in its clock) to the closing spots (a number, or a vector for several
# assets); fixings[0.0] is S(0), the fixing of the start date. A date at τ is past when it has a fixing, otherwise
# it is simulated from today's spot. The result is an ordinary product (or Bermudan) on the simulation clock, priced
# by every pricer of the module on a generator started at τ (today's spots, the curves from today):
#   1. the rules run once on the past dates with the fixings: this gives the state at τ, the survival weight w(τ) and
#      the payments decided in the past but paid after τ (payments up to τ are cash already received);
#   2. a first rule at simulation time 0 pays those pending payments and sets the survival weight w(τ) (when there
#      are pending payments or w(τ) < 1);
#   3. the other rules keep their future dates, shifted by -τ. They see the product clock: m.t, m.payDate and their
#      pay dates are in product time, m.k is the position in the original schedule, and m.S0 is the fixing S(0).
# The past of a Bermudan is replayed without exercise (a live Bermudan was not exercised). A rule that reads m.aux
# on a past date fails: the auxiliary states (the Heston variance) of the past are not observed.
#
# Touch rules: the fixings do not tell if a level was reached between two dates, so the past hits are given,
#   seasoned(prod, τ, fixings; hits=[85.0 => 0.21, 125.0 => 0.4])     level => time of the hit, in the product clock
# A hit runs the rule at its time, before the rules of the same date. A level reached again after the state has changed may be
# listed again, and a hit that changes nothing may be left out. A past fixing beyond a level where the rule would act, without
# the hit, is an error (the fixings may have more dates than the rules, for this check). The windows still open at τ go on, and today's spot beyond a level is a hit at τ.
#
# Past choices: choices=[0.25 => 2] gives the position of the option taken at each past date of a choice.

# a rule (or an exercise clause) of the product clock, run on the simulation clock
struct ClockShift{F,N}
    f::F
    τ::Float64
    koff::Int                     # dates of the rule's schedule already past
    S0s::NTuple{N,Float64}        # the fixings of the start date
end
@inline function _productMarket(m::PathMarket{C,N,TT,X,L}, s::ClockShift) where {C,N,TT,X,L}
    T = typeof(m.Ss[1])
    PathMarket{L}(m.cfg, m.Ss, map(x -> convert(T, x), s.S0s), m.t + s.τ, m.payDate + s.τ, m.aux, m.k + s.koff,
        getfield(m, :isLast))
end
@inline _simDate(x, τ) = x
@inline _simDate(x::PayEffect, τ) = PayEffect(x.date - τ, x.amount)
@inline _simDate(x::Tuple, τ) = map(y -> _simDate(y, τ), x)           # an option of a choice
@inline (s::ClockShift)(st, m) = map(x -> _simDate(x, s.τ), effects(s.f(st, _productMarket(m, s))))
struct ExerciseShift{F,N}
    c::ClockShift{F,N}
end
@inline (s::ExerciseShift)(st, m) = s.c.f(st, _productMarket(m, s.c))

_spots(x::Real) = (Float64(x),)
_spots(x) = Tuple(Float64.(x))

_isPast(t, τ, fixings) = t < τ || (t == τ && haskey(fixings, t))

_isBeyond(dir::Symbol, level, S) = dir === :up ? S >= level * (1 - 1e-10) : S <= level * (1 + 1e-10)
_isTouch(r) = r isa TouchRule
_changesNothing(st, fx) = _survive(1.0, fx) == 1 && merge(st, _setsOf((;), fx)) == st &&
                          all(x -> !(x isa PayEffect) || iszero(x.amount), fx)

# The past hits of the touch rules, as (time, level, rule), in the order of time.
function _pastHits(touches, hits, τ)
    out = Tuple{Float64,Float64,TouchRule}[]
    for (level, t) in hits
        0 <= t <= τ || error("the hit of the level $level at $t is not between the start date and the valuation time $τ")
        i = findfirst(r -> any(((l, a, b),) -> isapprox(l, level; rtol=1e-10) && a <= t <= b, periods(r)), touches)
        i === nothing && error("no touch rule monitors the level $level at $t (levels: $(join(unique(l for r in touches for l in r.level), ", ")))")
        push!(out, (Float64(t), Float64(level), touches[i]))
    end
    return sort!(out; by=first)
end

# The rules run on the fixings of the past dates and on the past hits: (state, survival weight, pending payments (date, amount)).
function _replay(prod::Product, entries, τ, fixings, S0s, touches=(), hits=(), choices=())
    st = initState(prod.state, PathMarket(Digital(), S0s, S0s, 0.0, 0.0), Float64)
    w = 1.0
    pending = Tuple{Float64,Float64}[]
    nr = length(prod.rules)
    function run(f, m, name)
        fx = try
            effects(f(st, m))
        catch err
            error("$name fails on the past date $(m.t): ", sprint(showerror, err))
        end
        st = merge(st, map(v -> convertField(v, Float64), _setsOf((;), fx)))
        for x in fx
            x isa PayEffect || continue
            _isLate(x.date, m.t) && error("$name pays at $(x.date), before its own date $(m.t)")
            x.date > τ && push!(pending, (x.date, w * Float64(x.amount)))
        end
        w = Float64(_survive(w, fx))
    end
    past = _pastHits(touches, hits, τ)
    next = 1
    function runHits(t)
        while next <= length(past) && past[next][1] <= t
            th, level, r = past[next]
            next += 1
            iszero(w) || run(r.f, PathMarket(Digital(), (level,), S0s, th, th + r.lag), "the touch rule at $level")
        end
    end
    # a fixing beyond a level, in a state where the rule does something: a hit is missing
    function checkHits(t, S)
        for r in touches
            iszero(w) && return
            level = levelAt(r, t)
            level !== nothing && _isBeyond(r.dir, level, S) || continue
            _changesNothing(st, effects(r.f(st, PathMarket(Digital(), (S,), S0s, t, t + r.lag)))) ||
                error("the fixing $S of $t is beyond the level $level: give the time of the hit, hits=[$level => t]")
        end
    end
    # the hits up to t, and the fixings which are not on a date of the rules: they only show the missing hits
    dates = Set(e.t for e in entries)
    others = isempty(touches) ? Float64[] : sort([Float64(t) for t in keys(fixings) if 0 <= t <= τ && !(t in dates)])
    function advance(t)
        while !isempty(others) && others[1] < t
            s = popfirst!(others)
            runHits(s)
            checkHits(s, _spots(fixings[s])[1])
        end
        runHits(min(t, τ))
    end
    for (i, e) in enumerate(entries)
        _isPast(e.t, τ, fixings) || break
        isTouched = !isempty(touches) && !iszero(w) && haskey(fixings, e.t)
        if isTouched && (i == 1 || entries[i-1].t < e.t)
            advance(e.t)
            checkHits(e.t, _spots(fixings[e.t])[1])
        end
        iszero(w) && break
        if e.k <= nr                                        # past exercise dates of a Bermudan: not exercised
            haskey(fixings, e.t) || error("no fixing for the past date $(e.t)")
            Ss = _spots(fixings[e.t])
            length(Ss) == length(S0s) || error("the fixing of $(e.t) has $(length(Ss)) spots, the start date $(length(S0s))")
            rule = prod.rules[e.k]
            f = rule isa ChoiceRule ? (st, m) -> rule.f(st, m)[_pastChoice(choices, e.t)] : rule.f
            run(f, PathMarket(Digital(), Ss, S0s, e, ()), "rule $(e.k)")
        end
        # the rules of the date may have made a level active
        isTouched && (i == length(entries) || entries[i+1].t > e.t) && checkHits(e.t, _spots(fixings[e.t])[1])
    end
    advance(Inf)
    return st, w, pending
end

function _pastChoice(choices, t)
    for (date, k) in choices
        isapprox(date, t; atol=1e-10) && return Int(k)
    end
    error("the option taken at the past date $t is missing, choices=[$t => k]")
end

# the future of the rules, on the simulation clock, after the first rule (pending payments and survival weight)
function _futureRules(rules, τ, fixings, S0s, pending, w)
    pays = Tuple(pay(d - τ, a) for (d, a) in pending)
    first = on(0.0) do st, m
        (pays..., terminate(1 - w))
    end
    future = Union{PRule,TouchRule,ChoiceRule}[]
    for r in rules
        if r isa TouchRule
            left = findall(>(τ), r.to)
            isempty(left) || push!(future, TouchRule(r.level[left], r.dir, max((left[1] == 1 ? r.from : r.to[left[1]-1]) - τ, 0.0),
                r.to[left] .- τ, r.lag, ClockShift(r.f, Float64(τ), 0, S0s)))
            continue
        end
        keep = findall(t -> !_isPast(t, τ, fixings), r.dates)
        isempty(keep) && continue
        f = ClockShift(r.f, Float64(τ), keep[1] - 1, S0s)
        push!(future, r isa ChoiceRule ? ChoiceRule(r.dates[keep] .- τ, r.lag, f, r.by) : PRule(r.dates[keep] .- τ, r.lag, f))
    end
    # the first rule only when the past left a payment or a partial survival (so the grid is unchanged otherwise)
    return isempty(pending) && w == 1 ? Tuple(future) : (first, future...)
end

# (product, entries, touch rules) with the rules on dates only: the entries give the position of a rule among those
function _split(prod::Product)
    touches = filter(_isTouch, prod.rules)
    return Product(prod.state, filter(!_isTouch, prod.rules)), touches
end
function _pastOf(prod::Product, dated, entries, touches, τ, fixings, hits, choices)
    haskey(fixings, 0.0) || error("fixings[0.0], the fixing of the start date, is missing")
    isempty(hits) || !isempty(touches) || error("hits are given, but the product has no touch rule")
    S0s = _spots(fixings[0.0])
    isempty(touches) || length(S0s) == 1 || error("touch rules are for one asset")
    st, w, pending = _replay(dated, entries, τ, fixings, S0s, touches, hits, choices)
    return Product(st, _futureRules(prod.rules, τ, fixings, S0s, pending, w)), S0s
end

function seasoned(prod::Product, τ::Real, fixings::AbstractDict; hits=(), choices=())
    dated, touches = _split(prod)
    return _pastOf(prod, dated, compileProduct(dated; backward=true)[2], touches, τ, fixings, hits, choices)[1]
end

function seasoned(bd::Bermudan, τ::Real, fixings::AbstractDict; hits=(), choices=())
    dated, touches = _split(bd.prod)
    future, S0s = _pastOf(bd.prod, dated, compileProduct(Bermudan(dated, bd.ex); backward=true)[2], touches, τ, fixings, hits, choices)
    keep = findall(t -> !_isPast(t, τ, fixings), bd.ex.dates)
    isempty(keep) && error("no exercise date after the valuation time $τ")
    return Bermudan(future, Exercise(bd.ex.dates[keep] .- τ, ExerciseShift(ClockShift(bd.ex.f, Float64(τ), keep[1] - 1, S0s))))
end

# Bermudan call or put on the basket sum_i w_i S_i, cubic regression on the basket over the strike.
function bermudanBasket(; exDates, weights, strike, isCall=true)
    w = Tuple(Float64.(weights))
    sgn = isCall ? 1.0 : -1.0
    bermudan(exercise=exercise(exDates) do st, m
        b = sum(w .* m.Ss)
        x = b / strike
        max(sgn * (b - strike), 0.0), poly(x, 3)
    end)
end

# ---- products ----

# Payoff max(sum_i w_i S_i(T) - K, 0) at T. One asset with weight 1 is the vanilla call.
function basketCall(; T, weights, strike)
    w = Tuple(Float64.(weights))
    Product(state=(;), rules=[
        on(T) do st, m
            pay(m.payDate, max(sum(w .* m.Ss) - strike, 0.0))
        end])
end

# Forward contract on asset i paid at T.
forward(; T, asset=1) = Product(state=(;), rules=[
    on(T) do st, m
        pay(m.payDate, m.Ss[asset])
    end])

# Best (or worst) of the performances S_i(T)/S_i(0), paid max(x - strike, 0). The strike is in performance units.
function rainbow(; T, strike, kind=:best, n=2)
    kind in (:best, :worst) || error("kind must be :best or :worst")
    best = kind == :best          # a Bool, not a choice of function: a captured function would be called dynamically
    Product(state=(;), rules=[
        on(T) do st, m
            x = best ? maximum(m.perfs) : minimum(m.perfs)
            pay(m.payDate, max(x - strike, 0.0))
        end])
end

# Autocall: -100% at time 0, the coupon when called, notional at maturity if not called.
function autocall(; obs, coupon, barrier)
    Product(rules=[
        on(0.0) do st, m
            pay(m.payDate, -1.0)
        end,
        on(obs[1:end-1]) do st, m
            called = above(m, m.perf, barrier)
            pay(m.payDate, coupon * called), terminate(called)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, 1.0)
        end])
end

# Accumulator: shares accrue while not knocked out (1200 above strike, else 600). A knock-out settles the
# accumulated shares after lag. Settlement on the periodic dates while not knocked out.
function accumulator(; times, periodic, strike, barrier, lag)
    Product(state=(Q=0.0,), rules=[
        on(times) do st, m
            Q = st.Q + 600 + 600 * above(m, m.S, strike)
            called = above(m, m.S, barrier)
            set(Q = Q), pay(m.t + lag, called * Q * (m.S - strike)), terminate(called)
        end,
        on(periodic) do st, m
            set(Q = 0.0), pay(m.payDate, st.Q * (m.S - strike))
        end])
end

# Arithmetic cliquet: capped and floored period returns, summed, then capped and floored at maturity.
function cliquet(; obs, localCap, localFloor, cap, floor, strike, notional=1.0)
    Product(state=(Sprev=m -> m.S0, total=0.0), rules=[
        on(obs) do st, m
            r = m.S / st.Sprev - 1
            set(Sprev = m.S, total = st.total + clamp(r, localFloor, localCap))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, notional * max(min(st.total, cap) - strike, floor))
        end])
end

# Corridor variance swap: squared log returns of the periods whose starting spot is in [L, U], paid at maturity.
function corridorVarSwap(; obs, L, U, K, notional=1.0)
    Product(state=(prev=m -> m.S0, var=0.0), rules=[
        on(obs) do st, m
            inside = between(m, st.prev, L, U)
            set(var = st.var + inside * log(m.S / st.prev)^2, prev = m.S)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, notional * (st.var - K))
        end])
end

# Discrete Asian option on obs (the last one is the payment date). Types:
#   :strike       fixed strike on the average of the spot
#   :performance  fixed strike on the average of S_t / S_0, strike in performance units
#   :spot         floating strike: payoff max(sign (S_T - ratio A), 0)
function asian(; obs, strike, kind=:strike, ratio=1.0, isCall=true)
    kind in (:strike, :performance, :spot) || error("kind must be :strike, :performance or :spot")
    n = length(obs)
    sgn = isCall ? 1.0 : -1.0
    perfAvg, floating = kind == :performance, kind == :spot
    Product(state=(sum=0.0,), rules=[
        on(obs) do st, m
            set(sum = st.sum + (perfAvg ? m.perf : m.S))
        end,
        on(obs[end]) do st, m
            avg = st.sum / n
            pay(m.payDate, floating ? max(sgn * (m.S - ratio * avg), 0.0) : max(sgn * (avg - strike), 0.0))
        end])
end

# Target redemption forward: each fixing pays notional (S - strike), until the positive gains reach the target;
# the fixing that reaches it pays only the remainder of the target.
function tarf(; obs, strike, target, notional=1.0)
    Product(state=(G=0.0,), rules=[
        on(obs) do st, m
            gross = notional * (m.S - strike)
            left = target - st.G
            set(G = st.G + min(max(gross, 0.0), left)), pay(m.payDate, min(gross, left)),
            terminate(above(m, max(gross, 0.0), left))
        end])
end

# Altiplano on n assets: a period's coupon Y is lost if any asset is at or below L times its initial level on an
# observation of that period. Optional notional at maturity.
function altiplano(; obs, payDates, n, L, Y, T, notional=0.0)
    Product(state=(ko=0.0,), rules=[
        on(obs) do st, m
            set(ko = st.ko + (1 - st.ko) * anyBelow(m, m.perfs, L))
        end,
        on(payDates) do st, m
            set(ko = 0.0), pay(m.payDate, Y * (1 - st.ko))
        end,
        on(T) do st, m
            pay(m.payDate, notional)
        end])
end

# Variance swap: notional (annual * sum of squared log returns - K). obs[1] is the start.
function varSwap(; obs, K, notional=1.0, annual=252.0)
    Product(state=(prev=0.0, S2=0.0), rules=[
        on(obs[1]) do st, m
            set(prev = m.S)
        end,
        on(obs[2:end]) do st, m
            set(S2 = st.S2 + log(m.S / st.prev)^2, prev = m.S)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, notional * (annual * st.S2 - K))
        end])
end

# Volatility swap: u sqrt(sum of squared log returns) - K, u the annualisation factor.
function volSwap(; obs, K, u=1.0)
    Product(state=(prev=0.0, S2=0.0), rules=[
        on(obs[1]) do st, m
            set(prev = m.S)
        end,
        on(obs[2:end]) do st, m
            set(S2 = st.S2 + log(m.S / st.prev)^2, prev = m.S)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, u * sqrt(st.S2) - K)
        end])
end

# Geometric Asian call or put on the average of the log spot over obs.
function geometricAsian(; obs, strike, kind=:call)
    n = length(obs)
    sgn = kind == :call ? 1.0 : -1.0
    Product(state=(sumlog=0.0,), rules=[
        on(obs) do st, m
            set(sumlog = st.sumlog + log(m.S))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, max(sgn * (exp(st.sumlog / n) - strike), 0.0))
        end])
end

# KIKO: knock-in at kiLevel (kiDir :down at or below, :up at or above), knock-out the same way with koLevel.
# Type 1: knock-out always active. Type 2: only after knock-in. Type 3: only before knock-in.
function kiko(; obs, K, kiLevel, kiDir=:down, koLevel, koDir=:up, type=1, kind=:call)
    hit(m, level, dir) = dir == :down ? above(m, level, m.S) : above(m, m.S, level)
    sgn = kind == :call ? 1.0 : -1.0
    Product(state=(ki=0.0,), rules=[
        on(obs) do st, m
            active = type == 1 ? 1.0 : (type == 2 ? st.ki : 1 - st.ki)
            set(ki = st.ki + (1 - st.ki) * hit(m, kiLevel, kiDir)), terminate(active * hit(m, koLevel, koDir))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, st.ki * max(sgn * (m.S - K), 0.0))
        end])
end

# Touch options monitored continuously. oneTouch pays payout when S reaches the level, at once or at T. noTouch pays it at T if
# neither level was reached (one of them may be nothing), doubleTouch is its complement, paid at once or at T.
# The payments are made `lag` after the hit or after T.
function oneTouch(; T, level, dir, payout=1.0, atHit=true, from=0.0, to=T, lag=0.0)
    Product(rules=[touch(level; dir=dir, from=from, to=to, lag=lag) do st, m
        pay(atHit ? m.payDate : T + lag, payout), terminate(1.0)
    end, on(T) do st, m
        pay(T, 0.0)
    end])
end
_levels(lower, upper) = [(l, d) for (l, d) in ((lower, :down), (upper, :up)) if l !== nothing]
function doubleTouch(; T, lower=nothing, upper=nothing, payout=1.0, atHit=true, from=0.0, to=T, lag=0.0)
    rules = Any[touch((st, m) -> (pay(atHit ? m.payDate : T + lag, payout), terminate(1.0)), l; dir=d, from=from, to=to, lag=lag) for (l, d) in _levels(lower, upper)]
    Product(rules=push!(rules, on((st, m) -> pay(T, 0.0), T)))
end
function noTouch(; T, lower=nothing, upper=nothing, payout=1.0, from=0.0, to=T, lag=0.0)
    rules = Any[touch((st, m) -> terminate(1.0), l; dir=d, from=from, to=to, lag=lag) for (l, d) in _levels(lower, upper)]
    Product(rules=push!(rules, on((st, m) -> pay(T + lag, payout), T)))
end

# kiko with both levels monitored continuously, and a rebate paid at the knock-out.
function kikoTouch(; T, K, kiLevel, kiDir=:down, koLevel, koDir=:up, type=1, kind=:call, rebate=0.0, lag=0.0)
    sgn = kind == :call ? 1.0 : -1.0
    Product(state=(ki=0.0,), rules=[
        touch(koLevel; dir=koDir, to=T, lag=lag) do st, m
            active = type == 1 ? 1.0 : (type == 2 ? st.ki : 1 - st.ki)
            pay(m.payDate, active * rebate), terminate(active)
        end,
        touch(kiLevel; dir=kiDir, to=T) do st, m
            set(ki = 1.0)
        end,
        on(T) do st, m
            pay(T + lag, st.ki * max(sgn * (m.S - K), 0.0))
        end])
end

# Conditional variance swap spread with knock-out (termsheet CFRV formula).
function _condEquity(S2, days, N, vega1, K1, vega2, K2)
    v1 = vega1 / (2 * K1) .* (1.0e4 * 252 .* S2 ./ N .- K1^2 .* days ./ N)
    v2 = vega2 / (2 * K2) .* (1.0e4 * 252 .* S2 ./ N .- K2^2 .* days ./ N)
    return v1 .- v2
end
function corridorVarKO(; obs, vega1, K1, vega2, K2, lowerPct=0.7, upperPct=1.05, koPct=1.10, koLag=0.0)
    N = length(obs) - 1
    equity(S2, days) = _condEquity(S2, days, N, vega1, K1, vega2, K2)
    Product(state=(S0=0.0, prev=0.0, S2=0.0, days=0.0), rules=[
        on(obs[1]) do st, m
            set(S0 = m.S, prev = m.S)
        end,
        on(obs[2:end]) do st, m
            lo, hi = lowerPct * st.S0, upperPct * st.S0
            inRange = between(m, st.prev, lo, hi) * between(m, m.S, lo, hi)
            koHit = above(m, m.S, koPct * st.S0)
            S2 = st.S2 + inRange * log(m.S / st.prev)^2
            days = st.days + inRange
            set(S2 = S2, days = days, prev = m.S), pay(m.t + koLag, koHit * equity(S2, days)), terminate(koHit)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, equity(st.S2, st.days))
        end])
end

# Single-period total return swap on one share, receiver of the equity return, paying the floating rate plus spread
# (par identity: +N at the start, -N at the end). Dividends N q S_d / S_start at the dividend dates.
function totalReturnSwap(; start=0.0, T, notional=1.0, spread=0.0, dividends=())
    rules = Any[on(start) do st, m
        set(S0 = m.S), pay(m.payDate, -notional)
    end]
    for (d, q) in dividends
        push!(rules, on(d) do st, m
            pay(m.payDate, notional * q * m.S / st.S0)
        end)
    end
    push!(rules, on(T) do st, m
        pay(m.payDate, notional * (m.S / st.S0 - 1) + notional * (1 - spread * (T - start)))
    end)
    Product(state=(S0=0.0,), rules=rules)
end

priceReturnSwap(; start=0.0, T, notional=1.0, spread=0.0) =
    totalReturnSwap(start=start, T=T, notional=notional, spread=spread, dividends=())

# Index total return swap with periodic resets: dates[1] is the start. Each reset pays the index return and the
# floating leg on the previous notional N I_{k-1}.
function indexReturnSwap(; dates, notional=1.0, spread=0.0)
    n = length(dates)
    Product(state=(I=0.0, tp=0.0), rules=[
        on(dates[1]) do st, m
            set(I = m.S, tp = m.t), pay(m.payDate, -notional * m.S)
        end,
        on(dates[2:n-1]) do st, m
            tau = m.t - st.tp
            set(I = m.S, tp = m.t),
            pay(m.payDate, notional * (m.S - st.I) + notional * st.I * (1 - spread * tau) - notional * m.S)
        end,
        on(dates[n]) do st, m
            tau = m.t - st.tp
            pay(m.payDate, notional * (m.S - st.I) + notional * st.I * (1 - spread * tau))
        end])
end

# Linear spread of several shares at T: sum_i w_i S_i(T) - constant.
function spreadSwap(; T, weights, constant=0.0)
    w = Tuple(Float64.(weights))
    Product(state=(;), rules=[
        on(T) do st, m
            pay(m.payDate, sum(w .* m.Ss) - constant)
        end])
end

# Dividend swap: dividends yields[k] S(obs[k]) per share, the receiver gets notional (sum of dividends - strike) at T.
# m.k is the position of the date in the schedule, so one rule covers all the dates.
function dividendSwap(; obs, yields, strike, notional=1.0)
    q = Tuple(Float64.(yields))
    Product(state=(div=0.0,), rules=[
        on(obs) do st, m
            set(div = st.div + q[m.k] * m.S)
        end,
        on(obs[end]) do st, m
            pay(m.payDate, notional * (st.div - strike))
        end])
end

# Elevator note: at each observation and at maturity, pays notional max(0, P - 1 - N), P = S / S0 and N the sum
# of the coupons already paid.
function elevatorNote(; obs, notional=1.0)
    Product(state=(N=0.0,), rules=[
        on(obs) do st, m
            c = max(m.perf - 1 - st.N, 0.0)
            set(N = st.N + c), pay(m.payDate, notional * c)
        end])
end

# Accumulating forward to a target: tarf with a leverage on the losing side, and the choice of the last payment when the
# gains reach the target: :exact (only the remainder of the target), :full (the whole gain) or :none. isCall=false sells.
function leveragedTarf(; obs, strike, target, leverage=2.0, notional=1.0, isCall=true, last=:exact)
    last in (:exact, :full, :none) || error("last must be :exact, :full or :none")
    sgn = isCall ? 1.0 : -1.0
    Product(state=(G=0.0,), rules=[
        on(obs) do st, m
            x = sgn * (m.S - strike)
            gain, loss = max(x, 0.0), min(x, 0.0)
            left = target - st.G
            hit = above(m, gain, left)
            final = last == :exact ? left : (last == :full ? gain : zero(gain))
            set(G = min(st.G + gain, target)),
            pay(m.payDate, notional * (leverage * loss + (1 - hit) * gain + hit * final)), terminate(hit)
        end])
end

# Memory express certificate on one share: a coupon at each date where S is at or above barrier (in performance), with the
# coupons missed before. Redeemed at par at the first date, before the last, where S is at or above callLevel. At the last
# date, par at or above the barrier, else the share.
function memoryExpress(; obs, coupon, barrier, callLevel=1.0, notional=1.0, lag=0.0)
    Product(state=(missed=0.0,), rules=[
        on(obs[1:end-1]; lag=lag) do st, m
            paid, called = above(m, m.perf, barrier), above(m, m.perf, callLevel)
            set(missed = (1 - paid) * (st.missed + 1)),
            pay(m.payDate, notional * (paid * coupon * (st.missed + 1) + called)), terminate(called)
        end,
        on(obs[end]; lag=lag) do st, m
            paid = above(m, m.perf, barrier)
            pay(m.payDate, notional * (paid * (1 + coupon * (st.missed + 1)) + (1 - paid) * m.perf))
        end])
end

# Cliquet with gearing (index annuity hedge): each period pays the capped positive return on a gearing, which then grows by
# this return and is multiplied by M, and the next premium on the new gearing (none at the last date).
function gearedCliquet(; obs, cap, multiplier=1.0, premium=0.0, notional=1.0)
    Product(state=(Sprev=m -> m.S0, gearing=1.0), rules=[
        on(obs) do st, m
            R = clamp(m.S / st.Sprev - 1, 0.0, cap)
            gearing = st.gearing * (1 + R) * multiplier
            set(Sprev = m.S, gearing = gearing),
            pay(m.payDate, notional * (st.gearing * R - (m.isLast ? 0.0 : premium * gearing)))
        end])
end

# Fixed-strike lookback call on the maximum of the observations.
function lookbackMaxCall(; obs, strike, notional=1.0)
    Product(state=(M=0.0,), rules=[
        on(obs) do st, m
            set(M = max(st.M, m.S))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, notional * max(st.M - strike, 0.0))
        end])
end

# Call on dispersion: R_i the returns, DISP = mean |R_i - mean R|, pays notional max(DISP - K, 0) at T.
function dispersionCall(; obs, n, K=0.24, notional=1.0)
    Product(state=(;), rules=[
        on(obs[end]) do st, m
            R = m.perfs .- 1
            Rbar = sum(R) / n
            pay(m.payDate, notional * max(sum(abs.(R .- Rbar)) / n - K, 0.0))
        end])
end

# Worst-of autocall on n assets: called when the worst performance is at or above barrier, coupon when at or above
# couponBarrier. At maturity, notional if the worst is at or above protection, else notional times the worst.
function worstOfAutocall(; obs, n, barrier, couponBarrier, coupon, protection=0.0, notional=1.0)
    Product(rules=[
        on(obs[1:end-1]) do st, m
            worst = minimum(m.perfs)
            called = above(m, worst, barrier)
            pay(m.payDate, notional * (called + coupon * above(m, worst, couponBarrier))), terminate(called)
        end,
        on(obs[end]) do st, m
            worst = minimum(m.perfs)
            protected = above(m, worst, protection)
            pay(m.payDate, notional * (protected + (1 - protected) * worst + coupon * above(m, worst, couponBarrier)))
        end])
end


# ==== the library generators as sources of both grammars, and gradients ====
# Any path generator of the library (AQFED.MonteCarlo.PathGen) as a source of the DSL: SchemePathGen (Heston, Schobel-Zhu,
# Heston-LV, Schobel-Zhu-LV), LVPathGen (local volatility, any number of assets) and GaussianPathGen (Black with a
# volatility term structure, any number of assets, optional Hull-White rate). The generator's dates are the book's dates.
#
# Pseudo-random numbers: each block has its own stream, seeded from its first path. Scrambled Sobol: each block skips to
# its first path in the sequence of its task, so the paths do not depend on the blocks or on the threads.
#
# bookGradient: the gradient of the book's value with respect to model inputs θ, the generator rebuilt from θ by a
# function, in the number type of ForwardDiff (:forward) or by Enzyme in reverse mode (:reverse), over self-scheduled
# blocks.

# The block of a worker: the buffer of the generator and its workspace. S, V, W, IW are the fields the engines read
# (W and IW are the short rate state x and its integral).
struct GenBlock{T,WS}
    S::Array{T,3}
    V::Array{T,3}
    W::Matrix{T}
    IW::Matrix{T}
    buf::MC.PathBuffer{T}
    ws::WS
end
function GenBlock(g::MC.PathGen, rows::Int)
    b = MC.pathBuffer(g, rows)
    return GenBlock(b.S, b.V, b.X, b.IX, b, MC.pathWorkspace(g))
end

function newBuffer(g::MC.PathGen, ng, block)
    ng == length(MC.observationDates(g)) || error("the generator's dates are not the product's dates")
    return GenBlock(g, block)
end

# Scrambled Sobol (Owen) of the run, seeded. The scrambling is costly to set up (Owen trees for every dimension), so
# each task keeps its sequence: a block only skips to its first path. The cache is task-local, so no two tasks share
# the state of a sequence.
function newSobolSeq(nd::Int, nTotal::Int, seed::Integer)
    key = [UInt64(seed), 0xdeadbeefcafebabe, 0xFEE1DEADFEE1DEAD, 0xdeadbeefcafebabe]
    return ScrambledSobolSeq(nd, nTotal, Owen(30, ScramblingRngAdapter(Blabla8(key))))
end
function sobolSeq(nd::Int, nTotal::Int, seed::Integer)
    cache = get!(() -> Dict{Tuple{Int,Int,Int},Any}(), task_local_storage(), :PathLibSobol)::Dict{Tuple{Int,Int,Int},Any}
    return get!(() -> newSobolSeq(nd, nTotal, seed), cache, (nd, nTotal, Int(seed)))
end

# Generators of the library on the dates of a book. With Sobol' numbers (qmc = true) the Brownian bridge, built block by
# block on demand (MC.transformByDim!), halves the error of most products for a few percent of the time. With
# pseudo-random numbers it changes nothing but the paths.
hestonGen(model::Union{HestonModel,DoubleHestonModel}, spot::Real, ds; dt=1 / 200, method::MC.PathGenerator=MC.FullTruncation(),
    withBB::Bool=true) =
    MC.schemePathGen(model, Float64(spot), ds; dt=dt, method=method, withBB=withBB)
lvGen(models::Vector{<:LocalVolatilityModel}, spots, corr, ds; dtmax=1 / 200, withBB::Bool=true) =
    MC.lvPathGen(models, Float64.(spots), Float64.(corr), ds; dt=dtmax, withBB=withBB)

# Pseudo-random paths are addressed by path and dimension as Sobol points are, so they do not depend on the block size.
_rng(g::MC.PathGen, start, nTotal, seed, qmc) = qmc ? (sobolSeq(MC.pathDims(g), nTotal, seed), start) :
    (AbstractRNGSeq(Chacha8SIMD(UInt64, seed), MC.pathDims(g)), start)

function fillPaths!(blk::GenBlock, g::MC.PathGen, ds, start::Int, rows::Int; seed::Integer=1234, qmc::Bool=false,
    nTotal::Int=start + rows)
    ds == MC.observationDates(g) || error("the product's dates do not match the generator's dates")
    rng, first = _rng(g, start, nTotal, seed, qmc)
    MC.fillPaths!(blk.buf, g, blk.ws, rng, first, rows)
    return blk
end

auxWidth(g::MC.PathGen) = MC.naux(g)
dfTo(g::MC.PathGen, t::Real, W, IW, T::Real) = MC.pathDiscount(g, W, IW, t, T)
dfTo(g::MC.PathGen, t::Real, W, IW, T::Real, gi::Int) = MC.pathDiscount(g, W, IW, t, T, gi)

# ---- gradients ----

# The generator seen by the products under Enzyme: discount factors by the formula, not the tables on the dates (the
# adjoint of a table read on every payment of every path costs five times the whole rest of the reverse pass).
struct FormulaDiscount{G}
    g::G
end
dfTo(f::FormulaDiscount, t::Real, W, IW, T::Real, gi::Int) = MC.pathDiscount(f.g, W, IW, t, T)
_evalModel(g, ::Val{false}) = g
_evalModel(g, ::Val{true}) = FormulaDiscount(g)

# Value of a block: the weighted sum over the products and the paths, the generator built from θ.
function blockBookValue(θ::AbstractVector{T}, mkGen, prods::Tuple, entries::Tuple, weights, cfg, rng, first, rows,
    ::Val{N}, formula::Val=Val(false), lanes::Tuple=map(_ -> false, prods)) where {T,N}
    g = mkGen(θ)
    buf = MC.pathBuffer(g, rows)
    MC.fillScratch!(buf, g, MC.newScratch(g, rows), rng, first, rows)    # typed scratch, no Dict{Int,Any}: Enzyme
    S0s = ntuple(i -> g.spots[i], Val(N))
    return _sumProducts(zero(eltype(buf.S)), prods, entries, lanes, weights, 1, cfg, _evalModel(g, formula), buf, S0s,
        rows)
end
_sumProducts(acc, ::Tuple{}, ::Tuple{}, ::Tuple{}, weights, k, cfg, g, buf, S0s, rows) = acc
function _sumProducts(acc::T, prods::Tuple, entries::Tuple, lanes::Tuple, weights, k, cfg, g, buf, S0s, rows) where {T}
    pv = Vector{T}(undef, rows)
    if first(lanes)
        evalLanes!(pv, cfg, first(prods), first(entries), g, buf.S, buf.X, buf.IX, S0s, buf.LW)
    else
        evalPaths!(pv, cfg, first(prods), first(entries), g, buf.S, buf.X, buf.IX, S0s, buf.LW)
    end
    return _sumProducts(acc + weights[k] * sum(pv), Base.tail(prods), Base.tail(entries), Base.tail(lanes), weights,
        k + 1, cfg, g, buf, S0s, rows)
end

# Reverse mode: the method is in the Enzyme extension (ext/AQFEDEnzymeExt.jl), loaded by `using Enzyme`.
function _enzymeBlock! end
_enzymeBlock!(args...) = error("bookGradient(...; mode = :reverse) needs Enzyme: run `using Enzyme` first")

"""
    bookGradient(mkGen, θ, book, n; mode=:forward, weights=ones, seed=1234, qmc=true, block, nT, cfg=Digital(),
        lanes=(mode == :forward))

Value and gradient of sum_k weights[k] * value_k (the mean over n paths of PathLib product k of the book), with respect
to θ, where mkGen(θ) builds the generator on the book's dates in the number type of θ. Returns (value, gradient,
standard error of each gradient entry by batch means over the blocks). mode = :forward (ForwardDiff, blocks of 1024)
or :reverse (Enzyme, blocks of 64). lanes evaluates the products that allow it 8 paths at a time (the same values):
the default in forward mode, where it is faster; in reverse mode the per-path engine is faster.
"""
function bookGradient(mkGen, θ::AbstractVector{Float64}, book, n::Int; mode::Symbol=:forward, weights=ones(length(book.prods)),
    seed::Integer=1234, qmc::Bool=true, block::Int=(mode == :forward ? 1024 : 64), nT::Int=Threads.nthreads(),
    cfg=Digital(), lanes::Bool=(mode == :forward))
    all(p -> p isa Product, book.prods) || error("bookGradient needs PathLib products")
    g0 = mkGen(θ)
    MC.observationDates(g0) == book.ds || error("the generator's dates are not the book's dates")
    N = MC.nassets(g0)
    nb = cld(n, block)
    P, E, w = Tuple(book.prods), Tuple(book.entries), Tuple(Float64.(weights))
    # lanes by default in forward mode only: ForwardDiff is 1.3-1.4 times faster on lanes, Enzyme 1.3-1.9 times slower
    # (its tape stores the state arrays of each date)
    L = Tuple(lanesFlags(book, g0; cfg=cfg, mode=lanes))
    vals = zeros(nb)
    grads = zeros(length(θ), nb)
    counter = Threads.Atomic{Int}(0)
    tasks = [Threads.@spawn begin
        while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
            s = (b - 1) * block
            rows = min(block, n - s)
            if mode == :forward
                # one sequence per block: the dual numbers make several passes over the same paths
                f = x -> blockBookValue(x, mkGen, P, E, w, cfg, _rng(g0, s, n, seed, qmc)..., rows, Val(N), Val(false), L)
                res = ForwardDiff.DiffResults.GradientResult(θ)
                ForwardDiff.gradient!(res, f, θ)
                vals[b] = ForwardDiff.DiffResults.value(res)
                grads[:, b] .= ForwardDiff.DiffResults.gradient(res)
            else
                rng, first = _rng(g0, s, n, seed, qmc)
                dθ = zeros(length(θ))
                _enzymeBlock!(dθ, θ, mkGen, P, E, w, cfg, rng, first, rows, Val(N), Val(true), L)
                vals[b] = blockBookValue(θ, mkGen, P, E, w, cfg, _rng(g0, s, n, seed, qmc)..., rows, Val(N), Val(false), L)
                grads[:, b] .= dθ
            end
        end
    end for _ in 1:nT]
    foreach(wait, tasks)
    rows = [min(block, n - (b - 1) * block) for b in 1:nb]
    grad = vec(sum(grads; dims=2)) ./ n
    # batch means: the block sums against rows times the mean
    se = [sqrt(sum((grads[j, b] - rows[b] * grad[j])^2 for b in 1:nb) / (nb - 1) * nb) / n for j in eachindex(θ)]
    return sum(vals) / n, grad, se
end

# ==== books: many products on one generation of the paths ====
# Pricing many payoffs at once. A book is a list of products whose dates are merged into one grid, so one set of
# paths serves every product. Two parallel designs are given, on the same paths, so they give the same prices:
#   :dynamic    each worker takes the next block from an atomic counter (self-scheduling), generates it and
#               evaluates every product on it. One buffer per worker.
#   :twolevel   help-first queue of (block, product group) items: a block is generated once and its groups are
#               evaluated by any worker, the buffer returns to the pool when its last group is done. Two buffers per
#               worker.
# A static split, a generate/evaluate pipeline and a store-all design were also measured (prototypes/mc_dsl/book_bench.jl
# in git history up to 7683659) and removed: none was faster than :dynamic, and the latter two need more memory.

compileAny(p::Product) = compileProduct(p)
evalAny(cfg, p::Product, entries, src, buf, rows) = evalBlock(cfg, p, entries, src, buf, rows)

struct Book
    prods::Vector{Any}
    ds::Vector{Float64}
    entries::Vector{Vector}
end

# Merges the dates of the products into one grid and points each product's entries at it.
function Book(prods::AbstractVector)
    compiled = [compileAny(p) for p in prods]
    ds = sort(unique(vcat([c[1] for c in compiled]...)))
    entries = Vector[[merge(e, (g=findfirst(==(e.t), ds),)) for e in c[2]] for c in compiled]
    return Book(Vector{Any}(collect(prods)), ds, entries)
end

newBlock(src, ng, block) = newBuffer(src, ng, block)

fillBook!(buf, src, ds, s, rows, n; seed, qmc) =
    fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=qmc, nTotal=n)

function evalProducts!(pvs, book, src, buf, s, rows, ks, lanes=falses(length(book.prods)))
    for k in ks
        p = book.prods[k]
        if p isa Product
            blockValues!(view(pvs[k], s+1:s+rows), Digital(), p, book.entries[k], src, buf, rows, lanes[k])
        else
            pvs[k][s+1:s+rows] .= evalAny(Digital(), p, book.entries[k], src, buf, rows)
        end
    end
end

blockRange(b, block, n) = ((b - 1) * block, min(block, n - (b - 1) * block))

# Prices every product of the book on n shared paths with the given design. Returns the vector of means and the
# number of path buffers the design holds at its peak.
# lanes = true evaluates on lanes (W paths at a time, the same values) the products that run on them (lanesOK), the
# others one path at a time. Products that terminate early (autocall) gain little or nothing on lanes.
function priceBook(book::Book, src, n::Int; design::Symbol=:dynamic, seed=1234, qmc=true, block=4096,
    nT=Threads.nthreads(), groups=4, lanes::Bool=true, ev=nothing)
    K = length(book.prods)
    ng = length(book.ds)
    nb = cld(n, block)
    validateBook(book, src)
    flags = lanesFlags(book, src; mode=lanes)
    ev === nothing && (ev = (pvs, book, src, buf, s, rows, ks) -> evalProducts!(pvs, book, src, buf, s, rows, ks, flags))
    pvs = [Vector{Float64}(undef, n) for _ in 1:K]
    allK = 1:K
    BufT = typeof(newBlock(src, ng, 1))                 # buffer type of the source
    nBuffers = 0
    if design == :dynamic
        nBuffers = nT
        counter = Threads.Atomic{Int}(0)
        tasks = [Threads.@spawn begin
            buf = newBlock(src, ng, block)
            while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
                s, rows = blockRange(b, block, n)
                fillBook!(buf, src, book.ds, s, rows, n; seed=seed, qmc=qmc)
                ev(pvs, book, src, buf, s, rows, allK)
            end
        end for _ in 1:nT]
        foreach(wait, tasks)
    elseif design == :twolevel
        G = min(groups, K)
        grp = [((g-1)*K÷G+1):(g*K÷G) for g in 1:G]
        nBuffers = 2 * nT
        free = Channel{BufT}(nBuffers)
        for _ in 1:nBuffers
            put!(free, newBlock(src, ng, block))
        end
        work = Channel{Tuple{Int,BufT,Int}}(nBuffers * G)
        left = Dict{UInt,Threads.Atomic{Int}}()          # groups still to evaluate, per buffer
        lk = ReentrantLock()
        tryTake(ch) = lock(lk) do
            isready(ch) ? take!(ch) : nothing
        end
        nextBlock = Threads.Atomic{Int}(0)
        done = Threads.Atomic{Int}(0)
        tasks = [Threads.@spawn begin
            while done[] < nb * G
                item = tryTake(work)
                if item !== nothing
                    b, buf, g = item
                    s, rows = blockRange(b, block, n)
                    ev(pvs, book, src, buf, s, rows, grp[g])
                    cnt = lock(lk) do
                        left[objectid(buf)]
                    end
                    if Threads.atomic_sub!(cnt, 1) == 1
                        put!(free, buf)
                    end
                    Threads.atomic_add!(done, 1)
                    continue
                end
                buf = tryTake(free)
                if buf !== nothing
                    b = Threads.atomic_add!(nextBlock, 1) + 1
                    if b <= nb
                        s, rows = blockRange(b, block, n)
                        fillBook!(buf, src, book.ds, s, rows, n; seed=seed, qmc=qmc)
                        lock(lk) do
                            left[objectid(buf)] = Threads.Atomic{Int}(G)
                        end
                        for g in 1:G
                            put!(work, (b, buf, g))
                        end
                        continue
                    end
                    put!(free, buf)
                end
                yield()
            end
        end for _ in 1:nT]
        foreach(wait, tasks)
    else
        error("unknown design $design")
    end
    return [mean(p) for p in pvs], nBuffers
end

validateBook(book, src) = foreach(p -> p isa Product &&
    validate(p, src.spots; aux=ntuple(_ -> 1.0, auxWidth(src))), book.prods)

# The recommended pricer, lean on memory: self-scheduled blocks, one buffer per worker, and per product only the
# sum and the sum of squares of each block (summed in block order, so the result does not depend on the threads).
# Memory: nT path buffers plus 2 * products * blocks numbers; no value per path is kept.
# Returns the means and the standard errors of the products, and for each product its estimates on the first paths
# (MC.MCConvergenceResult: at the block boundaries past each power of two, from the block sums, so nothing more is kept).
function priceBookStats(book::Book, src, n::Int; seed=1234, qmc=true, block=4096, nT=Threads.nthreads(), cfg=Digital(),
    minSamples=block, lanes::Bool=true)
    K = length(book.prods)
    ng = length(book.ds)
    nb = cld(n, block)
    validateBook(book, src)
    flags = lanesFlags(book, src; cfg=cfg, mode=lanes)
    s1 = zeros(K, nb)
    s2 = zeros(K, nb)
    counter = Threads.Atomic{Int}(0)
    tasks = [Threads.@spawn begin
        buf = newBlock(src, ng, block)
        pv = Vector{Float64}(undef, block)
        while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
            s, rows = blockRange(b, block, n)
            fillBook!(buf, src, book.ds, s, rows, n; seed=seed, qmc=qmc)
            for k in 1:K
                v = blockValues!(pv, cfg, book.prods[k], book.entries[k], src, buf, rows, flags[k])
                s1[k, b] = sum(v)
                s2[k, b] = sum(abs2, v)
            end
        end
    end for _ in 1:nT]
    foreach(wait, tasks)
    mu = vec(sum(s1; dims=2)) ./ n
    se = sqrt.(max.(vec(sum(s2; dims=2)) ./ n .- mu .^ 2, 0.0) .* (n / (n - 1)) ./ n)
    rows = [blockRange(b, block, n)[2] for b in 1:nb]
    conv = [MC.convergenceFromBlocks(view(s1, k, :), view(s2, k, :), rows; minSamples=minSamples) for k in 1:K]
    return mu, se, conv
end
# the values of one block, written in the worker's own vector for PathLib products: on lanes (lanes = true, the
# product must run on lanes, see lanesOK) or one path at a time; the same values
blockValues!(pv, cfg, p::Product, entries, src, buf, rows, lanes::Bool=false) = lanes ?
    evalLanes!(view(pv, 1:rows), cfg, p, entries, src, buf.S, buf.W, buf.IW, Tuple(Float64.(src.spots)), buf.buf.LW;
        work=_laneWork()) :
    evalPaths!(view(pv, 1:rows), cfg, p, entries, src, view(buf.S, 1:rows, :, :), view(buf.W, 1:rows, :),
        view(buf.IW, 1:rows, :), Tuple(Float64.(src.spots)), view(buf.buf.LW, 1:rows, :))

# Separate runs: each product on its own grid, generating its own paths (one run per product).
function priceSeparate(prods, mkSrc, n::Int; seed=1234, qmc=true, block=4096)
    return [priceBook(Book([p]), mkSrc(compileAny(p)[1]), n; design=:dynamic, seed=seed, qmc=qmc,
        block=block)[1][1] for p in prods]
end

# Bytes of one path buffer.
bufBytes(src, book, block) = Base.summarysize(newBlock(src, length(book.ds), block))

# lib: the module of the products (PathLib).
# ---- books ----

# 32 one-asset products on monthly dates over two years.
function singleAssetBook(lib=@__MODULE__)
    m = collect(1:24) ./ 12
    q = collect(3:3:24) ./ 12
    prods = []
    for (c, bar) in ((0.02, 1.0), (0.03, 1.0), (0.04, 1.05), (0.05, 0.95), (0.06, 1.1), (0.08, 1.0))
        push!(prods, lib.autocall(obs=m, coupon=c / 12, barrier=bar))
        push!(prods, lib.autocall(obs=q, coupon=c / 4, barrier=bar))
    end
    for K in (90.0, 100.0, 110.0)
        push!(prods, lib.asian(obs=m, strike=K))
        push!(prods, lib.lookbackMaxCall(obs=m, strike=K))
        push!(prods, lib.basketCall(T=2.0, weights=[1.0], strike=K))
    end
    push!(prods, lib.asian(obs=m, strike=1.0, kind=:performance))
    push!(prods, lib.asian(obs=m, strike=1.0, kind=:spot, isCall=false))
    for (cap, fl) in ((0.05, -0.05), (0.08, -0.03))
        push!(prods, lib.cliquet(obs=q, localCap=cap, localFloor=fl, cap=0.4, floor=0.0, strike=0.0))
    end
    push!(prods, lib.kiko(obs=q, K=100.0, kiLevel=85.0, kiDir=:down, koLevel=115.0, koDir=:up))
    push!(prods, lib.kiko(obs=q, K=100.0, kiLevel=80.0, kiDir=:down, koLevel=120.0, koDir=:up, kind=:put))
    push!(prods, lib.corridorVarSwap(obs=m, L=80.0, U=120.0, K=0.04))
    push!(prods, lib.tarf(obs=m[1:12], strike=100.0, target=0.2))
    push!(prods, lib.tarf(obs=m, strike=95.0, target=0.3))
    push!(prods, lib.forward(T=2.0))
    push!(prods, lib.forward(T=1.0))
    return prods
end

# 24 three-asset products on quarterly dates over two years.
function basketBook(lib=@__MODULE__)
    q = collect(3:3:24) ./ 12
    prods = []
    for (bar, cb, c) in ((1.0, 0.8, 0.02), (1.0, 0.7, 0.025), (1.05, 0.8, 0.03), (0.95, 0.75, 0.02),
        (1.0, 0.6, 0.015), (1.1, 0.8, 0.035))
        push!(prods, lib.worstOfAutocall(obs=q, n=3, barrier=bar, couponBarrier=cb, coupon=c, protection=0.7))
    end
    for K in (0.9, 1.0, 1.1), kind in (:best, :worst)
        push!(prods, lib.rainbow(T=2.0, strike=K, kind=kind, n=3))
    end
    for K in (90.0, 100.0, 110.0)
        push!(prods, lib.basketCall(T=2.0, weights=[1/3, 1/3, 1/3], strike=K))
        push!(prods, lib.basketCall(T=1.0, weights=[0.5, 0.3, 0.2], strike=K))
    end
    for L in (0.7, 0.8)
        push!(prods, lib.altiplano(obs=q, payDates=q[2:2:end], n=3, L=L, Y=0.05, T=2.0))
    end
    for i in 1:3
        push!(prods, lib.forward(T=2.0, asset=i))
    end
    return prods
end

# ==== the cliquet calibration of the library with the language as pricer ====
# The cliquet calibration of AQFED (VolatilityModels.calibrateCliquets and variants) with the payoff DSL as pricer:
# dslCliquetPricer has the signature of the library pricer (simulate_outputs) and is passed as `pricer`.
#
# The paths are those of the library: the scheme generator on the dates of the payoff, the Sobol sequence of the
# calibration (Owen-scrambled from the seed, common to every parameter set). The DSL evaluates the cliquets (any
# CliquetOption of the ListPayoff) block by block, on all threads, in the number type of the model (ForwardDiff).

# The library CliquetOption as a DSL product: the returns between consecutive dates of its schedule (the first date
# starts the first period), capped and floored, summed, capped and floored at the last date.
function dslCliquet(c::MC.CliquetOption)
    obs = c.schedule.observationTimes
    Product(state=(Sprev=0.0, total=0.0), rules=[
        on(obs[1]) do st, m
            set(Sprev = m.S)
        end,
        on(obs[2:end]) do st, m
            set(Sprev = m.S, total = st.total + clamp(m.S / st.Sprev - 1, c.localFloor, c.localCap))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, max(min(st.total, c.cap) - c.strike, c.floor))
        end])
end
_cliquets(p::MC.ListPayoff) = [dslCliquet(c) for c in p.list]
_cliquets(p::MC.CliquetOption) = [dslCliquet(p)]

calibrationSeq(nd, n, seed) = (rng = Chacha8SIMD(UInt32); seed!(rng, seed); ScrambledSobolSeq(nd, n, Owen(31, ScramblingRngAdapter(rng))))

const _cliquetBooks = Dict{UInt64,Book}()     # the book of a payoff, compiled once

function dslCliquetPricer(model, spot, payoff, n, config, ndim; seed=42, block=4096, nT=Threads.nthreads())
    dates = MC.specificTimes(payoff)
    g = MC.schemePathGen(model, spot, dates; dt=config.maxdt, method=config.method, withBB=config.method.withBB,
        mindt=config.mindt, tstop=config.tstop, maxdt=config.maxdt)
    book = get!(() -> Book(_cliquets(payoff)), _cliquetBooks, objectid(payoff))
    book.ds == dates || error("the cliquets are not on the dates of the payoff")
    T = MC.numberType(g)
    K = length(book.prods)
    nb = cld(n, block)
    s1 = zeros(T, K, nb)
    s2 = zeros(T, K, nb)
    counter = Threads.Atomic{Int}(0)
    S0s = (g.spots[1],)
    @sync for _ in 1:min(nT, nb)
        Threads.@spawn begin
            seq = calibrationSeq(MC.pathDims(g), n, seed)      # a sequence per task (its state is not shared)
            buf = MC.pathBuffer(g, block)
            ws = MC.pathWorkspace(g)
            pv = Vector{T}(undef, block)
            while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
                s = (b - 1) * block
                rows = min(block, n - s)
                MC.fillPaths!(buf, g, ws, seq, s, rows)
                p = rows == block ? pv : view(pv, 1:rows)
                for k in 1:K
                    evalPaths!(p, Digital(), book.prods[k], book.entries[k], g, buf.S, buf.X, buf.IX, S0s, buf.LW)
                    s1[k, b] = sum(p)
                    s2[k, b] = sum(abs2, p)
                end
            end
        end
    end
    m = vec(sum(s1; dims=2)) ./ n
    se = sqrt.(max.(vec(sum(s2; dims=2)) ./ n .- m .^ 2, 0) ./ (n - 1))
    return m, se
end

include("path_lanes.jl")

export @lanes, Lanes, lanesOK, evalLanes!
export hestonGen, lvGen, GenBlock, bookGradient, blockBookValue, FormulaDiscount, Book, priceBook, priceBookStats, priceSeparate,
    singleAssetBook, basketBook, compileAny, evalAny, newBlock, fillBook!, blockRange, validateBook, bufBytes,
    dslCliquet, dslCliquetPricer, calibrationSeq, priceBermudan, validate, evalPaths!, evalBlock

end # module
