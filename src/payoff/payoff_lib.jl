# The first grammar of the payoff language: broadcast rules on blocks of paths (see PathLib for the per-path grammar).
# Payoff library: Monte-Carlo payoffs as threaded-state rules, for one or several assets.
#
# Usage
#   model = assetModel(spots, vols, r0, sigmaR, corr)   corr: correlation of (rate, asset 1, ..., asset n)
#   model = HoLee(spot, sigmaS, rho, r0, sigmaR)        one asset, rho between asset and rate
#   prod  = autocall(obs = ..., coupon = 0.05, barrier = 1.0)
#   mean, se, pvs = price(Digital(), prod, model, 100_000)     or price(Logistic(0.5), ...) for AD
#
# A product is a state and a list of rules. A rule runs on dates and receives the state and the market:
#   on(dates; lag = 0.0) do st, m
#       ... the last expression is the value: the new state, or (state, payment) or (state, (payments...))
#   end
#   st          state of the path, read with st.name
#   m.S         spot of asset 1 on this date, m.Ss all spots
#   m.t         this date, m.payDate this date plus the rule's lag
#   above(m, a, b)  1 if a >= b, digital or smoothed according to the run option
#   pay(date, amount)            cash flow, discounted by the engine
#   set(name = value, ...)       new value of a state field
# The engine discounts payments from their date using the model, so products never mention discounting.
#
# Rules are written with broadcasting (.+, .*, min., max., clamp.). The same rule text runs on one path
# (scalars) and on a block of paths (vectors). The engine runs blocks of paths through the event dates.
#
# Model: each asset is log-normal under the bank-account measure, the rate is Ho-Lee with a flat initial curve.
# The rate and the assets are correlated through the correlation matrix, applied by a Cholesky factor.
# Random normals per date and path: index 1 drives the rate, index 2 the integral of the rate,
# indices 3 to n+2 the assets (the correlated vector is the Cholesky factor times (1, 3, ..., n+2)).

module PayoffLib

using Random, Statistics
import AQFED.MonteCarlo as MC

export MCModel, Model, HoLee, assetModel, Digital, Logistic, above, on, set, pay, @rule, Product, price, priceScalar
export varSwap, volSwap, geometricAsian, kiko, corridorVarKO
export totalReturnSwap, priceReturnSwap, indexReturnSwap, spreadSwap, dividendSwap
export elevatorNote, lookbackMaxCall, dispersionCall, worstOfAutocall
export choose, priceFast, basketCall, forward, rainbow, autocall, accumulator, cliquet, corridorVarSwap, asian, tarf, altiplano

# ---- run options ----

struct Digital end
struct Logistic
    eps::Float64
end

indicator(::Digital, x) = x >= 0 ? 1.0 : 0.0
# Overflow-safe logistic: exp is only taken of a non-positive argument, so AD never sees Inf/Inf
function indicator(c::Logistic, x)
    x >= 0 ? inv(1 + exp(-x / c.eps)) : (e = exp(x / c.eps); e / (1 + e))
end

# ---- model ----

abstract type MCModel end

struct Model{T} <: MCModel
    spots::Vector{T}
    vols::Vector{T}
    r0::T
    sigmaR::T
    L::Matrix{T}              # Cholesky factor of the correlation of (rate, assets)
end

function cholesky_lower(C::AbstractMatrix)
    m = size(C, 1)
    L = zeros(eltype(C), m, m)
    for j in 1:m, i in j:m
        s = C[i, j] - sum(L[i, k] * L[j, k] for k in 1:j-1; init=0.0)
        L[i, j] = i == j ? sqrt(s) : s / L[j, j]
    end
    return L
end

# Takes the correlation matrix and stores its Cholesky factor (the struct's own constructor takes the factor)
function assetModel(spots, vols, r0, sigmaR, corr::AbstractMatrix)
    T = promote_type(eltype(spots), eltype(vols), typeof(r0), typeof(sigmaR), eltype(corr))
    size(corr) == (length(spots) + 1, length(spots) + 1) || throw(ArgumentError("corr must be (n+1)x(n+1)"))
    return Model{T}(T.(spots), T.(vols), T(r0), T(sigmaR), cholesky_lower(T.(corr)))
end

HoLee(spot, sigmaS, rho, r0, sigmaR) = assetModel([spot], [sigmaS], r0, sigmaR, [1.0 rho; rho 1.0])

# Conditional discount factor P(t,T)/B(t) given the rate state (W, ∫W) at t.
# W and IW may be numbers (one path) or vectors (a block of paths).
function dfTo(m::Model, t::Real, W, IW, T::Real)
    s = m.sigmaR
    tau = T - t
    exp.(-tau .* (m.r0 .+ s^2 * t^2 / 2 .+ s .* W) .- s^2 * t * tau^2 / 2 .- (m.r0 * t + s^2 * t^3 / 6 .+ s .* IW))
end

# One path, scalar code. Reference for the block engine.
function scenario(m::Model{T}, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int) where {T}
    n = length(m.spots)
    ng = length(ds)
    logS = Vector{Vector{T}}(undef, ng)
    W = Vector{T}(undef, ng)
    IW = Vector{T}(undef, ng)
    s = m.sigmaR
    Wc = zero(T)
    IWc = zero(T)
    Sc = [log(x) for x in m.spots]
    e = zeros(T, n + 1)
    tp = 0.0
    for g in 1:ng
        t1 = ds[g]
        if t1 > tp
            dt = t1 - tp
            sdt = sqrt(dt)
            e[1] = Z[p, g, 1]
            for i in 1:n
                e[i+1] = Z[p, g, i+2]
            end
            gv = m.L * e
            dW = sdt * gv[1]
            dIW = Wc * dt + dt * sdt * (Z[p, g, 1] / 2 + Z[p, g, 2] / sqrt(12))
            for i in 1:n
                dWs = sdt * gv[i+1]
                Sc[i] = Sc[i] + m.r0 * dt + s^2 * (t1^3 - tp^3) / 6 + s * dIW - m.vols[i]^2 * dt / 2 + m.vols[i] * dWs
            end
            Wc = Wc + dW
            IWc = IWc + dIW
            tp = t1
        end
        logS[g] = copy(Sc)
        W[g] = Wc
        IW[g] = IWc
    end
    return logS, W, IW
end

# ---- market seen by a rule ----
# Ss is a vector over assets. Each entry is a number (one path) or a vector over the block of paths.

struct Market{C,T}
    cfg::C
    Ss::Vector{T}
    S::T
    t::Float64
    payDate::Float64
end

_above(c, a, b) = indicator(c, a - b)                    # elementwise: one number in, one number out
above(m::Market, a, b) = _above.(Ref(m.cfg), a, b)

# Effects of a rule. A rule ends with set(...) and pay(...), alone or in a tuple.
struct SetEffect{V}
    vals::V
end
set(; kw...) = SetEffect((; kw...))

struct PayEffect{A}
    date::Float64
    amount::A
end
pay(date::Real, amount) = PayEffect(Float64(date), amount)

# Split the effects of a rule into the state values it sets and the payments it makes.
# Typed: payments are a tuple, not an Any[] vector, so the payment loop of the engines has concrete types. An untyped
# vector made the reverse-mode AD of a rule that sets and pays fail to compile.
function decode(out)
    items = out isa Tuple ? out : (out,)
    return _sets((;), items), _pays(items)
end
_sets(acc, ::Tuple{}) = acc
_sets(acc, t::Tuple) = _sets(first(t) isa SetEffect ? merge(acc, first(t).vals) : acc, Base.tail(t))
_pays(::Tuple{}) = ()
_pays(t::Tuple) = first(t) isa SetEffect ? _pays(Base.tail(t)) : (first(t), _pays(Base.tail(t))...)

# ---- rules and products ----

struct Rule
    dates::Vector{Float64}
    lag::Float64
    f::Any
end
on(f, dates::Real; lag=0.0) = Rule([Float64(dates)], Float64(lag), f)
on(f, dates::AbstractVector{<:Real}; lag=0.0) = Rule(Float64.(collect(dates)), Float64(lag), f)

struct Product
    state::NamedTuple
    rules::Vector{Rule}
end
Product(; state, rules) = Product(state, rules)

# a state value is a number or a vector of numbers; both become the number type of the model
initValue(v::AbstractVector, z) = v .+ z
initValue(v, z) = v + z

# Entries in the order they run: by date, then by declaration order of the rule.
# Entries hold the rule index k, not the rule itself: closures inside tuples are hard for AD to type.
function compileProduct(prod::Product)
    raw = NamedTuple[]
    for (k, r) in enumerate(prod.rules), t in r.dates
        push!(raw, (t=t, k=k, tp=t + r.lag))
    end
    sort!(raw; by=e -> (e.t, e.k))
    ds = sort(unique([e.t for e in raw]))
    entries = [(g=findfirst(==(e.t), ds), t=e.t, tp=e.tp, k=e.k) for e in raw]
    return ds, entries
end

# ---- scalar reference engine: one path at a time ----

function pathPayoff(cfg, prod::Product, entries, model::MCModel, ds, Z, p::Int)
    logS, W, IW = scenario(model, ds, Z, p)
    z = zero(model.spots[1])
    st = NamedTuple{keys(prod.state)}(Tuple(initValue(v, z) for v in values(prod.state)))
    pv = z
    for e in entries
        Ss = exp.(logS[e.g])
        m = Market(cfg, Ss, Ss[1], e.t, e.tp)
        sets, pays = decode(prod.rules[e.k].f(st, m))
        for pay in pays
            pv += pay.amount * dfTo(model, e.t, W[e.g], IW[e.g], pay.date)
        end
        st = merge(st, sets)
    end
    return pv
end

# ---- block engine: a block of paths through the dates together ----

# Normals with layout (nPaths, ng, n+2), drawn in chunks of CHUNK paths so the paths do not depend on nPaths.
const CHUNK = 1024

function normals(ng::Int, nk::Int, nPaths::Int, seed::Integer)
    Z = Array{Float64,3}(undef, nPaths, ng, nk)
    for c in 1:cld(nPaths, CHUNK)
        rng = Xoshiro(seed + 1_000_003 * c)
        Zc = randn(rng, CHUNK, ng, nk)
        first = (c - 1) * CHUNK + 1
        last = min(c * CHUNK, nPaths)
        Z[first:last, :, :] = Zc[1:last-first+1, :, :]
    end
    return Z
end

# Discount factor P(t,T)/B(t) = exp(c0 + c1 W + c2 IW), with the coefficients computed once per payment.
function dfCoef(m::Model, t::Real, T::Real)
    s = m.sigmaR
    tau = T - t
    c0 = -tau * (m.r0 + s^2 * t^2 / 2) - s^2 * t * tau^2 / 2 - (m.r0 * t + s^2 * t^3 / 6)
    (c0, -tau * s, -s)
end

# Runs the rows of one chunk (Zc) that are in `rows`, all together. Returns the payoff of each path.
# Each date is one fused in-place update of the buffers, so the only allocations are the rule outputs.
function runBlock(cfg, prod::Product, entries, ds, model::Model{T}, Zc, rows::UnitRange) where {T}
    n = length(model.spots)
    B = length(rows)
    s = model.sigmaR
    L = model.L
    Sc = [fill(log(x), B) for x in model.spots]          # log spots, updated in place
    Sd = [[Vector{T}(undef, B) for _ in 1:n] for _ in eachindex(ds)]   # spots per date, one array each (kept by rules)
    Wc = zeros(T, B)
    IWc = zeros(T, B)
    dIW = Vector{T}(undef, B)
    G = Matrix{T}(undef, n + 1, B)                       # correlated normals: rate, then assets
    tp = 0.0
    pv = zeros(T, B)
    z0 = zero(T)
    st = NamedTuple{keys(prod.state)}(Tuple(initValue(v, z0) for v in values(prod.state)))
    ei = 1
    @views for g in eachindex(ds)
        t1 = ds[g]
        if t1 > tp
            dt = t1 - tp
            sdt = sqrt(dt)
            z1 = Zc[rows, g, 1]
            z2 = Zc[rows, g, 2]
            for i in 1:n+1
                Gi = G[i, :]
                Gi .= L[i, 1] .* z1
                for k in 2:i
                    Gi .+= L[i, k] .* Zc[rows, g, k+1]
                end
            end
            @. dIW = Wc * dt + (dt * sdt) * (z1 / 2 + z2 / sqrt(12))
            @. Wc += sdt * G[1, :]
            @. IWc += dIW
            for i in 1:n
                drift = model.r0 * dt + s^2 * (t1^3 - tp^3) / 6 - model.vols[i]^2 * dt / 2
                @. Sc[i] += drift + s * dIW + (model.vols[i] * sdt) * G[i+1, :]
            end
            tp = t1
        end
        while ei <= length(entries) && entries[ei].g == g
            en = entries[ei]
            Ss = Sd[g]                                    # per date arrays, not reused by later dates
            for i in 1:n
                Ss[i] .= exp.(Sc[i])
            end
            m = Market(cfg, Ss, Ss[1], en.t, en.tp)
            sets, pays = decode(prod.rules[en.k].f(st, m))
            for pay in pays
                c0, c1, c2 = dfCoef(model, en.t, pay.date)
                pv .+= pay.amount .* exp.(c0 .+ c1 .* Wc .+ c2 .* IWc)
            end
            st = map(materialize, merge(st, sets))                    # keep lazy rule expressions from chaining across dates
            ei += 1
        end
    end
    return pv
end

# Lazy values (from above, choose and dotted rule arithmetic) are evaluated when stored in the state.
materialize(v) = v isa Broadcast.Broadcasted ? Broadcast.materialize(v) : v

# Buffered forward engine. Each state field has two preallocated buffers: the current value and the next one.
# A rule's new value is written into the spare buffer, then the two are swapped. Rule arithmetic is lazy
# (broadcasts are not materialized until the write), so each update is one fused pass with no temporaries.
# Field kinds come from the initial value: a number is a per-path field, a vector is a vector of per-path fields.
mutable struct Slot{A}
    a::A
    b::A
end

newSlot(v::Number, B, T) = Slot(Vector{T}(undef, B), Vector{T}(undef, B))
newSlot(v::AbstractVector, B, T) = Slot([Vector{T}(undef, B) for _ in eachindex(v)],
    [Vector{T}(undef, B) for _ in eachindex(v)])

function initSlot!(s::Slot{<:Vector{<:Number}}, v::Number)
    fill!(s.a, v)
end
function initSlot!(s::Slot{<:Vector{<:AbstractVector}}, v::AbstractVector)
    for i in eachindex(v)
        fill!(s.a[i], v[i])
    end
end

function writeSlot!(s::Slot{<:Vector{<:Number}}, v)
    s.b .= v
    s.a, s.b = s.b, s.a
    nothing
end
function writeSlot!(s::Slot{<:Vector{<:AbstractVector}}, v)
    for i in eachindex(v)
        s.b[i] .= v[i]
    end
    s.a, s.b = s.b, s.a
    nothing
end

function runFast(cfg, prod::Product, entries, ds, model::Model{T}, Zc, rows::UnitRange) where {T}
    n = length(model.spots)
    B = length(rows)
    s = model.sigmaR
    L = model.L
    names = keys(prod.state)
    slots = map(v -> newSlot(v, B, T), values(prod.state))
    foreach(initSlot!, slots, values(prod.state))
    sb = [Vector{T}(undef, B) for _ in 1:n]              # spots for the rules, refreshed on each rule date
    Sc = [fill(log(x), B) for x in model.spots]          # log spots, updated in place
    Wc = zeros(T, B)
    IWc = zeros(T, B)
    dIW = Vector{T}(undef, B)
    G = Matrix{T}(undef, n + 1, B)
    tp = 0.0
    pv = zeros(T, B)
    ei = 1
    @views for g in eachindex(ds)
        t1 = ds[g]
        if t1 > tp
            dt = t1 - tp
            sdt = sqrt(dt)
            z1 = Zc[rows, g, 1]
            z2 = Zc[rows, g, 2]
            for i in 1:n+1
                Gi = G[i, :]
                Gi .= L[i, 1] .* z1
                for k in 2:i
                    Gi .+= L[i, k] .* Zc[rows, g, k+1]
                end
            end
            @. dIW = Wc * dt + (dt * sdt) * (z1 / 2 + z2 / sqrt(12))
            @. Wc += sdt * G[1, :]
            @. IWc += dIW
            for i in 1:n
                drift = model.r0 * dt + s^2 * (t1^3 - tp^3) / 6 - model.vols[i]^2 * dt / 2
                @. Sc[i] += drift + s * dIW + (model.vols[i] * sdt) * G[i+1, :]
            end
            tp = t1
        end
        while ei <= length(entries) && entries[ei].g == g
            en = entries[ei]
            for i in 1:n
                @. sb[i] = exp(Sc[i])
            end
            m = Market(cfg, sb, sb[1], en.t, en.tp)
            st = NamedTuple{names}(map(x -> x.a, slots))
            sets, pays = decode(prod.rules[en.k].f(st, m))
            for pay in pays                              # payments read the current state, so go first
                c0, c1, c2 = dfCoef(model, en.t, pay.date)
                pv .+= pay.amount .* exp.(c0 .+ c1 .* Wc .+ c2 .* IWc)
            end
            for name in keys(sets)
                writeSlot!(slots[findfirst(==(name), names)], getfield(sets, name))
            end
            ei += 1
        end
    end
    return pv
end

# Same pricer for both engines; `runner` is runBlock (functional reference) or runFast (buffered).
function priceWith(runner, cfg, prod::Product, model::Model{T}, nPaths::Integer, seed, block, threaded;
    qmc::Bool=false, bridge::Bool=true) where {T}
    ds, entries = compileProduct(prod)
    nk = length(model.spots) + 2
    ng = length(ds)
    pvs = Vector{T}(undef, nPaths)
    # Sobol needs the whole sequence, so the normals are drawn once; pseudo-random ones are drawn per chunk
    Zall = qmc ? normalsSobol(ds, nk, nPaths, seed; bridge=bridge) : nothing
    body = c -> begin
        first = (c - 1) * CHUNK + 1
        m = min(c * CHUNK, nPaths) - first + 1
        Zc = Zall === nothing ? randn(Xoshiro(seed + 1_000_003 * c), CHUNK, ng, nk) : Zall[first:first+m-1, :, :]
        for a in 1:block:m
            b = min(a + block - 1, m)
            pvs[first+a-1:first+b-1] .= runner(cfg, prod, entries, ds, model, Zc, a:b)
        end
    end
    nChunks = cld(nPaths, CHUNK)
    if threaded && Threads.nthreads() > 1
        Threads.@threads for c in 1:nChunks
            body(c)
        end
    else
        for c in 1:nChunks
            body(c)
        end
    end
    return mean(pvs), std(pvs) / sqrt(nPaths), pvs
end

# Functional engine: rules return new values, which are allocated. Reference for AD.
function price(cfg, prod::Product, model::Model{T}, nPaths::Integer; seed::Integer=1234,
    block::Integer=CHUNK, threaded::Bool=true, qmc::Bool=false, bridge::Bool=true) where {T}
    priceWith(runBlock, cfg, prod, model, nPaths, seed, block, threaded; qmc=qmc, bridge=bridge)
end

# Buffered engine: same rules, state in preallocated buffers. Forward pricing only.
function priceFast(cfg, prod::Product, model::Model{T}, nPaths::Integer; seed::Integer=1234,
    block::Integer=CHUNK, threaded::Bool=true, qmc::Bool=false, bridge::Bool=true) where {T}
    priceWith(runFast, cfg, prod, model, nPaths, seed, block, threaded; qmc=qmc, bridge=bridge)
end

# Select between two values: a where c is 1, b where c is 0. Elementwise, so it fuses in a rule.
choose(c, a, b) = c * a + (1 - c) * b

# Scalar reference: one path at a time, same normals as the block engine.
function priceScalar(cfg, prod::Product, model::MCModel, nPaths::Integer; seed::Integer=1234,
    qmc::Bool=false, bridge::Bool=true)
    ds, entries = compileProduct(prod)
    Z = pathNormals(ds, length(model.spots) + 2, nPaths, seed; qmc=qmc, bridge=bridge)
    pvs = [pathPayoff(cfg, prod, entries, model, ds, Z, p) for p in 1:nPaths]
    return mean(pvs), std(pvs) / sqrt(nPaths), pvs
end

# ---- @rule: scalar-looking rule bodies, fused when elementwise ----
# A statement x = expr is fused into one broadcast when expr uses only arithmetic, min, max, clamp,
# exp, log, sqrt, abs, above and choose, and field access. Other statements are left as written, so
# a statement that calls reduce or indexes a list needs explicit dots in its own text.
# The last expression of a rule is its effects. In set(name = value) and pay(date, value), value is fused
# under the same rule.

const _PL = @__MODULE__
const _ELEMENTWISE = (:+, :-, :*, :/, :^, :min, :max, :clamp, :exp, :log, :sqrt, :abs, :above, :choose)

function _elementwise(e)
    if e isa Symbol || e isa Number
        return true
    elseif e isa Expr && e.head == :.
        return true                                   # field access such as st.ko or m.S
    elseif e isa Expr && e.head == :call && e.args[1] in _ELEMENTWISE
        return all(_elementwise, e.args[2:end])
    else
        return false
    end
end

# above(m, a, b) becomes _above(cfgRef, a, b), with the run option in a Ref so it is a scalar in the broadcast
function _replace(e)
    if e isa Expr && e.head == :call
        if e.args[1] == :above
            return Expr(:call, Expr(:., _PL, QuoteNode(:_above)), :cfgRef__, map(_replace, e.args[3:end])...)
        end
        return Expr(:call, e.args[1], map(_replace, e.args[2:end])...)
    end
    return e
end

# every call becomes a broadcast call, so nested calls fuse into one kernel
function _dotify(e)
    if e isa Expr && e.head == :call
        return Expr(:., e.args[1], Expr(:tuple, map(_dotify, e.args[2:end])...))
    end
    return e
end

_value(v) = _elementwise(v) ? _dotify(_replace(v)) : v

function _statement(s)
    if s isa Expr && s.head == :(=)
        return Expr(:(=), s.args[1], _value(s.args[2]))
    end
    return s
end

function _effect(e)
    if e isa Expr && e.head == :call && e.args[1] == :set
        kws = map(e.args[2:end]) do kw
            kw isa Expr && kw.head == :kw ? Expr(:kw, kw.args[1], _value(kw.args[2])) : kw
        end
        return Expr(:call, Expr(:., _PL, QuoteNode(:set)), kws...)
    elseif e isa Expr && e.head == :call && e.args[1] == :pay
        return Expr(:call, Expr(:., _PL, QuoteNode(:pay)), e.args[2], _value(e.args[3]))
    end
    return e
end

function _finish(e)
    if e isa Expr && e.head == :tuple
        return Expr(:tuple, map(_effect, e.args)...)
    end
    return _effect(e)
end

macro rule(ex)
    ex isa Expr && ex.head == :do || error("@rule expects: (@rule on(dates) do st, m ... end)")
    sched, f = ex.args
    (sched isa Expr && sched.head == :call && sched.args[1] == :on) ||
        error("@rule expects: (@rule on(dates) do st, m ... end)")
    args = f.args[1]
    body = f.args[2]
    mName = args.args[2]
    items = filter(x -> !(x isa LineNumberNode), body.args)
    stmts = Any[:(cfgRef__ = Base.Ref($mName.cfg))]
    for (k, s) in enumerate(items)
        push!(stmts, k == length(items) ? _finish(s) : _statement(s))
    end
    return esc(Expr(:call, :on, Expr(:->, args, Expr(:block, stmts...)), sched.args[2]))
end

# ---- products ----

# Payoff max(sum_i w_i S_i(T) - K, 0) at T. One asset with weight 1 is the vanilla call.
function basketCall(; T, weights, strike)
    Product(state=(;), rules=[
        (@rule on(T) do st, m
            basket = reduce(.+, (weights[i] .* m.Ss[i] for i in eachindex(weights)))
            pay(m.payDate, max(basket - strike, 0.0))
        end),
    ])
end

# Forward contract on asset i paid at T.
function forward(; T, asset=1)
    Product(state=(;), rules=[
        (@rule on(T) do st, m
            pay(m.payDate, m.Ss[asset])
        end),
    ])
end

# Best (or worst) of the assets at T: max(best - K, 0) or max(worst - K, 0).
# Rainbow option on performance: best (or worst) of the n assets' returns S_i(T)/S_i(0), paid max(x - strike, 0).
# The start spots are fixed at time 0. The strike is in performance units (1 is at the money).
function rainbow(; T, strike, kind=:best, n=2)
    kind in (:best, :worst) || error("kind must be :best or :worst")
    Product(state=(S0=zeros(n),), rules=[
        (@rule on(0.0) do st, m
            set(S0 = m.Ss)
        end),
        (@rule on(T) do st, m
            perf = [m.Ss[i] ./ st.S0[i] for i in 1:n]
            x = kind == :best ? reduce((a, b) -> max.(a, b), perf) : reduce((a, b) -> min.(a, b), perf)
            pay(m.payDate, max.(x .- strike, 0.0))
        end),
    ])
end

# Autocall: -100% at time 0, coupon at each observation until called, notional at maturity if not called.
function autocall(; obs, coupon, barrier)
    T = obs[end]
    Product(
        state=(S0=0.0, ko=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.S), pay(m.payDate, -1.0)
            end),
            (@rule on(obs[1:end-1]) do st, m
                live = 1 - st.ko
                called = live * above(m, m.S, barrier * st.S0)
                set(ko = st.ko + called), pay(m.payDate, coupon * called)
            end),
            (@rule on(T) do st, m
                pay(m.payDate, 1 - st.ko)
            end),
        ])
end

# Accumulator, Version A: shares accrue while not knocked out (1200 above strike, else 600).
# A knock-out settles the accumulated shares after `lag`. Settlement on the `periodic` dates while not knocked out.
function accumulator(; times, periodic, strike, barrier, lag)
    Product(
        state=(Q=0.0, ko=0.0),
        rules=[
            (@rule on(times) do st, m
                live = 1 - st.ko
                Q = st.Q + live * (600 + 600 * above(m, m.S, strike))
                called = live * above(m, m.S, barrier)
                set(Q = Q, ko = st.ko + called), pay(m.t + lag, called * Q * (m.S - strike))
            end),
            (@rule on(periodic) do st, m
                live = 1 - st.ko
                set(Q = (1 - live) * st.Q), pay(m.payDate, live * st.Q * (m.S - strike))
            end),
        ])
end

# Arithmetic cliquet: capped and floored period returns, summed, then capped and floored at maturity.
function cliquet(; obs, localCap, localFloor, cap, floor, strike, notional=1.0)
    T = obs[end]
    Product(
        state=(Sprev=0.0, total=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(Sprev = m.S)
            end),
            (@rule on(obs) do st, m
                r = m.S / st.Sprev - 1
                set(Sprev = m.S, total = st.total + clamp(r, localFloor, localCap))
            end),
            (@rule on(T) do st, m
                pay(m.payDate, notional * max(min(st.total, cap) - strike, floor))
            end),
        ])
end

# Corridor variance swap: squared log returns of the periods whose starting spot is in [L, U], paid at maturity.
function corridorVarSwap(; obs, L, U, K, notional=1.0)
    T = obs[end]
    Product(
        state=(prev=0.0, var=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(prev = m.S)
            end),
            (@rule on(obs) do st, m
                inside = above(m, st.prev, L) * above(m, U, st.prev)
                set(var = st.var + inside * log(m.S / st.prev)^2, prev = m.S)
            end),
            (@rule on(T) do st, m
                pay(m.payDate, notional * (st.var - K))
            end),
        ])
end

# Discretely sampled arithmetic Asian call on the average of the observations.
# Discrete Asian option, averaging over obs (the last one is the payment date T). Types, following the book:
#   :strike       fixed strike, payoff max(sign (A - strike), 0) with A the average of the spot
#   :performance  fixed strike on the performance average A = mean(S_t / S_0), strike in performance units
#   :spot         floating strike (Asian-in), payoff max(sign (S_T - ratio A), 0) with ratio the strike ratio
# isCall = false gives the put of each type. The start spot is set at time 0 for the performance type.
function asian(; obs, strike, kind=:strike, ratio=1.0, isCall=true)
    kind in (:strike, :performance, :spot) || error("kind must be :strike, :performance or :spot")
    T = obs[end]
    n = length(obs)
    sgn = isCall ? 1.0 : -1.0
    Product(
        state=(sum=0.0, S0=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.S)
            end),
            (@rule on(obs) do st, m
                set(sum = st.sum .+ (kind == :performance ? m.S ./ st.S0 : m.S))
            end),
            (@rule on(T) do st, m
                avg = st.sum / n
                pay(m.payDate, kind == :spot ? max.(sgn .* (m.S .- ratio .* avg), 0.0) : max.(sgn .* (avg .- strike), 0.0))
            end),
        ])
end

# Target redemption forward on asset 1. Each fixing pays notional * (S - strike); losses are paid in full.
# The knock-out test is on cumulative positive gains G: when G reaches the target the contract ends,
# and the fixing that reaches it pays only the remainder of the target.
function tarf(; obs, strike, target, notional=1.0)
    Product(
        state=(G=0.0, ko=0.0),
        rules=[
            (@rule on(obs) do st, m
                live = 1 - st.ko
                gross = notional * (m.S - strike)
                left = target - st.G
                reach = above(m, max(gross, 0.0), left)
                paid = live * min(gross, left)
                gain = live * min(max(gross, 0.0), left)
                set(G = st.G + gain, ko = st.ko + live * reach), pay(m.payDate, paid)
            end),
        ])
end

# Altiplano on n assets: at each observation, if any asset is at or below L times its initial level, the coupon
# of the current period is lost. At each payment date the coupon Y is paid if the period is not knocked out,
# then the flag is reset. Optional notional at maturity; the book's termsheet has none.
# The breach statement calls reduce on a list, so it is left as written and uses explicit dots.
function altiplano(; obs, payDates, n, L, Y, T, notional=0.0)
    Product(
        state=(S0=zeros(n), ko=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.Ss)
            end),
            (@rule on(obs) do st, m
                hits = [above(m, L .* st.S0[i], m.Ss[i]) for i in 1:n]
                breach = 1 .- reduce((a, b) -> a .* b, [1 .- h for h in hits])   # 1 if any asset breached
                set(ko = st.ko + (1 - st.ko) * breach)
            end),
            (@rule on(payDates) do st, m
                set(ko = 0.0), pay(m.payDate, Y * (1 - st.ko))
            end),
            (@rule on(T) do st, m
                pay(m.payDate, notional)
            end),
        ])
end

# ---- payoffs from the book (chapters 12, 14, 17) and termsheets ----

# Variance swap: notional * (annual * sum of squared log returns - K), paid at the last date.
# obs[1] is the start, the others are fixings. For daily data over one year use annual = 252.
function varSwap(; obs, K, notional=1.0, annual=252.0)
    T = obs[end]
    Product(
        state=(prev=0.0, S2=0.0),
        rules=[
            (@rule on(obs[1]) do st, m
                set(prev = m.S)
            end),
            (@rule on(obs[2:end]) do st, m
                set(S2 = st.S2 + log(m.S / st.prev)^2, prev = m.S)
            end),
            (@rule on(T) do st, m
                pay(m.payDate, notional * (annual * st.S2 - K))
            end),
        ])
end

# Volatility swap (book section 14, volatility swap): u * sqrt(sum of squared log returns) - K.
# u is the annualisation factor, sqrt(252 / N) for N daily returns over one year.
function volSwap(; obs, K, u=1.0)
    T = obs[end]
    Product(
        state=(prev=0.0, S2=0.0),
        rules=[
            (@rule on(obs[1]) do st, m
                set(prev = m.S)
            end),
            (@rule on(obs[2:end]) do st, m
                set(S2 = st.S2 + log(m.S / st.prev)^2, prev = m.S)
            end),
            (@rule on(T) do st, m
                pay(m.payDate, u * sqrt(st.S2) - K)
            end),
        ])
end

# Discretely monitored geometric Asian call or put on the average of log spot over obs (book chapter 12).
function geometricAsian(; obs, strike, kind=:call)
    T = obs[end]
    n = length(obs)
    Product(
        state=(sumlog=0.0,),
        rules=[
            (@rule on(obs) do st, m
                set(sumlog = st.sumlog + log(m.S))
            end),
            (@rule on(T) do st, m
                avg = exp(st.sumlog / n)
                intrinsic = kind == :call ? max.(avg .- strike, 0.0) : max.(strike .- avg, 0.0)
                pay(m.payDate, intrinsic)
            end),
        ])
end

# KIKO option (book chapter 12), discretely monitored on obs. Knock-in when the spot is at or beyond kiLevel
# (kiDir = :down means at or below, :up means at or above). Knock-out the same way with koLevel and koDir.
# Type 1: knock-out active at all times. Type 2: knock-out active only after knock-in.
# Type 3: knock-out active only before knock-in. Pays max(S_T - K, 0) (call) or max(K - S_T, 0) (put)
# at T if knocked in and not knocked out.
function kiko(; obs, K, kiLevel, kiDir=:down, koLevel, koDir=:up, type=1, kind=:call)
    T = obs[end]
    Product(
        state=(ki=0.0, ko=0.0),
        rules=[
            (@rule on(obs) do st, m
                kiHit = kiDir == :down ? above(m, kiLevel, m.S) : above(m, m.S, kiLevel)
                koHit = koDir == :down ? above(m, koLevel, m.S) : above(m, m.S, koLevel)
                active = type == 1 ? 1.0 : (type == 2 ? st.ki : 1 - st.ki)
                set(ki = st.ki + (1 - st.ki) * kiHit, ko = st.ko + (1 - st.ko) * koHit * active)
            end),
            (@rule on(T) do st, m
                intrinsic = kind == :call ? max.(m.S .- K, 0.0) : max.(K .- m.S, 0.0)
                pay(m.payDate, st.ki * (1 - st.ko) * intrinsic)
            end),
        ])
end

# Equity amount of the conditional variance swap spread (termsheet CFRV formula).
# CFRV = 100 * sqrt(252 * S2 / DaysInRange), S2 = sum of C(t) ln^2 over the observation days.
# Conditional variance i = Vega_i / (2 K_i) * (CFRV^2 - K_i^2) * DaysInRange / N, with K_i in percent.
# The DaysInRange in CFRV^2 cancels with the adjustment, so the arguments may be arrays over paths.
function _condEquity(S2, days, N, vega1, K1, vega2, K2)
    v1 = vega1 / (2 * K1) .* (1.0e4 * 252 .* S2 ./ N .- K1^2 .* days ./ N)
    v2 = vega2 / (2 * K2) .* (1.0e4 * 252 .* S2 ./ N .- K2^2 .* days ./ N)
    return v1 .- v2
end

# Conditional variance swap spread with knock-out (termsheet, index basket with one index).
# obs[1] is the observation start, the level at the start is the barrier reference. A day counts when the
# spot stays between lowerPct and upperPct of the reference on that day and on the day before.
# Knock-out when the spot is at or above koPct of the reference: payment on the knock-out date plus koLag.
# Vega and volatility strike are in vol points (K1 = 20 for 20%). Payment at the last date if not knocked out.
function corridorVarKO(; obs, vega1, K1, vega2, K2, lowerPct=0.7, upperPct=1.05, koPct=1.10, koLag=0.0)
    T = obs[end]
    N = length(obs) - 1
    Product(
        state=(S0=0.0, prev=0.0, S2=0.0, days=0.0, ko=0.0),
        rules=[
            (@rule on(obs[1]) do st, m
                set(S0 = m.S, prev = m.S)
            end),
            (@rule on(obs[2:end]) do st, m
                live = 1 - st.ko
                inRange = above(m, st.prev, lowerPct * st.S0) * above(m, upperPct * st.S0, st.prev) *
                          above(m, m.S, lowerPct * st.S0) * above(m, upperPct * st.S0, m.S)
                koHit = above(m, m.S, koPct * st.S0) * live
                S2 = st.S2 + live * inRange * log(m.S / st.prev)^2
                days = st.days + live * inRange
                eq = _condEquity(S2, days, N, vega1, K1, vega2, K2)
                set(S2 = S2, days = days, prev = m.S, ko = st.ko + koHit), pay(m.t + koLag, koHit * eq)
            end),
            (@rule on(T) do st, m
                eqT = _condEquity(st.S2, st.days, N, vega1, K1, vega2, K2)
                pay(m.payDate, (1 - st.ko) * eqT)
            end),
        ])
end

# ---- exotic swaps (CPPIB termsheets: total return, price return, index total return, spread, dividend swaps) ----
# Floating legs use the par identity: a floating coupon on notional N over (t_{i-1}, t_i] is worth
# N (P(0,t_{i-1}) - P(0,t_i)), so it is paid as +N at the start and -N at the end, plus the spread.
# This is exact in expectation under the model with the initial curve. The party written as "receiver
# of the equity leg" pays the floating leg.

# Single-period total return swap on one share, receiver of the equity return, paying EURIBOR plus spread.
# Equity leg at T: N (S_T / S_start - 1). Dividends: N q S_d / S_start at the dividend dates.
function totalReturnSwap(; start=0.0, T, notional=1.0, spread=0.0, dividends=())
    rules = Rule[]
    push!(rules, (@rule on(start) do st, m
        set(S0 = m.S), pay(m.payDate, -notional)
    end))
    for (d, q) in dividends
        push!(rules, (@rule on(d) do st, m
            pay(m.payDate, notional * q * m.S / st.S0)
        end))
    end
    push!(rules, (@rule on(T) do st, m
        pay(m.payDate, notional * (m.S / st.S0 - 1) + notional * (1 - spread * (T - start)))
    end))
    Product(state=(S0=0.0,), rules=rules)
end

# Price return swap: the total return swap without dividends.
priceReturnSwap(; start=0.0, T, notional=1.0, spread=0.0) =
    totalReturnSwap(start=start, T=T, notional=notional, spread=spread, dividends=())

# Index total return swap with periodic resets (termsheet TRADE 1). Dates are reset dates, dates[1] is the start.
# Notional of each period is N times the index at the previous reset. Each reset pays the index return
# N (I_k - I_{k-1}) and the floating leg on the previous notional N I_{k-1} (par identity, spread on accrual).
function indexReturnSwap(; dates, notional=1.0, spread=0.0)
    n = length(dates)
    rules = Rule[]
    push!(rules, (@rule on(dates[1]) do st, m
        set(I = m.S, tp = m.t), pay(m.payDate, -notional * m.S)
    end))
    for k in 2:n-1
        push!(rules, (@rule on(dates[k]) do st, m
            tau = m.t - st.tp
            set(I = m.S, tp = m.t), pay(m.payDate, notional * (m.S - st.I) + notional * st.I * (1 - spread * tau) - notional * m.S)
        end))
    end
    push!(rules, (@rule on(dates[n]) do st, m
        tau = m.t - st.tp
        pay(m.payDate, notional * (m.S - st.I) + notional * st.I * (1 - spread * tau))
    end))
    Product(state=(I=0.0, tp=0.0), rules=rules)
end

# Linear spread of several shares at T: sum_i w_i S_i(T) - constant (termsheet TRADE 7, two shares with weights N_A, -N_B).
function spreadSwap(; T, weights, constant=0.0)
    Product(state=(;), rules=[
        (@rule on(T) do st, m
            basket = reduce(.+, (weights[i] .* m.Ss[i] for i in eachindex(weights)))
            pay(m.payDate, basket - constant)
        end),
    ])
end

# Dividend swap (book chapter 16): dividends paid over the period are yields[k] * S(obs[k]) per share,
# and the receiver of the dividends gets notional * (sum of dividends - strike) at T.
function dividendSwap(; obs, yields, strike, notional=1.0)
    T = obs[end]
    rules = Rule[]
    for (k, q) in zip(obs, yields)
        push!(rules, (@rule on(k) do st, m
            set(div = st.div + q * m.S)
        end))
    end
    push!(rules, (@rule on(T) do st, m
        pay(m.payDate, notional * (st.div - strike))
    end))
    Product(state=(div=0.0,), rules=rules)
end

# ---- structures from the Termsheets Examples folder ----

# Elevator note (Termsheet 5Y Elevator Call Note): at each early observation date and at maturity the note pays
# notional * max(0, P - 1 - N), where P = S_t / S_0 and N is the sum of the coupons already paid (in performance units).
# The last date of obs is the final redemption date; it pays the same formula instead of a coupon.
function elevatorNote(; obs, notional=1.0)
    T = obs[end]
    Product(
        state=(S0=0.0, N=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.S)
            end),
            (@rule on(obs[1:end-1]) do st, m
                c = max.(m.S ./ st.S0 .- 1 .- st.N, 0.0)
                set(N = st.N + c), pay(m.payDate, notional * c)
            end),
            (@rule on(T) do st, m
                c = max.(m.S ./ st.S0 .- 1 .- st.N, 0.0)
                pay(m.payDate, notional * c)
            end),
        ])
end

# Fixed-strike lookback call on the maximum of the observations: max(max_i S_i - strike, 0), paid at T.
# Termsheet Lookback SX5E uses the maximum of 60 monthly closes; its redemption formula is not in the extracted text.
function lookbackMaxCall(; obs, strike, notional=1.0)
    T = obs[end]
    Product(
        state=(M=0.0,),
        rules=[
            (@rule on(obs) do st, m
                set(M = max.(st.M, m.S))
            end),
            (@rule on(T) do st, m
                pay(m.payDate, notional * max.(st.M .- strike, 0.0))
            end),
        ])
end

# ---- dispersion call and worst-of autocall ----

# Call option on dispersion (termsheet Dispersion Call Option, Merrill Lynch 2007). With R_i = (S_i,T - S_i,0) / S_i,0
# and R-bar the mean of the R_i, DISP = (1/n) sum_i |R_i - R-bar|. Pays notional * max(DISP - K, 0) at T.
# The termsheet has K = 24% (100% of the reference dispersion level), so K = 0.24 is the default.
function dispersionCall(; obs, n, K=0.24, notional=1.0)
    T = obs[end]
    Product(
        state=(S0=zeros(n),),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.Ss)
            end),
            (@rule on(T) do st, m
                R = [(m.Ss[i] .- st.S0[i]) ./ st.S0[i] for i in 1:n]
                Rbar = reduce(.+, R) ./ n
                DISP = reduce(.+, [abs.(R[i] .- Rbar) for i in 1:n]) ./ n
                pay(m.payDate, notional .* max.(DISP .- K, 0.0))
            end),
        ])
end

# Worst-of autocall on n assets. The worst performer is min_i S_i / S_i,0 at each date.
# At each early observation: if the worst performer is at or above barrier, the note is called and returns
# notional. A coupon of coupon * notional is paid on each observation (until called) where the worst performer
# is at or above couponBarrier. At maturity, if not called, the note pays notional if the worst performer is at or
# above protection, and otherwise notional times the worst performer (capital protection is lost below protection).
function worstOfAutocall(; obs, n, barrier, couponBarrier, coupon, protection=0.0, notional=1.0)
    T = obs[end]
    Product(
        state=(S0=zeros(n), ko=0.0),
        rules=[
            (@rule on(0.0) do st, m
                set(S0 = m.Ss)
            end),
            (@rule on(obs[1:end-1]) do st, m
                perf = [m.Ss[i] ./ st.S0[i] for i in 1:n]
                worst = reduce((a, b) -> min.(a, b), perf)
                live = 1 .- st.ko
                called = live .* above(m, worst, barrier)
                couponPaid = live .* above(m, worst, couponBarrier)
                set(ko = st.ko .+ called), pay(m.payDate, notional .* (called .+ coupon .* couponPaid))
            end),
            (@rule on(T) do st, m
                perf = [m.Ss[i] ./ st.S0[i] for i in 1:n]
                worst = reduce((a, b) -> min.(a, b), perf)
                live = 1 .- st.ko
                final = above(m, worst, protection) .+ (1 .- above(m, worst, protection)) .* worst
                couponPaid = live .* above(m, worst, couponBarrier)
                pay(m.payDate, notional .* (live .* final .+ coupon .* couponPaid))
            end),
        ])
end


# ---- early exercise: Longstaff-Schwartz ----
#
# A Bermudan product is an exercise schedule with an intrinsic value and a regression basis, both functions of the
# spots S (a vector, one entry per asset) and the exercise time t. At each date the holder exercises when the
# intrinsic value is at least the regressed continuation value. The continuation value is regressed on the
# in-the-money paths of a training half, and the price is the mean over the other half, so the decision rule is
# out of sample. Between dates the value is discounted with the model's conditional discount factor
# dfTo(m,t,W,IW,T)/dfTo(m,t,W,IW,t), which is the same for the Ho-Lee, Heston and local volatility adapters.
# The state of a path is the spots only, so early exercise cannot be combined with path-dependent rules.

struct Bermudan
    exDates::Vector{Float64}
    intrinsic::Any    # (S, t) -> value paid at t if exercised
    basis::Any        # (S, t) -> regression variables
end

# basis(S, t) or basis(S, t, X): X is the model's auxiliary state at t (for Heston, the variance), empty if none.
function bermudan(; exDates, intrinsic, basis)
    b3 = hasmethod(basis, Tuple{Vector{Float64},Float64}) ? ((S, t, X) -> basis(S, t)) : basis
    return Bermudan(sort(Float64.(collect(exDates))), intrinsic, b3)
end

# Auxiliary model state at path p, date index g, that a Bermudan basis may use. None by default.
auxAt(::MCModel, p::Int, g::Int) = Float64[]

# Bermudan basket call or put on sum(weights .* S) with strike K. Regression on the basket over the strike, cubic.
function bermudanBasket(; exDates, weights, strike, isCall=true)
    w = Float64.(weights)
    basket(S) = sum(w .* S)
    intrinsic = (S, t) -> isCall ? max(basket(S) - strike, 0.0) : max(strike - basket(S), 0.0)
    basis = (S, t, X) -> (b = basket(S) / strike; [1.0, b, b^2, b^3])
    return bermudan(exDates=exDates, intrinsic=intrinsic, basis=basis)
end

import AQFED.Random: ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8, skipTo!, nextn!

# Brownian bridge on the dates ts (ts[g] is the date of the g-th normal). z[1] sets the terminal value and the
# next normals set the midpoints, so the first Sobol coordinates carry most of the variance. Returns the standard
# normal increments of the bridged path, which are i.i.d. N(0,1) by construction.
function bridgeNormals(z::AbstractVector{Float64}, ts::AbstractVector{Float64})
    n = length(ts)
    t = [0.0; ts]
    W = zeros(n + 1)
    W[n+1] = sqrt(t[n+1]) * z[1]
    nextz = 2
    queue = [(1, n + 1)]
    while !isempty(queue)
        l, r = popfirst!(queue)
        if r - l > 1
            m = (l + r) ÷ 2
            W[m] = W[l] + (W[r] - W[l]) * (t[m] - t[l]) / (t[r] - t[l]) +
                   sqrt((t[m] - t[l]) * (t[r] - t[m]) / (t[r] - t[l])) * z[nextz]
            nextz += 1
            push!(queue, (l, m))
            push!(queue, (m, r))
        end
    end
    return [(W[g+1] - W[g]) / sqrt(t[g+1] - t[g]) for g in 1:n]
end

# Normals for any pricer: pseudo-random (Xoshiro) or scrambled Sobol with an optional Brownian bridge.
# The exercise or payment dates ds fix the Brownian construction, so every pricer uses the same layout.
pathNormals(ds::AbstractVector{Float64}, nk::Int, nPaths::Int, seed::Integer; qmc::Bool=false, bridge::Bool=true) =
    qmc ? normalsSobol(ds, nk, nPaths, seed; bridge=bridge) : normals(length(ds), nk, nPaths, seed)

# Normals from owen-scrambled Sobol points (AQFED), one sequence dimension per date and per normal, scrambled by seed.
# With bridge=true each column of each path is bridged across the dates, so the leading Sobol coordinates set the
# large scale of the path. With one date the bridge is the identity.
function normalsSobol(ts::AbstractVector{Float64}, nk::Int, nPaths::Int, seed::Integer; bridge::Bool=true)
    ng = length(ts)
    key = [UInt64(seed), 0xdeadbeefcafebabe, 0xFEE1DEADFEE1DEAD, 0xdeadbeefcafebabe]
    seq = ScrambledSobolSeq(ng * nk, nPaths, Owen(30, ScramblingRngAdapter(Blabla8(key))))
    Z0 = Array{Float64,3}(undef, nPaths, ng, nk)
    tmp = Vector{Float64}(undef, nPaths)
    for k in 1:ng, a in 1:nk
        dim = (k - 1) * nk + a          # the k-th normal of column a, in bridge order
        skipTo!(seq, dim, 0, nPaths)
        nextn!(seq, dim, tmp)
        Z0[:, k, a] .= tmp
    end
    bridge || return Z0
    Z = Array{Float64,3}(undef, nPaths, ng, nk)
    for p in 1:nPaths, a in 1:nk
        Z[p, :, a] .= bridgeNormals(Z0[p, :, a], ts)
    end
    return Z
end

# Price of a Bermudan product under a DSL model. Half of the paths train the decision rule, the other half prices.
# qmc=true draws the normals from scrambled Sobol points instead of pseudo-random numbers. One thread: the same
# paths, regression and price as priceBermudanParallel.
priceBermudan(bd::Bermudan, model::MCModel, nPaths::Integer; kwargs...) = priceBermudanParallel(bd, model, nPaths; nT=1, kwargs...)

# ---- streaming engine: path generation and payoff evaluation as separate tasks ----
# A PathBlock holds the simulated market of up to B paths on the dates of a product:
#   S[row, g, a]     spot of asset a at date g, what the rules read (filled once, by the source);
#   logS[row, g, a]  log spot, used only by the Gaussian recursion; W, IW the rate state (zero when deterministic);
#   Z[row, g, k]     the normals of the Gaussian model (only used by the Gaussian source).
# Producers fill blocks with fillPaths!; consumers evaluate the rules on a filled block with evalBlock.
# Blocks are recycled through a bounded channel, so memory is bounded by the number of blocks in flight.
struct PathBlock
    S::Array{Float64,3}
    logS::Array{Float64,3}
    W::Matrix{Float64}
    IW::Matrix{Float64}
    Z::Array{Float64,3}
    V::Array{Float64,3}       # auxiliary state (Heston variance), rows, dates, auxWidth
    Zc::Array{Float64,3}      # scratch for one chunk of pseudo-random normals (CHUNK, dates, normals)
    Zs::Array{Float64,3}      # scratch for the Sobol normals before the bridge (rows, dates, normals)
    Wb::Matrix{Float64}       # scratch for the bridge (rows, dates + 1)
    zt::Vector{Float64}       # scratch for one Sobol coordinate (rows)
end
PathBlock(B::Int, ng::Int, na::Int, nk::Int; nv::Int=0) =
    PathBlock(zeros(B, ng, na), zeros(B, ng, na), zeros(B, ng), zeros(B, ng), zeros(B, ng, nk), zeros(B, ng, nv),
        zeros(nk > 0 ? CHUNK : 0, ng, nk), zeros(nk > 0 ? B : 0, ng, nk), zeros(nk > 0 ? B : 0, ng + 1), zeros(nk > 0 ? B : 0))

# Number of auxiliary state variables a source writes into a block (the variance for Heston, none otherwise).
auxWidth(::MCModel) = 0

# Fills rows 1:rows of buf with paths start+1 : start+rows of the source on the dates ds.
function fillPaths! end

# Pseudo-random normals of paths start+1 : start+rows, drawn in the same chunks as normals(), so a path has the
# same normals whatever the block size or the number of tasks.
function drawNormals!(Z::AbstractArray{Float64,3}, start::Int, rows::Int, seed::Integer, Zc::AbstractArray{Float64,3})
    ng, nk = size(Z, 2), size(Z, 3)
    for c in (start÷CHUNK)+1:((start+rows-1)÷CHUNK)+1
        randn!(Xoshiro(seed + 1_000_003 * c), Zc)
        lo = max(start + 1, (c - 1) * CHUNK + 1)
        hi = min(start + rows, c * CHUNK)
        for p in lo:hi
            Z[p-start, :, :] .= view(Zc, p - (c - 1) * CHUNK, :, :)
        end
    end
    return Z
end

# Scrambled Sobol normals of paths start+1 : start+rows, written into Z (rows, dates, normals). Each sequence
# dimension is skipped to the first point of the block, so no block needs the points of the other paths.
# With bridge=true each path is bridged across the dates, as in normalsSobol (which this matches).
# Scrambled Sobol sequence in nd dimensions, scrambled by seed. A sequence holds state, so each task makes its own.
# Every task with the same nd, nTotal and seed sees the same points: the points of a path do not depend on the block.
function newSobolSeq(nd::Int, nTotal::Int, seed::Integer)
    key = [UInt64(seed), 0xdeadbeefcafebabe, 0xFEE1DEADFEE1DEAD, 0xdeadbeefcafebabe]
    return ScrambledSobolSeq(nd, nTotal, Owen(30, ScramblingRngAdapter(Blabla8(key))))
end
# The scrambling is costly to set up (Owen trees for every dimension), so each task keeps its sequence: a block only
# skips to its first path. The cache is task-local, so no two tasks share the state of a sequence.
function sobolSeq(nd::Int, nTotal::Int, seed::Integer)
    cache = get!(() -> Dict{Tuple{Int,Int,Int},Any}(), task_local_storage(), :PayoffLibSobol)::Dict{Tuple{Int,Int,Int},Any}
    return get!(() -> newSobolSeq(nd, nTotal, seed), cache, (nd, nTotal, Int(seed)))
end

# Z0, tmp and W are optional scratch arrays (a PathBlock holds them), so a worker allocates them once.
function sobolBlock!(Z::AbstractArray{Float64,3}, ts::AbstractVector{Float64}, nTotal::Int, start::Int, rows::Int,
    seed::Integer; bridge::Bool=true, Z0=nothing, tmp=nothing, W=nothing)
    ng, nk = size(Z, 2), size(Z, 3)
    seq = sobolSeq(ng * nk, nTotal, seed)
    tmp = tmp === nothing ? Vector{Float64}(undef, rows) : view(tmp, 1:rows)
    Z0 = Z0 === nothing ? Array{Float64,3}(undef, rows, ng, nk) : view(Z0, 1:rows, :, :)
    for k in 1:ng, a in 1:nk
        dim = (k - 1) * nk + a
        skipTo!(seq, dim, start, rows)     # 0-based: the points start+1 .. start+rows
        nextn!(seq, dim, tmp)
        Z0[:, k, a] .= tmp
    end
    if !bridge
        Z .= Z0
        return Z
    end
    bridgeBlock!(Z, Z0, ts; W=W === nothing ? nothing : view(W, 1:rows, :))
    return Z
end

# The bisection order of bridgeNormals as a schedule (m, l, r): W[m] is drawn from W[l] and W[r], with the k-th entry
# using the normal of dimension k + 1. Computed once, then applied to every row at once.
function bridgeSchedule(n::Int)
    sched = Tuple{Int,Int,Int}[]
    queue = [(1, n + 1)]
    while !isempty(queue)
        l, r = popfirst!(queue)
        if r - l > 1
            m = (l + r) ÷ 2
            push!(sched, (m, l, r))
            push!(queue, (l, m))
            push!(queue, (m, r))
        end
    end
    return sched
end

# bridgeNormals for all the rows of a block, column by column: the same operations, so the same numbers, without
# allocating per path.
function bridgeBlock!(Z::AbstractArray{Float64,3}, Z0::AbstractArray{Float64,3}, ts::AbstractVector{Float64}; W=nothing)
    rows, n, nk = size(Z0)
    t = [0.0; ts]
    sched = bridgeSchedule(n)
    W = W === nothing ? zeros(rows, n + 1) : W
    for a in 1:nk
        W[:, 1] .= 0.0
        W[:, n+1] .= sqrt(t[n+1]) .* view(Z0, :, 1, a)
        for (k, (m, l, r)) in enumerate(sched)
            dm, dr, s = t[m] - t[l], t[r] - t[l], sqrt((t[m] - t[l]) * (t[r] - t[m]) / (t[r] - t[l]))
            Wl, Wr, z = view(W, :, l), view(W, :, r), view(Z0, :, k + 1, a)
            @. W[:, m] = Wl + (Wr - Wl) * dm / dr + s * z
        end
        for g in 1:n
            sq = sqrt(t[g+1] - t[g])
            W1, W0 = view(W, :, g + 1), view(W, :, g)
            @. Z[:, g, a] = (W1 - W0) / sq
        end
    end
    return Z
end

# Gaussian source (Model): the recursion of runBlock, vectorized over the rows of the block.
# The normals are drawn per chunk (pseudo-random) or per block (scrambled Sobol, nTotal paths in all).
function fillPaths!(buf::PathBlock, m::Model{T}, ds, start::Int, rows::Int; seed::Integer=1234, qmc::Bool=false,
    bridge::Bool=true, nTotal::Int=start + rows) where {T}
    Z = view(buf.Z, 1:rows, :, :)
    qmc ? sobolBlock!(Z, ds, nTotal, start, rows, seed; bridge=bridge, Z0=buf.Zs, tmp=buf.zt, W=buf.Wb) :
          drawNormals!(Z, start, rows, seed, buf.Zc)
    runGaussian!(view(buf.logS, 1:rows, :, :), view(buf.W, 1:rows, :), view(buf.IW, 1:rows, :), m, ds, Z)
    buf.S[1:rows, :, :] .= exp.(view(buf.logS, 1:rows, :, :))     # the exponential once, here, not at each date
    return buf
end

# The Gaussian recursion of the model: log spots, and the rate state W and IW, for the rows of Z (rows, dates, normals).
# Writes logS[row, date, asset], W[row, date] and IW[row, date]. The one implementation of the Ho-Lee short rate with
# lognormal assets, shared by every pricer (the block engine, the streaming engine and the legacy engines).
function runGaussian!(logS::AbstractArray{Float64,3}, W::AbstractMatrix{Float64}, IW::AbstractMatrix{Float64},
    m::Model, ds, Z::AbstractArray{Float64,3})
    rows = size(Z, 1)
    n = length(m.spots)
    ng = length(ds)
    s = m.sigmaR
    L = m.L
    Sc = [fill(log(x), rows) for x in m.spots]
    Wc = zeros(rows)
    IWc = zeros(rows)
    dIW = Vector{Float64}(undef, rows)
    G = [zeros(rows) for _ in 1:n+1]
    tp = 0.0
    @views for g in 1:ng
        t1 = ds[g]
        if t1 > tp
            dt = t1 - tp
            sdt = sqrt(dt)
            z1 = Z[:, g, 1]
            z2 = Z[:, g, 2]
            for i in 1:n+1
                G[i] .= L[i, 1] .* z1
                for k in 2:i
                    G[i] .+= L[i, k] .* Z[:, g, k+1]
                end
            end
            @. dIW = Wc * dt + (dt * sdt) * (z1 / 2 + z2 / sqrt(12))
            @. Wc += sdt * G[1]
            @. IWc += dIW
            for i in 1:n
                drift = m.r0 * dt + s^2 * (t1^3 - tp^3) / 6 - m.vols[i]^2 * dt / 2
                @. Sc[i] += drift + s * dIW + (m.vols[i] * sdt) * G[i+1]
            end
            tp = t1
        end
        for i in 1:n
            logS[:, g, i] .= Sc[i]
        end
        W[:, g] .= Wc
        IW[:, g] .= IWc
    end
    return logS
end

# Evaluates the product on the paths of a filled block (rows 1:rows). Returns the payoff of each path.
function evalBlock(cfg, prod::Product, entries, model, buf, rows::Int)   # any source, any block with S, W, IW
    n = length(model.spots)
    pv = zeros(rows)
    z0 = 0.0
    st = NamedTuple{keys(prod.state)}(Tuple(initValue(v, z0) for v in values(prod.state)))
    for e in entries
        Ss = [view(buf.S, 1:rows, e.g, i) for i in 1:n]   # views: the state lives only for this block
        m = Market(cfg, Ss, Ss[1], e.t, e.tp)
        sets, pays = decode(prod.rules[e.k].f(st, m))
        for pay in pays
            pv .+= pay.amount .* dfTo(model, e.t, view(buf.W, 1:rows, e.g), view(buf.IW, 1:rows, e.g), pay.date)
        end
        st = map(materialize, merge(st, sets))
    end
    return pv
end

# Tasks that generate paths. The Gaussian model generates cheaply and evaluation dominates (its evaluation allocates,
# and garbage collection stops all threads), so a quarter of the threads generate. Path generators that simulate a
# scheme (Heston, LV basket) are the bottleneck, so half of the threads generate.
defaultProducers(src::Model) = max(1, Threads.nthreads() ÷ 4)
defaultProducers(src) = max(1, Threads.nthreads() ÷ 2)

# Streaming pricer. nProducers tasks generate blocks of `block` paths, nConsumers tasks evaluate them. A block
# is recycled as soon as it is evaluated. The result does not depend on block, nProducers or nConsumers.
function priceStream(cfg, prod::Product, src, nPaths::Integer; seed::Integer=1234, qmc::Bool=false,
    bridge::Bool=true, block::Integer=4 * CHUNK, nProducers::Integer=defaultProducers(src),
    nConsumers::Integer=max(1, Threads.nthreads() - defaultProducers(src)))

    ds, entries = compileProduct(prod)
    ng = length(ds)
    na = length(src.spots)
    nk = na + 2
    nb = cld(nPaths, block)
    pvs = Vector{Float64}(undef, nPaths)
    nBuf = nProducers + nConsumers + 1
    free = Channel{PathBlock}(nBuf)
    full = Channel{Tuple{Int,PathBlock,Int}}(nBuf)
    for _ in 1:nBuf
        put!(free, PathBlock(block, ng, na, src isa Model ? nk : 0; nv=auxWidth(src)))
    end
    nextBlock = Threads.Atomic{Int}(0)
    producers = [Threads.@spawn begin
        while true
            b = Threads.atomic_add!(nextBlock, 1) + 1
            b > nb && break
            buf = take!(free)
            start = (b - 1) * block
            rows = min(block, nPaths - start)
            if src isa Model
                fillPaths!(buf, src, ds, start, rows; seed=seed, qmc=qmc, bridge=bridge, nTotal=nPaths)
            else
                fillPaths!(buf, src, ds, start, rows; seed=seed, qmc=qmc, bridge=bridge, nTotal=nPaths)
            end
            put!(full, (b, buf, rows))
        end
    end for _ in 1:nProducers]
    closer = Threads.@spawn try
        foreach(wait, producers)
    finally
        close(full)
    end
    consumers = [Threads.@spawn begin
        for (b, buf, rows) in full
            pv = evalBlock(cfg, prod, entries, src, buf, rows)
            start = (b - 1) * block
            pvs[start+1:start+rows] .= pv
            put!(free, buf)
        end
    end for _ in 1:nConsumers]
    foreach(wait, consumers)
    wait(closer)
    return mean(pvs), std(pvs) / sqrt(nPaths), pvs
end

# ---- Bermudan: the least squares engine of the library (AQFED.MonteCarlo.simulateEarlyExercise) ----
# The first half of the paths fits the decision rule, the second half prices. Values are in time 0 units: a cash flow
# X known at t is worth X * dfTo(m,t,W,IW,t) on the path, as in pathPayoff, so the backward induction needs no
# discounting between dates. The paths are generated by blocks in parallel tasks and only the exercise dates of the
# training paths are stored.

_svec(S, p, k) = [S[p, k, i] for i in axes(S, 3)]
_xvec(X, p, k) = [X[p, k, i] for i in axes(X, 3)]

function priceBermudanParallel(bd::Bermudan, model, nPaths::Integer; seed::Integer=1234, qmc::Bool=false,
    bridge::Bool=true, block::Integer=4 * CHUNK, nT::Integer=Threads.nthreads(), regMethod=MC.QRRegression())
    nPaths >= 4 || error("need at least 4 paths")
    ds = unique(sort(bd.exDates))
    exIdx = [findfirst(==(t), ds) for t in bd.exDates]
    K = length(bd.exDates)
    na = length(model.spots)
    nv = auxWidth(model)
    nb = length(bd.basis(Float64.(model.spots), bd.exDates[1], ones(nv)))
    # exercise value in time 0 units and regression variables of row r on exercise date k
    function exercise(buf, r, k)
        g, t = exIdx[k], bd.exDates[k]
        S = _svec(buf.S, r, g)
        return bd.intrinsic(S, t) * dfTo(model, t, buf.W[r, g], buf.IW[r, g], t), bd.basis(S, t, _xvec(buf.V, r, g))
    end
    mu, se = MC.simulateEarlyExercise(Int(nPaths), Int(nPaths ÷ 2), K, nb;
        newBuffer=() -> PathBlock(block, length(ds), na, model isa Model ? na + 2 : 0; nv=nv),
        fillBlock! = (buf, s, rows) -> fillPaths!(buf, model, ds, s, rows; seed=seed, qmc=qmc, bridge=bridge, nTotal=nPaths),
        trainPath! = (I, B, A, p, buf, r) -> begin
            for k in 1:K
                ex, basis = exercise(buf, r, k)
                I[p, k] = ex
                B[p, k, :] .= basis
            end
            0.0
        end,
        pricePath=(rule, buf, r) -> begin
            for k in 1:K
                ex, basis = exercise(buf, r, k)
                MC.exercises(rule, k, ex, basis) && return ex
            end
            0.0
        end,
        block=Int(block), nT=Int(nT), regMethod=regMethod)
    return mu, se
end

export Bermudan, bermudan, bermudanBasket, priceBermudan


# ---- adapters: stored Heston and local volatility basket paths, and the library generators as sources ----
# (the sources of the library generators for both grammars are in PathLib)
const PL = @__MODULE__
import AQFED.TermStructure: HestonModel, DoubleHestonModel, Curve, discountFactor, SVISection, VarianceSurfaceBySection,
    LocalVolatilityModel, ConstantRateCurve
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD

# Heston and double Heston for the payoff DSL. The paths come from AQFED (stored: MC.observedPaths; streamed: the
# scheme generator MC.schemePathGen).
# The model carries its curves: driftCurve gives the forward, discountCurve the discount factors. Payments are
# discounted with discountCurve, so a flat rate is just ConstantRateCurve.

struct HestonMC <: PL.MCModel
    spots::Vector{Float64}
    disc::Curve
    ds::Vector{Float64}
    logS::Array{Float64,3}     # path, date, asset (one asset)
    vari::Array{Float64,3}     # path, date, 1: the variance (single-asset Heston; zeros for double Heston)
end

# The variance is the auxiliary state of the Heston model for Bermudan regressions.
PL.auxAt(m::HestonMC, p::Int, g::Int) = [m.vari[p, g, 1]]

# Simulated log spots on the dates ds (sorted, may start at 0).
function hestonMC(model::Union{HestonModel,DoubleHestonModel}, spot::Real, ds, nPaths::Integer;
    method::MC.PathGenerator=MC.FullTruncation(), dt=1 / 200)
    dsv = collect(Float64, ds)
    positive = filter(t -> t > 0.0, dsv)
    nd = model isa DoubleHestonModel ? MC.ndims(model, positive, dt) : MC.ndims(model, positive, dt; method=method)
    rng = AbstractRNGSeq(Chacha8SIMD(), nd)
    if model isa HestonModel
        S, V = MC.observedPathsVariance(rng, model, Float64(spot), dsv, dt, 0, nPaths; method=method)
        return HestonMC([Float64(spot)], model.discountCurve, dsv, log.(reshape(S, nPaths, length(dsv), 1)),
            reshape(V, nPaths, length(dsv), 1))
    end
    obs = MC.observedPaths(rng, model, Float64(spot), dsv, dt, 0, nPaths; method=method)
    return HestonMC([Float64(spot)], model.discountCurve, dsv, log.(reshape(obs, nPaths, length(dsv), 1)),
        zeros(nPaths, length(dsv), 1))
end

function PL.scenario(m::HestonMC, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    ds == m.ds || error("the product's dates do not match the simulated grid")
    logS = [[m.logS[p, g, 1]] for g in eachindex(ds)]
    return logS, zeros(length(ds)), zeros(length(ds))
end

# Deterministic rates: the discount factor from time 0 to the payment date.
PL.dfTo(m::HestonMC, t::Real, W, IW, T::Real) = discountFactor(m.disc, T)

# Price of a product under Heston. The product's dates fix the simulated grid.
function hestonPrice(prod, model::Union{HestonModel,DoubleHestonModel}, spot::Real, nPaths::Integer; kwargs...)
    ds, _ = PL.compileProduct(prod)
    hm = hestonMC(model, spot, ds, nPaths; kwargs...)
    return PL.priceScalar(PL.Digital(), prod, hm, nPaths)
end

# Hand-coded autocall on the same paths, with the rules of PL.autocall, for comparison with the DSL.
function rawAutocall(hm::HestonMC, gidx, obs, coupon, barrier, nPaths)
    out = Vector{Float64}(undef, nPaths)
    T = obs[end]
    nk = length(obs) - 1
    for p in 1:nPaths
        S0 = exp(hm.logS[p, 1, 1])
        ko = 0.0
        pv = -1.0
        for k in 1:nk
            S = exp(hm.logS[p, gidx[k], 1])
            live = 1 - ko
            called = live * (S - barrier * S0 >= 0 ? 1.0 : 0.0)
            pv += coupon * called * discountFactor(hm.disc, obs[k])
            ko += called
        end
        out[p] = pv + (1 - ko) * discountFactor(hm.disc, T)
    end
    return out
end

# Streaming Heston source: the scheme generator of AQFED (pathgen_source.jl makes it a source of both engines).
# Pseudo-random: each block has its own stream, seeded from its first path. Scrambled Sobol: a block reads the points of
# its own paths (skipTo to its first path), so the paths are the stored ones.
hestonGen(model::Union{HestonModel,DoubleHestonModel}, spot::Real, ds; dt=1 / 200, method::MC.PathGenerator=MC.FullTruncation()) =
    MC.schemePathGen(model, Float64(spot), ds; dt=dt, method=method, withBB=false)

# Local volatility basket adapter. The paths come from AQFED's basket local volatility engine (MC.basketLVPaths).
# Each asset has its own LocalVolatilityModel with curves: driftCurve gives the forward and discountCurve the
# discount factors. The discount curve of the first model discounts the payments.

struct LVBasket <: PL.MCModel
    spots::Vector{Float64}
    disc::Curve
    ds::Vector{Float64}
    logS::Array{Float64,3}          # path, date, asset
end

# Simulated log spots on the dates ds (sorted, may start at 0).
function lvPaths(models::Vector{<:LocalVolatilityModel}, spots, corr, ds, nPaths; dtmax=1 / 200)
    issorted(ds) || error("dates must be sorted")
    rng = AbstractRNGSeq(Chacha8SIMD(), MC.ndims(models, collect(Float64, ds), dtmax))
    obs = MC.basketLVPaths(rng, models, spots, corr, collect(Float64, ds), dtmax, 0, nPaths)
    return LVBasket(Float64.(spots), models[1].discountCurve, collect(Float64, ds), log.(obs))
end

function PL.scenario(m::LVBasket, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    ds == m.ds || error("the product's dates do not match the simulated grid")
    logS = [m.logS[p, g, :] for g in eachindex(ds)]
    return logS, zeros(length(ds)), zeros(length(ds))
end

PL.dfTo(m::LVBasket, t::Real, W, IW, T::Real) = discountFactor(m.disc, T)

# Streaming basket source: the local volatility generator of AQFED (pathgen_source.jl makes it a source of both
# engines), on the random numbers of the stored paths.
lvGen(models::Vector{<:LocalVolatilityModel}, spots, corr, ds; dtmax=1 / 200) =
    MC.lvPathGen(models, Float64.(spots), Float64.(corr), ds; dt=dtmax, withBB=false)


# Price of a product under the basket. The product's dates fix the simulated grid.
function lvPrice(prod, models, spots, corr, nPaths; kwargs...)
    ds, _ = PL.compileProduct(prod)
    model = lvPaths(models, spots, corr, ds, nPaths; kwargs...)
    return PL.priceScalar(PL.Digital(), prod, model, nPaths)
end

# Local volatility model from a flat volatility, rate r and dividend yield q (as curves)
flat(σ, r, q, spot) = LocalVolatilityModel(VarianceSurfaceBySection([SVISection(σ^2, 0.0, 0.0, 1.0, 0.0, 1.0, spot)], [1.0]),
    ConstantRateCurve(r - q), ConstantRateCurve(r))

export HestonMC, hestonMC, hestonPrice, hestonGen, rawAutocall, LVBasket, lvPaths, lvPrice, lvGen, flat

end # module
