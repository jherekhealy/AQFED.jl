# Readable payoff syntax, still pure (threaded state, no mutation) so AD and vectorization stay possible.
#
# A product is a state and rules:
#   Product(state = (S0 = 0.0, ko = 0.0), rules = [...])
#
# A rule runs on a set of dates and receives the state and the market at that date:
#   on(dates; lag = 0.0) do st, m
#       ...
#       update(st; ko = ...), payment(m.payDate, amount)
#   end
#
#   st            the state of the path (read with st.ko)
#   m.S           spot on this date
#   m.t           this date
#   m.payDate     this date + lag, the date a payment of this rule is made
#   above(m, a, b)  1 if a >= b, smoothed or digital according to the policy chosen for the run
#
# A rule's value is its last expression: the new state, optionally with payments, as a state alone,
# (state, payment), or (state, (p1, p2, ...)). There is no return statement.
# The engine discounts every payment from its date and sums them. Products never mention discounting.
#
# Smoothing is a run option: price(Digital(), ...) or price(Logistic(0.5), ...). The product text does not change.

include(joinpath(@__DIR__, "step_dsl.jl"))
import .StepDSL as SD
using Random, Statistics

# ---- run options ----

struct Digital end
struct Logistic
    eps::Float64
end

indicator(::Digital, x) = x >= 0 ? 1.0 : 0.0
indicator(c::Logistic, x) = 1 / (1 + exp(-x / c.eps))

# ---- what a rule sees ----

struct Market{C,S}
    cfg::C
    S::S
    t::Float64
    payDate::Float64
end

above(m::Market, a, b) = indicator(m.cfg, a - b)

# ---- what a rule returns ----

struct Payment{A}
    date::Float64
    amount::A
end
payment(date::Real, amount) = Payment(Float64(date), amount)

update(st::NamedTuple; kw...) = merge(st, (; kw...))

unpack(st::NamedTuple) = (st, ())
unpack(out::Tuple{NamedTuple,Payment}) = (out[1], (out[2],))
unpack(out::Tuple{NamedTuple,Tuple}) = out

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

# Entries in the order they run: by date, then by declaration order of the rule.
function compileProduct(prod::Product)
    raw = NamedTuple[]
    for (k, r) in enumerate(prod.rules), t in r.dates
        push!(raw, (t=t, k=k, tp=t + r.lag, f=r.f))
    end
    sort!(raw; by=e -> (e.t, e.k))
    ds = sort(unique([e.t for e in raw]))
    entries = [(g=findfirst(==(e.t), ds), t=e.t, tp=e.tp, f=e.f) for e in raw]
    return ds, entries
end

function pathPayoff(cfg, prod::Product, entries, model, ds, Z, p::Int)
    logS, W, IW = SD.scenario(model, ds, Z, p)
    st = map(v -> v + zero(model.spot), prod.state)
    pv = zero(model.spot)
    for e in entries
        m = Market(cfg, exp(logS[e.g]), e.t, e.tp)
        st, pays = unpack(e.f(st, m))
        for pay in pays
            pv += pay.amount * SD.dfTo(model, e.t, W[e.g], IW[e.g], pay.date)
        end
    end
    return pv
end

function price(cfg, prod::Product, model, nPaths::Integer; seed::Integer=1234)
    ds, entries = compileProduct(prod)
    Z = SD.normals(length(ds), nPaths, seed)
    pvs = [pathPayoff(cfg, prod, entries, model, ds, Z, p) for p in 1:nPaths]
    return mean(pvs), std(pvs) / sqrt(nPaths), pvs
end

# ---- products ----

# Autocall: -100% at time 0, coupon at each observation until called, notional at maturity if not called.
function autocall(; obs, coupon, barrier)
    T = obs[end]
    Product(
        state=(S0=0.0, ko=0.0),
        rules=[
            on(0.0) do st, m
                update(st; S0=m.S), payment(m.payDate, -1.0)
            end,
            on(obs[1:end-1]) do st, m
                live = 1 - st.ko
                called = live * above(m, m.S, barrier * st.S0)
                (update(st; ko=st.ko + called), payment(m.payDate, coupon * called))
            end,
            on(T) do st, m
                (st, payment(m.payDate, 1 - st.ko))
            end,
        ])
end

# Accumulator, Version A: shares accrue while not knocked out (1200 above strike, else 600).
# A knock-out settles the accumulated shares after `lag`. Settlement on the `periodic` dates while not knocked out.
function accumulator(; times, periodic, strike, barrier, lag)
    Product(
        state=(Q=0.0, ko=0.0),
        rules=[
            on(times) do st, m
                live = 1 - st.ko
                Q = st.Q + live * (600 + 600 * above(m, m.S, strike))
                called = live * above(m, m.S, barrier)
                (update(st; Q=Q, ko=st.ko + called),
                    payment(m.t + lag, called * Q * (m.S - strike)))
            end,
            on(periodic) do st, m
                live = 1 - st.ko
                (update(st; Q=(1 - live) * st.Q),
                    payment(m.payDate, live * st.Q * (m.S - strike)))
            end,
        ])
end

# Arithmetic cliquet: capped and floored period returns, summed, then capped and floored at maturity.
function cliquet(; obs, localCap, localFloor, cap, floor, strike, notional=1.0)
    T = obs[end]
    Product(
        state=(Sprev=0.0, total=0.0),
        rules=[
            on(0.0) do st, m
                update(st; Sprev=m.S)
            end,
            on(obs) do st, m
                r = m.S / st.Sprev - 1
                update(st; Sprev=m.S, total=st.total + clamp(r, localFloor, localCap))
            end,
            on(T) do st, m
                (st, payment(m.payDate, notional * max(min(st.total, cap) - strike, floor)))
            end,
        ])
end

# Corridor variance swap: squared log returns of the periods whose starting spot is in [L, U], paid at maturity.
function corridorVarSwap(; obs, L, U, K, notional=1.0)
    T = obs[end]
    Product(
        state=(prev=0.0, var=0.0),
        rules=[
            on(0.0) do st, m
                update(st; prev=m.S)
            end,
            on(obs) do st, m
                inside = above(m, st.prev, L) * above(m, U, st.prev)
                update(st; var=st.var + inside * log(m.S / st.prev)^2, prev=m.S)
            end,
            on(T) do st, m
                (st, payment(m.payDate, notional * (st.var - K)))
            end,
        ])
end

# Discretely sampled arithmetic Asian call on the average of the observations.
function asian(; obs, strike)
    T = obs[end]
    n = length(obs)
    Product(
        state=(sum=0.0,),
        rules=[
            on(obs) do st, m
                update(st; sum=st.sum + m.S)
            end,
            on(T) do st, m
                avg = st.sum / n
                (st, payment(m.payDate, max(avg - strike, zero(avg))))
            end,
        ])
end
