# Payoffs as pure step functions over threaded state, with a smoothing policy for indicators.
#
# A product is a state initializer and a list of rules. A rule is a schedule plus a step function:
#   on(schedule, (cfg, st, t, tPay, S, disc) -> (newState, pays))
#     cfg    smoothing policy, used through ind(cfg, x)
#     st     state of the path, a named tuple of numbers, threaded through the steps
#     t      fixing date, tPay the payment date of this rule (t + lag)
#     S      spot on the fixing date
#     disc   disc(T) = P(t,T)/B(t), the discount factor from t to T on this path
#     pays   tuple of (payDate, amount)
# Rules on the same date run in declaration order. Schedules are data, the engine walks them.
#
# Every number in a step is generic, so ForwardDiff can differentiate the price through the whole payoff.
module StepDSL

using Random, Statistics

export HoLee, Digital, Logistic, ind, Schedule, on, Product, price, pathPayoffs
export autocall, accumulator, cliquet, corridorVarSwap, asian

# ---- smoothing policy ----

abstract type Smoothing end
struct Digital <: Smoothing end
struct Logistic <: Smoothing
    eps::Float64
end

# 1 if x >= 0 else 0. For AD, zero derivative almost everywhere.
ind(::Digital, x) = x >= 0 ? 1.0 : 0.0
# smooth version, same limit as eps goes to 0
ind(c::Logistic, x) = 1 / (1 + exp(-x / c.eps))

# ---- model: Ho-Lee short rate, stock correlated, parametric in the number type ----

struct HoLee{T}
    spot::T
    sigmaS::T
    rho::T
    r0::T
    sigmaR::T
end

HoLee(spot, sigmaS, rho, r0, sigmaR) = HoLee(promote(spot, sigmaS, rho, r0, sigmaR)...)

# Scenario of path p on the timeline ds: log spot, W and ∫W at each date. Normals Z[p,g,1:3].
function scenario(m::HoLee, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    T = typeof(m.spot)
    ng = length(ds)
    logS = Vector{T}(undef, ng)
    W = Vector{T}(undef, ng)
    IW = Vector{T}(undef, ng)
    s = m.sigmaR
    sig = m.sigmaS
    rho = m.rho
    rp = sqrt(1 - rho^2)
    tp = 0.0
    Wc = zero(T)
    IWc = zero(T)
    Sc = log(m.spot)
    for g in 1:ng
        t1 = ds[g]
        if t1 > tp
            dt = t1 - tp
            sdt = sqrt(dt)
            z1 = Z[p, g, 1]
            z2 = Z[p, g, 2]
            z3 = Z[p, g, 3]
            dW = sdt * z1
            dIW = Wc * dt + dt * sdt * (z1 / 2 + z2 / sqrt(12))
            dWs = rho * dW + rp * sdt * z3
            Sc = Sc + m.r0 * dt + s^2 * (t1^3 - tp^3) / 6 + s * dIW - sig^2 * dt / 2 + sig * dWs
            Wc = Wc + dW
            IWc = IWc + dIW
            tp = t1
        end
        logS[g] = Sc
        W[g] = Wc
        IW[g] = IWc
    end
    return logS, W, IW
end

# P(t,T)/B(t) given the state (W, ∫W) at t
function dfTo(m::HoLee, t::Real, W, IW, T::Real)
    s = m.sigmaR
    tau = T - t
    exp(-tau * (m.r0 + s^2 * t^2 / 2 + s * W) - s^2 * t * tau^2 / 2 - (m.r0 * t + s^2 * t^3 / 6 + s * IW))
end

# ---- schedules, rules, products ----

struct Schedule
    dates::Vector{Float64}
    lag::Float64              # payment date = fixing date + lag
end
Schedule(dates; lag=0.0) = Schedule(collect(Float64, dates), Float64(lag))

struct Rule
    sched::Schedule
    f::Any
end
on(sched::Schedule, f) = Rule(sched, f)

struct Product
    init::Any                 # z -> state, z is zero of the number type
    rules::Vector{Rule}
end

# Timeline: distinct dates in order, and the (date, rule) entries in the order they are run.
function compile(prod::Product)
    entries = NamedTuple[]
    for (k, r) in enumerate(prod.rules), t in r.sched.dates
        push!(entries, (t=t, k=k, tp=t + r.sched.lag, rule=r))
    end
    sort!(entries; by=e -> (e.t, e.k))
    ds = sort(unique([e.t for e in entries]))
    entries = [(g=findfirst(==(e.t), ds), t=e.t, tp=e.tp, rule=e.rule) for e in entries]
    return ds, entries
end

function pathPayoff(cfg, prod::Product, entries, model::HoLee, ds, Z, p::Int)
    logS, W, IW = scenario(model, ds, Z, p)
    st = prod.init(zero(model.spot))
    pv = zero(model.spot)
    for e in entries
        S = exp(logS[e.g])
        w = W[e.g]
        iw = IW[e.g]
        t = e.t
        disc = T -> dfTo(model, t, w, iw, T)
        st, pays = e.rule.f(cfg, st, t, e.tp, S, disc)
        for (T, a) in pays
            pv += a * disc(T)
        end
    end
    return pv
end

const CHUNK = 1024

# Normals in the same layout and order as the vector engine, so the same paths are used.
function normals(ng::Int, nPaths::Int, seed::Integer)
    Z = Array{Float64,3}(undef, nPaths, ng, 3)
    for c in 1:cld(nPaths, CHUNK)
        rng = Xoshiro(seed + 1_000_003 * c)
        Zc = randn(rng, CHUNK, ng, 3)
        first = (c - 1) * CHUNK + 1
        last = min(c * CHUNK, nPaths)
        Z[first:last, :, :] = Zc[1:last-first+1, :, :]
    end
    return Z
end

function pathPayoffs(cfg, prod::Product, model::HoLee, nPaths::Integer; seed::Integer=1234)
    ds, entries = compile(prod)
    Z = normals(length(ds), nPaths, seed)
    return [pathPayoff(cfg, prod, entries, model, ds, Z, p) for p in 1:nPaths]
end

function price(cfg, prod::Product, model::HoLee, nPaths::Integer; seed::Integer=1234)
    pvs = pathPayoffs(cfg, prod, model, nPaths; seed=seed)
    return mean(pvs), std(pvs) / sqrt(nPaths), pvs
end

# ---- products written as step functions ----

# Autocall: -100% at 0, monthly observations with coupon if S >= barrier * S0 (first time only), notional at maturity.
function autocall(; obs, coupon, barrier)
    T = obs[end]
    Product(z -> (S0=z, ko=z), [
        on(Schedule([0.0]), (cfg, st, t, tp, S, disc) -> ((S0=S, ko=st.ko), ((tp, -1.0),))),
        on(Schedule(obs[1:end-1]), (cfg, st, t, tp, S, disc) -> begin
            live = 1 - st.ko
            hit = live * ind(cfg, S - barrier * st.S0)
            ((S0=st.S0, ko=st.ko + hit), ((tp, coupon * hit),))
        end),
        on(Schedule([T]), (cfg, st, t, tp, S, disc) -> (st, ((tp, 1 - st.ko),))),
    ])
end

# Accumulator, Version A: shares accrue (1200 above strike, else 600) while not knocked out.
# Knock-out at S >= barrier settles the accumulated shares after `lag`. Periodic settlement every payEvery dates.
function accumulator(; times, strike, barrier, lag, payEvery)
    periodic = times[payEvery:payEvery:end]
    Product(z -> (Q=z, ko=z), [
        on(Schedule(times), (cfg, st, t, tp, S, disc) -> begin
            live = 1 - st.ko
            Q = st.Q + live * (600 + 600 * ind(cfg, S - strike))
            hit = live * ind(cfg, S - barrier)
            ((Q=Q, ko=st.ko + hit), ((t + lag, hit * Q * (S - strike)),))
        end),
        on(Schedule(periodic), (cfg, st, t, tp, S, disc) -> begin
            live = 1 - st.ko
            ((Q=st.Q * (1 - live), ko=st.ko), ((t, live * st.Q * (S - strike)),))
        end),
    ])
end

# Arithmetic cliquet: locally capped and floored period returns, summed, then capped and floored.
function cliquet(; obs, localCap, localFloor, cap, floor, strike, notional=1.0)
    T = obs[end]
    Product(z -> (Sprev=z, total=z), [
        on(Schedule([0.0]), (cfg, st, t, tp, S, disc) -> ((Sprev=S, total=st.total), ())),
        on(Schedule(obs), (cfg, st, t, tp, S, disc) -> begin
            total = st.total + min(max(S / st.Sprev - 1, localFloor), localCap)
            pays = t == T ? ((tp, notional * max(min(total, cap) - strike, floor)),) : ()
            ((Sprev=S, total=total), pays)
        end),
    ])
end

# Corridor variance swap: sum of squared log returns over periods whose starting spot is in [L, U], paid at T.
function corridorVarSwap(; obs, L, U, K, notional=1.0)
    T = obs[end]
    Product(z -> (prev=z, var=z), [
        on(Schedule([0.0]), (cfg, st, t, tp, S, disc) -> ((prev=S, var=st.var), ())),
        on(Schedule(obs), (cfg, st, t, tp, S, disc) -> begin
            inside = ind(cfg, st.prev - L) * ind(cfg, U - st.prev)
            var = st.var + inside * log(S / st.prev)^2
            pays = t == T ? ((tp, notional * (var - K)),) : ()
            ((prev=S, var=var), pays)
        end),
    ])
end

# Discretely sampled arithmetic Asian call, average over obs, paid at the last date.
function asian(; obs, strike)
    T = obs[end]
    n = length(obs)
    Product(z -> (sum=z,), [
        on(Schedule(obs), (cfg, st, t, tp, S, disc) -> begin
            s = st.sum + S
            pays = t == T ? ((tp, max(s / n - strike, zero(s))),) : ()
            ((sum=s,), pays)
        end),
    ])
end

end # module
