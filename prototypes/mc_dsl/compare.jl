# Comparison of two payoff styles on the same scenarios (Ho-Lee, one thread).
#
# Option 1: scalar callbacks (st, S, pay) -> nothing. st.field is the state of the current path,
#           pay(T, amount) pays on date T. The engine loops over the paths.
# Option 2: pure steps (st, S) -> (newst, pays), pays is a tuple of (payDate, amount).
#
# Both are driven by the same normals and the same scenario generator, so the prices must agree exactly.
include(joinpath(@__DIR__, "mcdsl.jl"))
using .MCDSL
using Random, Statistics

# ---- scalar discounting, P(t,T)/B(t) for one path ----
dfScalar(m::HoLeeEquity, sc, p, g, t, T) = begin
    s = m.sigmaR
    tau = T - t
    a = m.r0 + s^2 * t^2 / 2
    b = s^2 * t * tau^2 / 2
    c = m.r0 * t + s^2 * t^3 / 6
    exp(-tau * (a + s * sc.aux.W[p, g]) - b - (c + s * sc.aux.IW[p, g]))
end
dfScalar(m::FlatRateEquity, sc, p, g, t, T) = exp(-m.r * T)

# ---- option 1 machinery ----

# state of path p: st.field reads and writes the arrays at p
struct StateView{NT}
    arrs::NT
    p::Int
end
@inline Base.getproperty(v::StateView, s::Symbol) = getfield(getfield(v, :arrs), s)[getfield(v, :p)]
@inline Base.setproperty!(v::StateView, s::Symbol, x) = (getfield(getfield(v, :arrs), s)[getfield(v, :p)] = x; x)

# pay(T, amount) for path p on date index g (time t)
struct Payer{M,S}
    model::M
    sc::S
    pv::Vector{Float64}
    p::Int
    g::Int
    t::Float64
end
@inline function (pa::Payer)(T::Real, amount)
    pa.pv[pa.p] += amount * dfScalar(pa.model, pa.sc, pa.p, pa.g, pa.t, T)
    return nothing
end

struct Prod1{NT}
    init::NT
    steps::Vector{Tuple{Float64,Any}}   # (date, callback)
end

struct Prod2{NT}
    init::NT
    steps::Vector{Tuple{Float64,Any}}   # (date, step)
end

function runStep1!(f::F, arrs, sc, model, pv, g, t) where {F}
    logS = sc.logS
    @inbounds for p in eachindex(pv)
        f(StateView(arrs, p), exp(logS[p, g]), Payer(model, sc, pv, p, g, t))
    end
    return nothing
end

# same loop, asking the compiler for SIMD
function runStep1simd!(f::F, arrs, sc, model, pv, g, t) where {F}
    logS = sc.logS
    @inbounds @simd for p in eachindex(pv)
        f(StateView(arrs, p), exp(logS[p, g]), Payer(model, sc, pv, p, g, t))
    end
    return nothing
end

function runStep2!(f::F, sts::Vector{NT}, sc, model, pv, g, t) where {F,NT}
    logS = sc.logS
    @inbounds for p in eachindex(sts)
        st, pays = f(sts[p], exp(logS[p, g]))
        sts[p] = st
        for (T, a) in pays
            pv[p] += a * dfScalar(model, sc, p, g, t, T)
        end
    end
    return nothing
end

# Runs the product on nPaths paths, chunks of MCDSL.CHUNK paths, single thread.
function price1(prod::Prod1, model, nPaths::Integer; seed::Integer=1234, simd::Bool=false)
    ds = [t for (t, _) in prod.steps]
    ng = length(ds)
    C = MCDSL.CHUNK
    sc = MCDSL.allocScenarios(model, C, ng)
    Z = zeros(C, ng, 3)
    pvs = Vector{Float64}(undef, nPaths)
    for c in 1:cld(nPaths, C)
        rng = Xoshiro(seed + 1_000_003 * c)
        randn!(rng, Z)
        MCDSL.generate!(model, sc, Z, ds)
        arrs = map(x -> fill(x, C), prod.init)
        pv = zeros(C)
        for (g, (t, f)) in enumerate(prod.steps)
            simd ? runStep1simd!(f, arrs, sc, model, pv, g, t) : runStep1!(f, arrs, sc, model, pv, g, t)
        end
        first = (c - 1) * C + 1
        last = min(c * C, nPaths)
        pvs[first:last] = pv[1:last-first+1]
    end
    return pvs
end

function price2(prod::Prod2, model, nPaths::Integer; seed::Integer=1234)
    ds = [t for (t, _) in prod.steps]
    ng = length(ds)
    C = MCDSL.CHUNK
    sc = MCDSL.allocScenarios(model, C, ng)
    Z = zeros(C, ng, 3)
    pvs = Vector{Float64}(undef, nPaths)
    for c in 1:cld(nPaths, C)
        rng = Xoshiro(seed + 1_000_003 * c)
        randn!(rng, Z)
        MCDSL.generate!(model, sc, Z, ds)
        sts = [prod.init for _ in 1:C]
        pv = zeros(C)
        for (g, (t, f)) in enumerate(prod.steps)
            runStep2!(f, sts, sc, model, pv, g, t)
        end
        first = (c - 1) * C + 1
        last = min(c * C, nPaths)
        pvs[first:last] = pv[1:last-first+1]
    end
    return pvs
end

# ---- products, option 1 ----

function autocall1(obs; coupon, barrier)
    T = obs[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S, pay) -> (st.S0 = S; pay(0.0, -1.0); nothing)))
    for t in obs[1:end-1]
        push!(steps, (t, (st, S, pay) -> begin
            hit = !st.ko && S >= barrier * st.S0
            pay(t, hit ? coupon : 0.0)
            st.ko = st.ko || hit
            nothing
        end))
    end
    push!(steps, (T, (st, S, pay) -> (pay(T, st.ko ? 0.0 : 1.0); nothing)))
    return Prod1((S0=0.0, ko=false), steps)
end

function accumulator1(times; strike, barrier, lag, payEvery)
    steps = Tuple{Float64,Any}[]
    for (i, t) in enumerate(times)
        push!(steps, (t, (st, S, pay) -> begin
            if !st.ko
                st.Q += S > strike ? 1200.0 : 600.0
            end
            hit = !st.ko && S >= barrier
            if hit
                pay(t + lag, st.Q * (S - strike))
            end
            st.ko = st.ko || hit
            if i % payEvery == 0 && !st.ko
                pay(t, st.Q * (S - strike))
                st.Q = 0.0
            end
            nothing
        end))
    end
    return Prod1((Q=0.0, ko=false), steps)
end

function cliquet1(times; localCap, localFloor, cap, floor, strike, notional=1.0)
    T = times[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S, pay) -> (st.Sprev = S; nothing)))
    for t in times
        push!(steps, (t, (st, S, pay) -> begin
            st.total += clamp(S / st.Sprev - 1, localFloor, localCap)
            st.Sprev = S
            if t == T
                pay(T, notional * max(min(st.total, cap) - strike, floor))
            end
            nothing
        end))
    end
    return Prod1((Sprev=0.0, total=0.0), steps)
end

# corridor variance swap: sum of squared log returns while the previous spot is in [L, U], paid at T
function corridorVarSwap1(times; L, U, K, notional=1.0)
    T = times[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S, pay) -> (st.prev = S; nothing)))
    for t in times
        push!(steps, (t, (st, S, pay) -> begin
            if L <= st.prev <= U
                st.var += log(S / st.prev)^2
            end
            st.prev = S
            if t == T
                pay(T, notional * (st.var - K))
            end
            nothing
        end))
    end
    return Prod1((prev=0.0, var=0.0), steps)
end

# ---- products, option 2 (pure steps) ----

function autocall2(obs; coupon, barrier)
    T = obs[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S) -> ((S0=S, ko=st.ko), ((0.0, -1.0),))))
    for t in obs[1:end-1]
        push!(steps, (t, (st, S) -> begin
            hit = !st.ko && S >= barrier * st.S0
            ((S0=st.S0, ko=st.ko || hit), ((t, hit ? coupon : 0.0),))
        end))
    end
    push!(steps, (T, (st, S) -> ((S0=st.S0, ko=st.ko), ((T, st.ko ? 0.0 : 1.0),))))
    return Prod2((S0=0.0, ko=false), steps)
end

function accumulator2(times; strike, barrier, lag, payEvery)
    steps = Tuple{Float64,Any}[]
    for (i, t) in enumerate(times)
        push!(steps, (t, (st, S) -> begin
            Q = st.Q + (st.ko ? 0.0 : (S > strike ? 1200.0 : 600.0))
            hit = !st.ko && S >= barrier
            ko = st.ko || hit
            periodic = i % payEvery == 0 && !ko
            pKO = hit ? Q * (S - strike) : 0.0
            pPer = periodic ? Q * (S - strike) : 0.0
            ((Q=periodic ? 0.0 : Q, ko=ko), ((t + lag, pKO), (t, pPer)))
        end))
    end
    return Prod2((Q=0.0, ko=false), steps)
end

function cliquet2(times; localCap, localFloor, cap, floor, strike, notional=1.0)
    T = times[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S) -> ((Sprev=S, total=st.total), ((0.0, 0.0),))))
    for t in times
        push!(steps, (t, (st, S) -> begin
            total = st.total + clamp(S / st.Sprev - 1, localFloor, localCap)
            pay = t == T ? notional * max(min(total, cap) - strike, floor) : 0.0
            ((Sprev=S, total=total), ((t, pay),))
        end))
    end
    return Prod2((Sprev=0.0, total=0.0), steps)
end

function corridorVarSwap2(times; L, U, K, notional=1.0)
    T = times[end]
    steps = Tuple{Float64,Any}[]
    push!(steps, (0.0, (st, S) -> ((prev=S, var=st.var), ((0.0, 0.0),))))
    for t in times
        push!(steps, (t, (st, S) -> begin
            var = (L <= st.prev <= U) ? st.var + log(S / st.prev)^2 : st.var
            pay = t == T ? notional * (var - K) : 0.0
            ((prev=S, var=var), ((t, pay),))
        end))
    end
    return Prod2((prev=0.0, var=0.0), steps)
end

# ---- checks and timings ----

function allocCheck()
    m = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    p1 = autocall1(obs, coupon=0.05, barrier=1.0)
    price1(p1, m, 1024)
    println("option1 allocations for 100k paths: ", @allocated price1(p1, m, 100_000), " bytes")
    p2 = autocall2(obs, coupon=0.05, barrier=1.0)
    price2(p2, m, 1024)
    println("option2 allocations for 100k paths: ", @allocated price2(p2, m, 100_000), " bytes")
end

function checks()
    m = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
    n = 20_000
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    times = collect(range(1 / 12, stop=1.0, step=1 / 12))
    cases = [
        ("autocall", autocall1(obs, coupon=0.05, barrier=1.0), autocall2(obs, coupon=0.05, barrier=1.0),
            MCDSL.autocall(obsTimes=obs, coupon=0.05, barrier=1.0)),
        ("accumulator", accumulator1(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3),
            accumulator2(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3),
            MCDSL.accumulator(times=times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)),
        ("cliquet", cliquet1(obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
            cliquet2(obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
            MCDSL.cliquet(obsTimes=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05)),
    ]
    for (name, p1, p2, vec) in cases
        a = price1(p1, m, n)
        b = price2(p2, m, n)
        v = MCDSL.simulate(vec, m, n)
        println(rpad(name, 14), " option1 vs option2 max diff: ", maximum(abs.(a .- b)),
            "   option1 vs vector engine: ", maximum(abs.(a .- v)))
    end
    cv1 = corridorVarSwap1(obs, L=95.0, U=110.0, K=0.04)
    cv2 = corridorVarSwap2(obs, L=95.0, U=110.0, K=0.04)
    println(rpad("corridor VS", 14), " option1 vs option2 max diff: ", maximum(abs.(price1(cv1, m, n) .- price2(cv2, m, n))))
end

function timings()
    m = HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
    n = 100_000
    obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
    times = collect(range(1 / 12, stop=1.0, step=1 / 12))
    cases = [
        ("autocall", autocall1(obs, coupon=0.05, barrier=1.0), autocall2(obs, coupon=0.05, barrier=1.0),
            MCDSL.autocall(obsTimes=obs, coupon=0.05, barrier=1.0)),
        ("accumulator", accumulator1(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3),
            accumulator2(times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3),
            MCDSL.accumulator(times=times, strike=100.0, barrier=110.0, lag=1 / 12, payEvery=3)),
        ("cliquet", cliquet1(obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
            cliquet2(obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05),
            MCDSL.cliquet(obsTimes=obs, localCap=0.1, localFloor=-0.02, cap=0.5, floor=0.0, strike=0.05)),
    ]
    println("time per path in ns, one thread, ", n, " paths")
    for (name, p1, p2, vec) in cases
        t1 = minimum([@elapsed price1(p1, m, n) for _ in 1:3])
        t1s = minimum([@elapsed price1(p1, m, n, simd=true) for _ in 1:3])
        t2 = minimum([@elapsed price2(p2, m, n) for _ in 1:3])
        tv = minimum([@elapsed MCDSL.simulate(vec, m, n) for _ in 1:3])
        println(rpad(name, 14), " option1: ", round(Int, 1e9 * t1 / n), "  option1+simd: ", round(Int, 1e9 * t1s / n),
            "  option2: ", round(Int, 1e9 * t2 / n), "  vector engine: ", round(Int, 1e9 * tv / n))
    end
    cv1 = corridorVarSwap1(obs, L=95.0, U=110.0, K=0.04)
    cv2 = corridorVarSwap2(obs, L=95.0, U=110.0, K=0.04)
    t1 = minimum([@elapsed price1(cv1, m, n) for _ in 1:3])
    t2 = minimum([@elapsed price2(cv2, m, n) for _ in 1:3])
    println(rpad("corridor VS", 14), " option1: ", round(Int, 1e9 * t1 / n), "  option2: ", round(Int, 1e9 * t2 / n))
end

if abspath(PROGRAM_FILE) == @__FILE__
    checks()
    allocCheck()
    timings()
end
