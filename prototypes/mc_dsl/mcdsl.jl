# Prototype: event-based Monte-Carlo payoff scripts with exact discounting, vectorized over blocks of paths.
#
# A script is a list of dated events. Each event is a vector operation over a block of paths:
#   Observe(date, f)        vars <- f(vars, S)                    S: spots on the block (copy it to keep it)
#   Pay(date, payDate, f)   pv   <- pv + f(vars, S) * P(date, payDate) / B(date)
#
# Two decoupled stages, both writing into preallocated workspaces:
#   1. generate!(model, sc, Z, ds): from the normals Z (n, ng, 3) build the scenarios sc on the timeline.
#      Depends only on the model and the timeline, never on the payoff.
#   2. evaluateBlock!(...): sweep the events over the timeline on a block of paths, reading sc.
# Chunks of CHUNK paths are generated in parallel threads, one workspace per thread, each chunk with its own
# random stream, so the result depends neither on the block size nor on the number of threads.
#
# Model interface (new models implement these):
#   allocScenarios(m, n, ng)                      storage for n paths on ng dates (logS plus model state in aux)
#   generate!(m, sc, Z, ds)                       exact transitions on the timeline
#   discountToZero!(out, m, sc, rows, g, t, T)    P(t,T)/B(t) for the paths `rows` on date g (time t)
# Stochastic rates add state arrays to aux and implement generate! and discountToZero!. The payoff code is unchanged.
#
# Models here: flat deterministic rate, and Ho-Lee short rate with flat initial curve (bank-account measure):
#   r(t) = r0 + sigmaR^2 t^2/2 + sigmaR W(t),   B(t) = exp(∫_0^t r),   P(t,T) = exp(-(T-t) r(t) - sigmaR^2 t (T-t)^2/2)
# Increments are exact for any step size: (W, ∫W) are jointly Gaussian and the stock is exact given the rate path.
module MCDSL

using Random, Statistics

# The Ho-Lee model is the one of the payoff library (PayoffLib, payoff_lib.jl), loaded once for all engines.
isdefined(Main, :PayoffLib) || Base.include(Main, joinpath(@__DIR__, "payoff_lib.jl"))
const PLib = Main.PayoffLib
holeeModel(m) = PLib.HoLee(m.spot, m.sigmaS, m.rho, m.r0, m.sigmaR)

export FlatRateEquity, HoLeeEquity, Observe, Pay, Script, simulate, price, payments, groupDates
export allocScenarios, generate!, discountToZero!, discountFactor
export vanilla, autocall, accumulator, cliquet, asian

abstract type MCModel end

# Deterministic rate r, the stock has log-normal dynamics under the bank-account measure.
struct FlatRateEquity <: MCModel
    spot::Float64
    sigma::Float64
    r::Float64
end

struct HoLeeEquity <: MCModel
    spot::Float64
    sigmaS::Float64   # equity volatility
    rho::Float64      # correlation between equity and short-rate Brownian motions
    r0::Float64       # flat initial curve, continuously compounded
    sigmaR::Float64   # Ho-Lee short rate volatility
end

# ---- scenarios: storage on the timeline ----

# logS is (n, ng); aux holds the model state arrays, each (n, ng).
struct Scenarios{A<:NamedTuple}
    logS::Matrix{Float64}
    aux::A
end

allocScenarios(m::FlatRateEquity, n::Integer, ng::Integer) = Scenarios(zeros(n, ng), NamedTuple())
allocScenarios(m::HoLeeEquity, n::Integer, ng::Integer) = Scenarios(zeros(n, ng), (W=zeros(n, ng), IW=zeros(n, ng)))

# ---- model: stage 1, path generation ----

# Exact transition of the stock with a flat rate. Column 1 is the initial date, a date equal to the previous one copies it.
function generate!(m::FlatRateEquity, sc::Scenarios, Z::Array{Float64,3}, ds::AbstractVector{<:Real})
    L = sc.logS
    n = size(Z, 1)
    tprev = 0.0
    for g in eachindex(ds)
        t1 = Float64(ds[g])
        if t1 > tprev
            dt = t1 - tprev
            sdt = sqrt(dt)
            @inbounds @simd for p in 1:n
                prev = g == 1 ? log(m.spot) : L[p, g-1]
                L[p, g] = prev + (m.r - m.sigma^2 / 2) * dt + m.sigma * sdt * Z[p, g, 1]
            end
            tprev = t1
        else
            @inbounds for p in 1:n
                L[p, g] = g == 1 ? log(m.spot) : L[p, g-1]
            end
        end
    end
    return sc
end

# Exact transition for Ho-Lee with the stock correlated to the short rate. Uses the three normals per step.
function generate!(m::HoLeeEquity, sc::Scenarios, Z::Array{Float64,3}, ds::AbstractVector{<:Real})
    n, ng = size(sc.logS)
    PLib.runGaussian!(reshape(sc.logS, n, ng, 1), sc.aux.W, sc.aux.IW, holeeModel(m), Float64.(ds), Z)
    return sc
end

# ---- model: stage 2 services, discounting ----

# Conditional discount factor P(t,T)/B(t) of Ho-Lee given the state (t, W(t), ∫W) at t. Broadcasts over vectors.
discountFactor(m::HoLeeEquity, t::Real, W, intW, T::Real) = PLib.dfTo(holeeModel(m), t, W, intW, T)

# P(t,T)/B(t) for the paths `rows` on date g (time t), written into out. Flat rate: B(t) = exp(rt), P/B = exp(-rT).
function discountToZero!(out::AbstractVector, m::FlatRateEquity, sc::Scenarios, rows, g::Integer, t::Real, T::Real)
    fill!(out, exp(-m.r * T))
    return out
end

function discountToZero!(out::AbstractVector, m::HoLeeEquity, sc::Scenarios, rows, g::Integer, t::Real, T::Real)
    out .= PLib.dfTo(holeeModel(m), t, view(sc.aux.W, rows, g), view(sc.aux.IW, rows, g), T)
    return out
end

# ---- script language ----

abstract type Event end

struct Observe{F} <: Event
    date::Float64
    f::F                 # (vars, S) -> vars, vectors over the block
end

struct Pay{F} <: Event
    date::Float64        # knowledge date, the event date on the timeline
    payDate::Float64     # cash is paid here, may be after `date`
    f::F                 # (vars, S) -> amount, known at `date`
    function Pay(date::Real, payDate::Real, f::F) where {F}
        payDate >= date || throw(ArgumentError("payment date $payDate before event date $date"))
        return new{F}(Float64(date), Float64(payDate), f)
    end
end

struct Script
    init::NamedTuple
    events::Vector{Event}                        # stable-sorted by date
    groups::Vector{Tuple{Float64,Vector{Event}}} # events grouped by date, the simulation timeline
end

function Script(init::NamedTuple, events::AbstractVector{<:Event})
    sorted = sort(collect(Event, events), by=e -> e.date)
    groups = Tuple{Float64,Vector{Event}}[]
    for e in sorted
        if !isempty(groups) && groups[end][1] == e.date
            push!(groups[end][2], e)
        else
            push!(groups, (e.date, Event[e]))
        end
    end
    return Script(init, sorted, groups)
end

# Timeline of the script: the distinct event dates, in order. Pay dates are not steps.
groupDates(script::Script) = [g[1] for g in script.groups]

# Payments visitor: knowledge date and pay date of each payment, for xVA or life-cycle processing.
payments(script::Script) = [(e.date, e.payDate) for e in script.events if e isa Pay]

# ---- stage 2: evaluation over a block of paths ----

# Preallocated per-thread workspace: normals, scenarios for a chunk, and the buffers of one block.
struct Workspace{A<:Scenarios}
    Z::Array{Float64,3}
    sc::A
    S::Vector{Float64}
    df::Vector{Float64}
    pv::Vector{Float64}
end

function Workspace(model::MCModel, ng::Integer, blockSize::Integer)
    return Workspace(zeros(CHUNK, ng, 3), allocScenarios(model, CHUNK, ng), zeros(blockSize), zeros(blockSize), zeros(blockSize))
end

# Discounted payoffs of the paths `rows` of the chunk held in the workspace, written into out.
function evaluateBlock!(out::AbstractVector{Float64}, script::Script, model::MCModel, ws::Workspace, rows::UnitRange{Int})
    m = length(rows)
    S = view(ws.S, 1:m)
    df = view(ws.df, 1:m)
    pv = view(ws.pv, 1:m)
    fill!(pv, 0.0)
    vars = map(x -> fill(x, m), script.init)
    sc = ws.sc
    for (g, (date, evs)) in enumerate(script.groups)
        S .= exp.(view(sc.logS, rows, g))
        for ev in evs
            if ev isa Observe
                vars = ev.f(vars, S)
            else
                amount = ev.f(vars, S)
                discountToZero!(df, model, sc, rows, g, date, ev.payDate)
                @. pv += amount * df
            end
        end
    end
    copyto!(out, pv)
    return out
end

# ---- driver ----

# Random streams are keyed on chunks of CHUNK paths, so the result does not depend on the evaluation block size
# or the number of threads. Every chunk is generated in full (padding the last one) so the paths of a chunk never change.
const CHUNK = 1024

# Discounted payoff of each path. Each thread owns one workspace and generates chunks in turn.
function simulate(script::Script, model::MCModel, nPaths::Integer; seed::Integer=1234, blockSize::Integer=256)
    ds = groupDates(script)
    ng = length(ds)
    nChunks = cld(nPaths, CHUNK)
    nWorkers = min(Threads.nthreads(), nChunks)
    pvs = Vector{Float64}(undef, nPaths)
    Threads.@threads :static for w in 1:nWorkers
        ws = Workspace(model, ng, blockSize)
        for c in w:nWorkers:nChunks
            first = (c - 1) * CHUNK + 1
            last = min(c * CHUNK, nPaths)
            rng = Xoshiro(seed + 1_000_003 * c)
            randn!(rng, ws.Z)                        # stage 1: normals, then scenarios
            generate!(model, ws.sc, ws.Z, ds)
            for b0 in 1:blockSize:(last-first+1)     # stage 2: payoffs, block by block
                rows = b0:min(b0 + blockSize - 1, last - first + 1)
                evaluateBlock!(view(pvs, first+rows.start-1:first+rows.stop-1), script, model, ws, rows)
            end
        end
    end
    return pvs
end

function price(script::Script, model::MCModel, nPaths::Integer; seed::Integer=1234, blockSize::Integer=256)
    pvs = simulate(script, model, nPaths; seed=seed, blockSize=blockSize)
    return mean(pvs), std(pvs) / sqrt(nPaths)
end

# ---- products written in the script language, each event is a vector operation ----

function vanilla(; strike::Real, T::Real, payDelay::Real=0.0, isCall::Bool=true)
    f = isCall ? ((v, S) -> max.(S .- strike, 0.0)) : ((v, S) -> max.(strike .- S, 0.0))
    return Script((;), [Pay(T, T + payDelay, f)])
end

# Autocall: notional, coupon paid at the autocall date when S >= barrier * S0, notional at maturity if never called.
function autocall(; obsTimes::AbstractVector{<:Real}, coupon::Real, barrier::Real)
    T = obsTimes[end]
    isKO(v, S) = .!v.ko .& (S .>= barrier .* v.S0)
    events = Event[Pay(0.0, 0.0, (v, S) -> -1.0), Observe(0.0, (v, S) -> merge(v, (S0=copy(S),)))]
    for t in obsTimes[1:end-1]
        push!(events, Pay(t, t, (v, S) -> coupon .* isKO(v, S)))
        push!(events, Observe(t, (v, S) -> merge(v, (ko=v.ko .| isKO(v, S),))))
    end
    push!(events, Pay(T, T, (v, S) -> ifelse.(v.ko, 0.0, 1.0)))
    return Script((S0=0.0, ko=false), events)
end

# Accumulator, Version A: shares accrue on each grid date while not knocked out, the knock-out settles after `lag`,
# and the accumulated shares settle every `payEvery` grid dates while not knocked out.
function accumulator(; times::AbstractVector{<:Real}, strike::Real, barrier::Real,
    lag::Real=0.0, payEvery::Integer=1)
    events = Event[]
    for (i, t) in enumerate(times)
        push!(events, Observe(t, (v, S) -> merge(v, (Q=v.Q .+ ifelse.(v.ko, 0.0, ifelse.(S .> strike, 1200.0, 600.0)),))))
        push!(events, Pay(t, t + lag, (v, S) -> ifelse.(.!v.ko .& (S .>= barrier), v.Q .* (S .- strike), 0.0)))
        push!(events, Observe(t, (v, S) -> merge(v, (ko=v.ko .| (S .>= barrier),))))
        if i % payEvery == 0
            push!(events, Pay(t, t, (v, S) -> ifelse.(v.ko, 0.0, v.Q .* (S .- strike))))
            push!(events, Observe(t, (v, S) -> merge(v, (Q=ifelse.(v.ko, v.Q, 0.0),))))
        end
    end
    return Script((Q=0.0, ko=false), events)
end

# Arithmetic cliquet: period returns capped and floored locally, summed, then capped and floored globally.
function cliquet(; obsTimes::AbstractVector{<:Real}, localCap::Real, localFloor::Real,
    cap::Real, floor::Real, strike::Real, notional::Real=1.0)
    T = obsTimes[end]
    local_(r) = clamp.(r, localFloor, localCap)
    events = Event[Observe(0.0, (v, S) -> merge(v, (Sprev=copy(S),)))]
    for t in obsTimes
        push!(events, Observe(t, (v, S) -> merge(v, (total=v.total .+ local_(S ./ v.Sprev .- 1),))))
        push!(events, Observe(t, (v, S) -> merge(v, (Sprev=copy(S),))))
    end
    push!(events, Pay(T, T, (v, S) -> notional .* max.(min.(v.total, cap) .- strike, floor)))
    return Script((Sprev=0.0, total=0.0), events)
end

# Discretely sampled arithmetic Asian: average of the fixings on obsTimes, paid at the last one.
function asian(; obsTimes::AbstractVector{<:Real}, strike::Real, isCall::Bool=true)
    T = obsTimes[end]
    n = length(obsTimes)
    events = Event[]
    for t in obsTimes
        push!(events, Observe(t, (v, S) -> merge(v, (sum=v.sum .+ S,))))
    end
    payoff = isCall ? ((v, S) -> max.(v.sum ./ n .- strike, 0.0)) : ((v, S) -> max.(strike .- v.sum ./ n, 0.0))
    push!(events, Pay(T, T, payoff))
    return Script((sum=0.0,), events)
end

end # module
