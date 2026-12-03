# The forward listings of the book's exotics chapter (Autocall, Accumulator, Altiplano, cliquet), as printed, against
# the library products on the same paths.
module PayoffBookListingsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
using AQFED.PathLib: Product, on, set, pay, terminate, above, anyBelow

autocall = let
start_date, autocall_dates, maturity_date = 0.0, [1.0, 2.0, 3.0, 4.0, 5.0], 5.0
K, C = 1.0, [1.0575, 1.115, 1.1725, 1.23, 1.2875]
autocall = Product(rules=[
    on(start_date) do st, m
        pay(m.payDate, -1.0)
    end,
    on(autocall_dates; lag=2/365) do st, m
        called = above(m, m.perf, K)
        pay(m.payDate, C[m.k] * called), terminate(called)
    end,
    on(maturity_date) do st, m
        pay(m.payDate, 1.0)
    end])
end
accumulator = let
K, B = 100.0, 110.0
global accrual_dates = collect(1:52) ./ 52
knockout_dates = accrual_dates
global payment_dates = collect(1:12) ./ 12
accumulator = Product(state=(Q=0.0,), rules=[
    on(accrual_dates) do st, m
        set(Q = st.Q + 600 + 600 * above(m, m.S, K))
    end,
    on(knockout_dates) do st, m
        out = above(m, m.S, B)
        pay(m.payDate, out * st.Q * (m.S - K)), terminate(out)
    end,
    on(payment_dates) do st, m
        set(Q = 0.0), pay(m.payDate, st.Q * (m.S - K))
    end])
end
# ---- listing: altiplano
L, Y = 0.8, 0.05
observation_dates, payment_dates2 = collect(1:12) ./ 12, [0.5, 1.0]
altiplano = Product(state=(ko=0.0,), rules=[
    on(observation_dates) do st, m
        set(ko = max(st.ko, anyBelow(m, m.perfs, L)))
    end,
    on(payment_dates2) do st, m
        set(ko = 0.0), pay(m.payDate, Y * (1 - st.ko))
    end])
# ---- listing: cliquet
N, Kc, R_local_cap, R_local_floor, R_cap, R_floor = 1.0, 0.0, 0.05, -0.05, 0.4, 0.0
obs_c = collect(1:12) ./ 12
cliquet = Product(state=(S_prev=m -> m.S0, total=0.0), rules=[
    on(obs_c) do st, m
        r = m.S / st.S_prev - 1
        local_return = clamp(r, R_local_floor, R_local_cap)
        set(S_prev = m.S, total = st.total + local_return)
    end,
    on(obs_c[end]) do st, m
        total = min(st.total, R_cap)
        pay(m.payDate, N * max(total - Kc, R_floor))
    end])

# reference autocall of the termsheet: redemption C_k on the first date k with S >= S(0) (maturity included), paid
# two days later, else 100% at maturity, -100% at the start
refAutocall = Product(state=(alive=1.0,), rules=[
    on(0.0) do st, m
        pay(m.payDate, -1.0)
    end,
    on(1.0; lag=2/365) do st, m
        c = st.alive * above(m, m.perf, 1.0); set(alive = st.alive - c), pay(m.payDate, 1.0575 * c)
    end,
    on(2.0; lag=2/365) do st, m
        c = st.alive * above(m, m.perf, 1.0); set(alive = st.alive - c), pay(m.payDate, 1.115 * c)
    end,
    on(3.0; lag=2/365) do st, m
        c = st.alive * above(m, m.perf, 1.0); set(alive = st.alive - c), pay(m.payDate, 1.1725 * c)
    end,
    on(4.0; lag=2/365) do st, m
        c = st.alive * above(m, m.perf, 1.0); set(alive = st.alive - c), pay(m.payDate, 1.23 * c)
    end,
    on(5.0; lag=2/365) do st, m
        c = st.alive * above(m, m.perf, 1.0); set(alive = st.alive - c), pay(m.payDate, 1.2875 * c)
    end,
    on(5.0) do st, m
        pay(m.payDate, st.alive)
    end])
lib = [refAutocall,
    NL.accumulator(times=accrual_dates, periodic=payment_dates, strike=100.0, barrier=110.0, lag=0.0),
    NL.altiplano(obs=observation_dates, payDates=[0.5, 1.0], n=3, L=0.8, Y=0.05, T=1.0),
    NL.cliquet(obs=obs_c, localCap=0.05, localFloor=-0.05, cap=0.4, floor=0.0, strike=0.0)]
mine = [autocall, accumulator, altiplano, cliquet]
@testset "Book listings equal the library products path by path" begin
for (name, a, b, nAssets) in zip(("autocall", "accumulator", "altiplano", "cliquet"), mine, lib, (1, 1, 3, 1))
    NL.validate(a, fill(100.0, nAssets))
    bk = Book([a, b])
    corr = [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0][1:nAssets, 1:nAssets]
    g = MC.blackPathGen(fill(100.0, nAssets), fill(0.25, nAssets), 0.03, zeros(nAssets), corr, bk.ds)
    n = 2^14
    buf = newBlock(g, length(bk.ds), n)
    fillBook!(buf, g, bk.ds, 0, n, n; seed=7, qmc=true)
    pa = NL.evalAny(PL.Digital(), bk.prods[1], bk.entries[1], g, buf, n)
    pb = NL.evalAny(PL.Digital(), bk.prods[2], bk.entries[2], g, buf, n)
    println(rpad(name, 12), " listing ", round(sum(pa) / n, digits=6), "  library ", round(sum(pb) / n, digits=6),
        "  max path diff ", maximum(abs.(pa .- pb)))
    @test maximum(abs.(pa .- pb)) == 0
end
end
end # module
