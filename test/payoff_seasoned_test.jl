# Seasoned products (PathLib.seasoned): pricing after the start date, from the fixings of the past dates.
module PayoffSeasonedTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
using AQFED.PathLib: Product, on, set, pay, terminate, above, bermudan, exercise, seasoned

const r = 0.03
gen(spot, ds) = MC.blackPathGen([spot], [0.25], r, [0.0], ones(1, 1), ds)
# path values of products on one block of the same paths (one book, so the products share the grid)
function pathValues(prods, spot; n=2^13)
    bk = Book(prods)
    g = gen(spot, bk.ds)
    buf = newBlock(g, length(bk.ds), n)
    fillBook!(buf, g, bk.ds, 0, n, n; seed=7, qmc=true)
    return [NL.evalAny(PL.Digital(), bk.prods[k], bk.entries[k], g, buf, n) for k in eachindex(prods)]
end

# the autocall of the book: redemption C[k] on the k-th date if S >= K S(0), paid two days later, else 100% at maturity
const lag = 2 / 365
const C = [1.0575, 1.115, 1.1725, 1.23, 1.2875]
autocall(K=1.0) = Product(rules=[
    on(0.0) do st, m
        pay(m.payDate, -1.0)
    end,
    on([1.0, 2.0, 3.0, 4.0, 5.0]; lag=lag) do st, m
        called = above(m, m.perf, K)
        pay(m.payDate, C[m.k] * called), terminate(called)
    end,
    on(5.0) do st, m
        pay(m.payDate, 1.0)
    end])

@testset "Seasoned products" begin
    # at the start, with S(0) the spot, the seasoned product is the product
    a, b = pathValues([autocall(), seasoned(autocall(), 0.0, Dict(0.0 => 100.0))], 100.0)
    @test maximum(abs.(a .+ 1 .- b)) < 1e-14          # the -100% of the start date is paid, so not in the seasoned value
    # called on the first date, valued between the observation and the payment: the redemption only, discounted
    τ = 1.0 + 1 / 365
    v = pathValues([seasoned(autocall(), τ, Dict(0.0 => 100.0, 1.0 => 104.0))], 99.0)[1]
    @test maximum(abs.(v .- C[1] * exp(-r * (1.0 + lag - τ)))) < 1e-14
    @test all(iszero, pathValues([seasoned(autocall(), 1.5, Dict(0.0 => 100.0, 1.0 => 104.0))], 99.0)[1])
    # not called, valued at 1.5 from a spot of 95: the remaining autocall written by hand on the simulation clock,
    # with the barrier at S(0) = 100 and the redemption prices of dates 2 to 5
    τ = 1.5
    hand = Product(rules=[
        on([2.0, 3.0, 4.0, 5.0] .- τ; lag=lag) do st, m
            called = above(m, m.S / 100.0, 1.0)
            pay(m.payDate, C[m.k+1] * called), terminate(called)
        end,
        on(5.0 - τ) do st, m
            pay(m.payDate, 1.0)
        end])
    a, b = pathValues([seasoned(autocall(), τ, Dict(0.0 => 100.0, 1.0 => 97.0)), hand], 95.0)
    println("autocall seasoned at 1.5: ", sum(a) / length(a), "  by hand ", sum(b) / length(b))
    @test maximum(abs.(a .- b)) < 1e-14
    # cliquet: the past returns are in the state, the next return starts from the last fixing
    obs = collect(1:12) ./ 12
    cliquet = Product(state=(Sprev=m -> m.S0, total=0.0), rules=[
        on(obs) do st, m
            set(Sprev = m.S, total = st.total + clamp(m.S / st.Sprev - 1, -0.05, 0.05))
        end,
        on(obs[end]) do st, m
            pay(m.payDate, max(min(st.total, 0.4), 0.0))
        end])
    fix = Dict(0.0 => 100.0, (obs[1:6] .=> [103.0, 101.0, 108.0, 107.0, 99.0, 100.0])...)
    past = clamp.([103.0, 101.0, 108.0, 107.0, 99.0, 100.0] ./ [100.0, 103.0, 101.0, 108.0, 107.0, 99.0] .- 1, -0.05, 0.05)
    τ = 0.5
    handC = Product(state=(Sprev=100.0, total=sum(past)), rules=[
        on(obs[7:end] .- τ) do st, m
            set(Sprev = m.S, total = st.total + clamp(m.S / st.Sprev - 1, -0.05, 0.05))
        end,
        on(obs[end] - τ) do st, m
            pay(m.payDate, max(min(st.total, 0.4), 0.0))
        end])
    a, b = pathValues([seasoned(cliquet, τ, fix), handC], 102.0)
    @test maximum(abs.(a .- b)) < 1e-14
    # the date at τ is past with a fixing, simulated (from today's spot) without
    a, b = pathValues([seasoned(cliquet, τ, delete!(copy(fix), 0.5)), handC], 100.0)
    @test maximum(abs.(a .- b)) < 1e-14
    # an accumulator knocked out in the past, settled after τ: the pending settlement only
    acc = Product(state=(Q=0.0,), rules=[
        on(obs; lag=0.25) do st, m
            Q = st.Q + 600 + 600 * above(m, m.S, 100.0)
            out = above(m, m.S, 110.0)
            set(Q = Q), pay(m.payDate, out * Q * (m.S - 100.0)), terminate(out)
        end])
    fixA = Dict(0.0 => 100.0, obs[1] => 105.0, obs[2] => 112.0)
    v = pathValues([seasoned(acc, 0.2, fixA)], 100.0)[1]
    @test maximum(abs.(v .- 2400 * 12 * exp(-r * (obs[2] + 0.25 - 0.2)))) < 1e-9
    # mistakes are reported
    @test_throws ErrorException seasoned(cliquet, τ, Dict(0.0 => 100.0, obs[1] => 103.0))
    @test_throws ErrorException seasoned(cliquet, τ, Dict(obs[1] => 103.0))
    # pathwise gradient through a seasoned product (the past is constant)
    sc = seasoned(cliquet, τ, fix)
    bk = Book([sc])
    _, g, se = bookGradient(θ -> gen(θ[1], bk.ds), [102.0], bk, 2^12; mode=:forward, cfg=PL.Logistic(0.005))
    bk2 = Book([handC])
    _, g2, _ = bookGradient(θ -> gen(θ[1], bk2.ds), [102.0], bk2, 2^12; mode=:forward, cfg=PL.Logistic(0.005))
    @test abs(g[1] - g2[1]) < 1e-12
    # Bermudan put on S / S(0): seasoned at 0.3 against the same put written on the simulation clock
    exD = [0.25, 0.5, 0.75, 1.0]
    put = bermudan(exercise=exercise(exD) do st, m
        x = m.perf
        max(1.0 - x, 0.0), (1.0, x, x^2)
    end)
    handP = bermudan(exercise=exercise(exD[2:end] .- 0.3) do st, m
        x = m.S / 100.0
        max(1.0 - x, 0.0), (1.0, x, x^2)
    end)
    a = NL.priceBermudan(PL.Digital(), seasoned(put, 0.3, Dict(0.0 => 100.0, 0.25 => 98.0)), gen(97.0, exD[2:end] .- 0.3),
        40_000; qmc=true)
    b = NL.priceBermudan(PL.Digital(), handP, gen(97.0, exD[2:end] .- 0.3), 40_000; qmc=true)
    println("Bermudan seasoned ", a, "  by hand ", b)
    @test abs(a[1] - b[1]) < 1e-12
end
end # module
