# Products written in the per-path grammar: a rule is plain Julia on the numbers of one path.
#   m.S, m.Ss      spot of asset 1, tuple of all spots on this date
#   m.S0, m.S0s    spot of asset 1, tuple of all spots at time 0 (no rule at time 0 is needed to record them)
#   st.x           state field: a number or a tuple
#   above(m, a, b) 1 if a >= b (digital, or smoothed for AD)
#   set(x = ...), pay(date, amount)  as before
# No dots, no @rule: tuples broadcast without allocating (m.Ss ./ m.S0s), and minimum, maximum, sum work on them.
include(joinpath(@__DIR__, "scalar_eval.jl"))
import .PayoffLib: Product, on, set, pay, above

module P2
import ..PayoffLib: Product, on, set, pay, above

autocall(; obs, coupon, barrier) = Product(state=(ko=0.0,), rules=[
    on(0.0) do st, m
        pay(m.payDate, -1.0)
    end,
    on(obs[1:end-1]) do st, m
        called = (1 - st.ko) * above(m, m.S, barrier * m.S0)
        set(ko = st.ko + called), pay(m.payDate, coupon * called)
    end,
    on(obs[end]) do st, m
        pay(m.payDate, 1 - st.ko)
    end])

# Product parameters are prepared outside the rule (here the weights as a tuple), so the rule only does path work.
function basketCall(; T, weights, strike)
    w = Tuple(Float64.(weights))
    Product(state=(;), rules=[
        on(T) do st, m
            pay(m.payDate, max(sum(w .* m.Ss) - strike, 0.0))
        end])
end

forward(; T, asset=1) = Product(state=(;), rules=[
    on(T) do st, m
        pay(m.payDate, m.Ss[asset])
    end])

function rainbow(; T, strike, kind=:best, n=2)
    pick = kind == :best ? maximum : minimum
    Product(state=(;), rules=[
        on(T) do st, m
            pay(m.payDate, max(pick(m.Ss ./ m.S0s) - strike, 0.0))
        end])
end

function worstOfAutocall(; obs, n, barrier, couponBarrier, coupon, protection=0.0, notional=1.0)
    Product(state=(ko=0.0,), rules=[
        on(obs[1:end-1]) do st, m
            worst = minimum(m.Ss ./ m.S0s)
            live = 1 - st.ko
            called = live * above(m, worst, barrier)
            couponPaid = live * above(m, worst, couponBarrier)
            set(ko = st.ko + called), pay(m.payDate, notional * (called + coupon * couponPaid))
        end,
        on(obs[end]) do st, m
            worst = minimum(m.Ss ./ m.S0s)
            live = 1 - st.ko
            protected = above(m, worst, protection)
            final = protected + (1 - protected) * worst
            pay(m.payDate, notional * live * (final + coupon * above(m, worst, couponBarrier)))
        end])
end

function altiplano(; obs, payDates, n, L, Y, T, notional=0.0)
    Product(state=(ko=0.0,), rules=[
        on(obs) do st, m
            breach = 1 - prod(1 .- above.(Ref(m), L .* m.S0s, m.Ss))      # 1 if any asset is at or below L S0
            set(ko = st.ko + (1 - st.ko) * breach)
        end,
        on(payDates) do st, m
            set(ko = 0.0), pay(m.payDate, Y * (1 - st.ko))
        end,
        on(T) do st, m
            pay(m.payDate, notional)
        end])
end

function basketBook()
    q = collect(3:3:24) ./ 12
    prods = Product[]
    for (bar, cb, c) in ((1.0, 0.8, 0.02), (1.0, 0.7, 0.025), (1.05, 0.8, 0.03), (0.95, 0.75, 0.02),
        (1.0, 0.6, 0.015), (1.1, 0.8, 0.035))
        push!(prods, worstOfAutocall(obs=q, n=3, barrier=bar, couponBarrier=cb, coupon=c, protection=0.7))
    end
    for K in (0.9, 1.0, 1.1), kind in (:best, :worst)
        push!(prods, rainbow(T=2.0, strike=K, kind=kind, n=3))
    end
    for K in (90.0, 100.0, 110.0)
        push!(prods, basketCall(T=2.0, weights=[1/3, 1/3, 1/3], strike=K))
        push!(prods, basketCall(T=1.0, weights=[0.5, 0.3, 0.2], strike=K))
    end
    for L in (0.7, 0.8)
        push!(prods, altiplano(obs=q, payDates=q[2:2:end], n=3, L=L, Y=0.05, T=2.0))
    end
    for i in 1:3
        push!(prods, forward(T=2.0, asset=i))
    end
    return prods
end
end
