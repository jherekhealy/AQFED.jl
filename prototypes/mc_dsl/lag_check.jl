include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
# zero-coupon paying 1 at T = t + lag, decided at t. Under Ho-Lee with flat r0 the exact value is P(0,T)
m = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
function zcb(t, lag)
    PL.Product(state=(;), rules=[PL.on(t; lag=lag) do st, mk
        PL.pay(mk.payDate, 1.0)
    end])
end
for (t, lag) in [(1 / 12, 0.5), (0.5, 2.0)]
    mu, se, _ = PL.price(PL.Digital(), zcb(t, lag), m, 200_000)
    T = t + lag
    exact = exp(-0.03 * T - 0.01^2 * T^3 / 6)
    println("decided ", t, " paid ", T, "  MC ", round(mu, digits=6), " ± ", round(se, digits=6), "  exact P(0,T) ", round(exact, digits=6))
end
