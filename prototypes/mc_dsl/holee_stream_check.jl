# Ho-Lee source (PL.HoLee, a Model with a stochastic rate): streaming engine against the block engine, path by path.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
hol = PL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
ac = PL.autocall(obs=[0.25, 0.5, 0.75, 1.0], coupon=0.02, barrier=1.0)
zcb = PL.Product(state=(z=0.0,), rules=[PL.on(1.0) do st, m
    PL.pay(m.payDate, 1.0)
end])
n = 40_000
for (name, prod) in (("autocall", ac), ("zero-coupon bond", zcb)), qmc in (false, true)
    mu0, _, p0 = PL.price(PL.Digital(), prod, hol, n; qmc=qmc, threaded=false)
    mu1, _, p1 = PL.priceStream(PL.Digital(), prod, hol, n; qmc=qmc, block=2048, nProducers=3, nConsumers=4)
    println(rpad("$name qmc=$qmc", 26), "max |diff| per path ", maximum(abs.(p0 .- p1)), "   mean ", round(mu1, digits=5))
end
