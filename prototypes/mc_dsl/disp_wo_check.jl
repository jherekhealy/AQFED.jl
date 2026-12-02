include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using .PayoffLib
n = 200_000
S0 = [100.0, 90.0, 110.0]
vols = [0.2, 0.25, 0.3]
C = [1.0 0.0 0.0 0.0; 0.0 1.0 0.5 0.3; 0.0 0.5 1.0 0.4; 0.0 0.3 0.4 1.0]
m3r = PL.assetModel(S0, vols, 0.0, 0.0, C)              # zero rates: exact expectations
m1r = PL.HoLee(100.0, 0.2, 0.0, 0.0, 0.0)
mL3 = PL.assetModel(S0, vols, 0.03, 0.01, C)
obs = collect(range(0.25, stop=1.0, step=0.25))
# 1. Dispersion with one asset is zero exactly
d1 = PL.price(PL.Digital(), PL.dispersionCall(obs=obs, n=1, K=0.0), m1r, 10_000; threaded=false)
println("dispersion, one asset: ", d1[1], "  (exact 0)")
# 2. Dispersion with K=0 is the expected DISP, positive; with K=0.24 smaller
d0 = PL.price(PL.Digital(), PL.dispersionCall(obs=obs, n=3, K=0.0), m3r, n; threaded=false)
d24 = PL.price(PL.Digital(), PL.dispersionCall(obs=obs, n=3, K=0.24), m3r, n; threaded=false)
println("dispersion E[DISP]: ", round(d0[1], digits=5), " +- ", round(d0[2], digits=5), "   with K=24%: ", round(d24[1], digits=5))
# 3. Worst-of autocall, one asset, never called, no coupon, protection very high: pays the forward, exact 1
w1 = PL.price(PL.Digital(), PL.worstOfAutocall(obs=obs, n=1, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m1r, n; threaded=false)
println("worst-of, one asset, no protection: ", round(w1[1], digits=5), " +- ", round(w1[2], digits=5), "  (exact 1)")
# 4. Full capital protection (protection 0, no coupon, no call): exact 1 at zero rates
w0 = PL.price(PL.Digital(), PL.worstOfAutocall(obs=obs, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=0.0), m3r, n; threaded=false)
println("worst-of, full protection: ", round(w0[1], digits=6), "  (exact 1)")
# 5. Worst-of three assets, no protection, no call: E[min_i S_i/S_i0] below 1 and above 0
w3 = PL.price(PL.Digital(), PL.worstOfAutocall(obs=obs, n=3, barrier=1e9, couponBarrier=1e9, coupon=0.0, protection=1e9), m3r, n; threaded=false)
println("worst-of three, E[worst]: ", round(w3[1], digits=5), " +- ", round(w3[2], digits=5), "  (between 0 and 1)")
# 6. Block against scalar reference
for (name, p, mm) in [("dispersion", PL.dispersionCall(obs=obs, n=3, K=0.24), mL3),
                      ("worst-of", PL.worstOfAutocall(obs=obs, n=3, barrier=1.0, couponBarrier=0.9, coupon=0.05, protection=0.6), mL3)]
    x = PL.price(PL.Logistic(0.5), p, mm, 2000; threaded=false)
    y = PL.priceScalar(PL.Logistic(0.5), p, mm, 2000)
    println(rpad(name, 12), "block vs scalar max diff ", maximum(abs.(x[3] .- y[3])))
end
