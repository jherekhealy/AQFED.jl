# Scrambled Sobol (with bridge) for any product: the block engine and the scalar engine agree on the same points,
# and the replicate spread of the price over seeds (scrambles) against pseudo-random numbers.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics

model = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.0, [1.0 0.0 0.0; 0.0 1.0 0.5; 0.0 0.5 1.0])
obs = collect(0.25:0.25:1.0)
products = [
    "European basket call" => PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0),
    "Asian (strike)" => PL.asian(obs=obs, strike=100.0),
    "Asian (performance)" => PL.asian(obs=obs, strike=1.0, kind=:performance),
    "Rainbow best" => PL.rainbow(T=1.0, strike=1.0, kind=:best),
    "Cliquet" => PL.cliquet(obs=obs, localCap=0.05, localFloor=-0.05, cap=0.2, floor=0.0, strike=0.0),
    "Autocall" => PL.autocall(obs=obs, coupon=0.05, barrier=1.0),
]
R, nPaths = 10, 8_192
for (name, prod) in products
    mb, _, pvsB = PL.price(PL.Digital(), prod, model, nPaths; seed=1, qmc=true)
    ms, _, pvsS = PL.priceScalar(PL.Digital(), prod, model, nPaths; seed=1, qmc=true)
    agree = maximum(abs.(pvsB .- pvsS))
    pseudo = [PL.price(PL.Digital(), prod, model, nPaths; seed=s)[1] for s in 1:R]
    sob = [PL.price(PL.Digital(), prod, model, nPaths; seed=s, qmc=true)[1] for s in 1:R]
    println(rpad(name, 22), "block vs scalar (Sobol) ", round(agree, sigdigits=2),
        "   pseudo ", round(mean(pseudo), digits=4), " std ", round(std(pseudo), digits=4),
        "   Sobol+bridge ", round(mean(sob), digits=4), " std ", round(std(sob), digits=4))
end
