# Pseudo-random, Sobol and Sobol with a Brownian bridge for the Bermudan basket put: the spread of the price over
# replicates (different seeds, hence different scrambles) at equal path counts.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Statistics

model = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.0, [1.0 0.0 0.0; 0.0 1.0 0.5; 0.0 0.5 1.0])
exDates = [0.25, 0.5, 0.75, 1.0]
bd = PL.bermudanBasket(exDates=exDates, weights=[0.5, 0.5], strike=95.0, isCall=false)
R = 20
for nPaths in (4_096, 16_384)
    for (name, kw) in (("pseudo", (qmc=false,)), ("Sobol", (qmc=true, bridge=false)), ("Sobol+bridge", (qmc=true, bridge=true)))
        prices = [PL.priceBermudan(bd, model, nPaths; seed=s, kw...)[1] for s in 1:R]
        println(rpad(name, 14), "n=", nPaths, "  mean ", round(mean(prices), digits=4),
            "  replicate std ", round(std(prices), digits=4))
    end
end
