include(joinpath(@__DIR__, "lv_basket.jl"))
n = 100_000
spots = [100.0, 90.0]; corr = [1.0 0.5; 0.5 1.0]
prod2 = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=95.0)
models = [flat(0.2, 0.03, 0.0, 100.0), flat(0.25, 0.03, 0.0, 90.0)]
ds, _ = PL.compileProduct(prod2)
mu0, se0, _ = lvPrice(prod2, models, spots, corr, n)
g = lvGen(models, spots, corr, ds)
mu1, se1, _ = PL.priceStream(PL.Digital(), prod2, g, n; block=4096)
println("LV basket: stored ", round(mu0, digits=4), " +- ", round(se0, digits=4), "   streamed ", round(mu1, digits=4), " +- ", round(se1, digits=4),
    "   within 4 se: ", abs(mu0 - mu1) < 4 * sqrt(se0^2 + se1^2))
