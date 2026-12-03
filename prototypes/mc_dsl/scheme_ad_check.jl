# Pathwise ForwardDiff gradients of the cliquet book against central finite differences, per variance scheme.
# Parameters: σ = 1, κ = 3, θ = 0.04, Feller violated (σ^2 > 4κθ).
include(joinpath(@__DIR__, "cliquet_calibration_dsl.jl"))
import AQFED.VolatilityModels as VM
import AQFED.TermStructure: HestonModel, ConstantRateCurve
import CharFuncPricing: HestonParams
using ForwardDiff

model = HestonModel(HestonParams(0.04, 3.0, 0.04, -0.7, 1.0), ConstantRateCurve(0.0), ConstantRateCurve(0.0))
specTimes = collect(range(1.0 / 12, 1.0, length=12))
payoff = MC.ListPayoff([MC.CliquetOption(cap, -1.0, 1e100, 0.0, 0.0, MC.PeriodicCashFlow(specTimes, 1.0, 1, 0.0), 0.0)
                        for cap in [0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04]])

function schemeADCheck(methods; n=2^16, x=[1.0, -0.7, 3.0], hs=[0.02, 0.02, 0.2], seed=42)
    for method in methods
        config = MC.GridConfig(model, specTimes, 1.0 / 52, method, mindt=0.5 / 365, tstop=1.0)
        f = x -> sum(dslCliquetPricer(VM.build_params(model, (σ=x[1], ρ=x[2], κ=x[3])), 1.0, payoff, n, config, 0; seed=seed)[1])
        g = ForwardDiff.gradient(f, x)
        fd = map(1:3) do i
            e = zeros(3); e[i] = hs[i]
            (f(x .+ e) - f(x .- e)) / (2hs[i])
        end
        println(rpad(string(typeof(method).name.name), 15), " AD (σ, ρ, κ) ", round.(g, digits=4), "   FD ", round.(fd, digits=4))
    end
end
