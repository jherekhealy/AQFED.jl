# Ho-Lee outputs of the three engines on the same normals: mcdsl (generate!), step_dsl (scenario, price) and the
# payoff library (fillPaths!). The merged code must reproduce these numbers.
using Random
include(joinpath(@__DIR__, "mcdsl.jl"))
include(joinpath(@__DIR__, "step_dsl.jl"))
import AQFED.Random as _R
ds = [0.25, 0.5, 1.0]
n = 50
Z = randn(Xoshiro(1), n, length(ds), 3)
m = MCDSL.HoLeeEquity(100.0, 0.2, 0.6, 0.03, 0.01)
sc = MCDSL.allocScenarios(m, n, length(ds))
MCDSL.generate!(m, sc, Z, ds)
println("mcdsl   logS ", sum(sc.logS), "  W ", sum(sc.aux.W), "  IW ", sum(sc.aux.IW))
sm = StepDSL.HoLee(100.0, 0.2, 0.6, 0.03, 0.01)
lS, W, IW = StepDSL.scenario(sm, ds, Z, 7)
println("stepdsl path7 logS ", sum(lS), "  W ", sum(W), "  IW ", sum(IW))
ac = StepDSL.autocall(obs=[0.25, 0.5, 1.0], coupon=0.02, barrier=1.0)
mu, se, _ = StepDSL.price(StepDSL.Digital(), ac, sm, 4000)
println("stepdsl autocall mean ", mu)
