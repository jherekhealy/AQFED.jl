include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Enzyme, ForwardDiff, BenchmarkTools
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
struct Pricer{P}; prod::P; n::Int; end
(pr::Pricer)(θ) = PL.price(PL.Logistic(0.5), pr.prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), pr.n; threaded=false)[1]
θ0 = [100.0, 0.2, 0.6, 0.03, 0.01]
n = 16_384
pr = Pricer(prod, n)
pr(θ0)
gF = ForwardDiff.gradient(pr, θ0)
dθ = zeros(5)
f() = (fill!(dθ, 0); Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ)); dθ)
f()
println("Enzyme vs ForwardDiff max diff: ", maximum(abs.(f() .- gF)))
tp = @belapsed $pr($θ0) samples=3 evals=1
tF = @belapsed ForwardDiff.gradient($pr, $θ0) samples=2 evals=1
tE = @belapsed $f() samples=2 evals=1
println("per path (ns):  price ", round(1e9 * tp / n), "  ForwardDiff ", round(1e9 * tF / n), "  Enzyme reverse ", round(1e9 * tE / n))
println("ratios: ForwardDiff/price ", round(tF / tp, digits=1), "  Enzyme/price ", round(tE / tp, digits=1))
