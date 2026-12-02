include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Enzyme, ForwardDiff
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
struct Pricer{P}; prod::P; n::Int; end
(pr::Pricer)(θ) = PL.price(PL.Logistic(0.5), pr.prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), pr.n)[1]
θ0 = [100.0, 0.2, 0.6, 0.03, 0.01]
n = 100_000
pr = Pricer(prod, n)
pr(θ0)
ForwardDiff.gradient(pr, θ0)
dθ = zeros(5)
Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ))
tp = @elapsed pr(θ0)
tf = @elapsed ForwardDiff.gradient(pr, θ0)
te = @elapsed begin
    fill!(dθ, 0)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ))
end
println("100k paths, autocall, 5 inputs (serial)")
println("  price only       ", round(tp, digits=2), " s")
println("  ForwardDiff      ", round(tf, digits=2), " s  (", round(tf / tp, digits=1), " x price)")
println("  Enzyme reverse   ", round(te, digits=2), " s  (", round(te / tp, digits=1), " x price)")
