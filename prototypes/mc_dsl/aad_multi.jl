include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Enzyme, ForwardDiff, Statistics

# two assets; inputs: spot1, spot2, vol1, vol2, rate, rate vol, rho12, rho1r, rho2r
struct Pricer{P,C}
    prod::P
    cfg::C
    n::Int
end
function (pr::Pricer)(θ)
    corr = [1.0 θ[7] θ[8]; θ[7] 1.0 θ[9]; θ[8] θ[9] 1.0]
    m = PL.assetModel([θ[1], θ[2]], [θ[3], θ[4]], θ[5], θ[6], corr)
    PL.price(pr.cfg, pr.prod, m, pr.n)[1]
end
θ0 = [100.0, 50.0, 0.2, 0.3, 0.03, 0.01, 0.4, 0.2, 0.1]
obs = collect(range(1 / 12, stop=1.0, step=1 / 12))
prod = PL.rainbow(T=1.0, strike=1.0, kind=:best)
pr = Pricer(prod, PL.Logistic(0.5), 2000)
gf = ForwardDiff.gradient(pr, θ0)
dθ = zeros(length(θ0))
Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ))
gb = map(eachindex(θ0)) do i
    h = 1e-5 * max(1, abs(θ0[i])); up = copy(θ0); dn = copy(θ0); up[i] += h; dn[i] -= h
    (pr(up) - pr(dn)) / (2h)
end
println("rainbow  max|Enzyme-FD| = ", maximum(abs.(dθ .- gf)), "  max|FD-bump| = ", maximum(abs.(gf .- gb)))
println("rainbow  gradient ", round.(gf, sigdigits=4))
# basket call on two assets
bask = PL.basketCall(T=1.0, weights=[0.5, 0.5], strike=75.0)
pr2 = Pricer(bask, PL.Logistic(0.5), 2000)
gf2 = ForwardDiff.gradient(pr2, θ0)
dθ2 = zeros(length(θ0))
Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(pr2), Enzyme.Active, Enzyme.Duplicated(copy(θ0), dθ2))
println("basket   max|Enzyme-FD| = ", maximum(abs.(dθ2 .- gf2)))
