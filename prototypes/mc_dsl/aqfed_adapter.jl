# Adapter: AQFED's constant-vol Black model drives the DSL's scenarios and discounting.
# The DSL keeps its own normals and payoff rules. AQFED supplies the forward and the discount factor.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
import AQFED
using Statistics

const TS = AQFED.TermStructure

struct AQFEDBlock <: PL.MCModel
    spots::Vector{Float64}
    model::TS.ConstantBlackModel
end

# Log spot at each date: log of the AQFED forward plus the Brownian term with variance-preserving drift.
# Uses normal index 3, the same one the Ho-Lee model uses for the asset when rho = 0 and sigmaR = 0.
function PL.scenario(m::AQFEDBlock, ds::AbstractVector{Float64}, Z::Array{Float64,3}, p::Int)
    ng = length(ds)
    logS = Vector{Vector{Float64}}(undef, ng)
    W = zeros(ng)
    IW = zeros(ng)
    vol = m.model.vol
    Wc = 0.0
    tp = 0.0
    for g in 1:ng
        t = ds[g]
        if t > tp
            Wc += sqrt(t - tp) * Z[p, g, 3]
            tp = t
        end
        logS[g] = [log(TS.forward(m.model, m.spots[1], t)) + vol * Wc - vol^2 * t / 2]
        W[g] = Wc
    end
    return logS, W, IW
end

# Flat rate: P(t,T)/B(t) = P(0,T)
PL.dfTo(m::AQFEDBlock, t::Real, W, IW, T::Real) = TS.discountFactor(m.model, T)

# ---- check ----
bs = TS.ConstantBlackModel(0.2, 0.03, 0.0)
adapter = AQFEDBlock([100.0], bs)
hol = PL.HoLee(100.0, 0.2, 0.0, 0.03, 0.0)

# 1. Vanilla call against AQFED's Black formula
K = 100.0
F = TS.forward(bs, 100.0, 1.0)
exact = TS.discountFactor(bs, 1.0) * AQFED.Black.black(F, K, 0.2, 1.0, 1)
mu, se, _ = PL.priceScalar(PL.Digital(), PL.basketCall(T=1.0, weights=[1.0], strike=K), adapter, 200_000)
println("vanilla call  MC ", round(mu, digits=4), " ± ", round(se, digits=4), "  AQFED Black ", round(exact, digits=4),
    "  within 4 se: ", abs(mu - exact) < 4se)

# 2. Autocall: the adapter and the Ho-Lee model with zero rate vol and no correlation use the same normals
obs = collect(range(1 / 12, stop=2.0, step=1 / 12))
prod = PL.autocall(obs=obs, coupon=0.05, barrier=1.0)
_, _, pvA = PL.priceScalar(PL.Digital(), prod, adapter, 20_000)
_, _, pvH = PL.priceScalar(PL.Digital(), prod, hol, 20_000)
println("autocall adapter vs Ho-Lee (sigmaR=0, rho=0), max diff: ", maximum(abs.(pvA .- pvH)))
