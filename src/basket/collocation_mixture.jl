#Vanilla basket options with collocated marginals and a dependence beyond the Gaussian copula: the latent variables of
#the collocations S_i = g_i(X_i) are Gaussian given a volatility state m (a quadrature node or a sample, of weight π_m),
#    X_i = a_mi + b_mi Z_i,  Z ~ N(0, κ_m),
#a mixture of Gaussians, as the log-returns of a stochastic volatility model given the volatility paths (the shift a
#carries the leverage, the scale b the volatility level). Given m, S_i = g_i(a_mi + b_mi Z_i) is again a polynomial of a
#standard normal variable, and any pricer of polynomial marginals under a Gaussian copula applies; the price is the
#average over the states. g_i maps the latent law to the target marginal of the asset: g_i = p_i ∘ Φ⁻¹ ∘ H_i, where p_i is
#the normal collocation fitted to the smile and H_i the cumulative distribution of X_i, projected on polynomials.
export LatentMixture, MixtureCollocationBasketPricer, latentCollocation, latentMarginalPrice

"""
    LatentMixture(weights, shift, scale, correlation)

states m = 1..M of weights π_m (summing to one), shifts a (M × d), scales b (M × d) and correlation matrices κ_m of the
Gaussian part of the latent variables.
"""
struct LatentMixture
    weights::Vector{Float64}
    shift::Matrix{Float64}
    scale::Matrix{Float64}
    correlation::Vector{Matrix{Float64}}
end

"pricer averaging the inner pricer (of polynomial marginals under a Gaussian copula) over the states of a LatentMixture"
struct MixtureCollocationBasketPricer{P<:BasketPricer} <: BasketPricer
    inner::P
end
MixtureCollocationBasketPricer() = MixtureCollocationBasketPricer(CollocationMomentBasketPricer())

"g(a + b z) as a polynomial of z"
nodeMarginal(g, a, b) = Polynomials.Polynomial(marginalCoefficients(g))(Polynomials.Polynomial([a, b]))

"cumulative distribution of the latent variable of asset i"
latentCDF(mix::LatentMixture, i, x) = sum(mix.weights[m] * normcdf((x - mix.shift[m, i]) / mix.scale[m, i]) for m in eachindex(mix.weights))

"density of the latent variable of asset i"
latentPDF(mix::LatentMixture, i, x) = sum(mix.weights[m] * normpdf((x - mix.shift[m, i]) / mix.scale[m, i]) / mix.scale[m, i] for m in eachindex(mix.weights))

"quantile of the latent variable of asset i: Newton iterations safeguarded by bisection, from the initial guess x0"
function latentQuantile(mix::LatentMixture, i, u; x0=nothing)
    lo = minimum(mix.shift[:, i] .- 12 .* mix.scale[:, i])
    hi = maximum(mix.shift[:, i] .+ 12 .* mix.scale[:, i])
    x = x0 === nothing ? (lo + hi) / 2 : clamp(x0, lo, hi)
    for _ = 1:100
        F = latentCDF(mix, i, x) - u
        F < 0 ? (lo = x) : (hi = x)
        abs(F) < 1e-15 && break
        dens = latentPDF(mix, i, x)
        xn = dens > 0 ? x - F / dens : (lo + hi) / 2
        x = (xn <= lo || xn >= hi) ? (lo + hi) / 2 : xn
        hi - lo < 1e-14 * max(1.0, abs(x)) && break
    end
    x
end

"""
    latentCollocation(target, mix, i; degree=11, nPoints=64, zMax=6.0)

polynomial g of degree `degree` such that g(X_i) follows the law of target(Z), Z standard normal, where X_i is the latent
variable of asset i in `mix`: least squares fit of target(Φ⁻¹(H_i(x))) at the latent quantiles of the Gauss-Legendre
points z_k on [-zMax, zMax], weighted by the normal density.
"""
function latentCollocation(target, mix::LatentMixture, i::Int; degree::Int=11, nPoints::Int=64, zMax::Float64=6.0)
    z, wz = gaussLegendreNodes(nPoints, zMax)
    #moment-matched normal guess, then the previous quantile
    μ = sum(mix.weights .* mix.shift[:, i])
    σ = sqrt(max(sum(mix.weights .* (mix.shift[:, i] .^ 2 .+ mix.scale[:, i] .^ 2)) - μ^2, eps()))
    x = zeros(length(z))
    for k in eachindex(z)
        x[k] = latentQuantile(mix, i, normcdf(z[k]); x0=k == 1 ? μ + σ * z[k] : x[k-1] + σ * (z[k] - z[k-1]))
    end
    y = target.(z)
    #scaled variable for the conditioning of the least squares
    c, s = sum(wz .* x) / sum(wz), sqrt(sum(wz .* x .^ 2) / sum(wz) - (sum(wz .* x) / sum(wz))^2)
    t = (x .- c) ./ s
    A = [tk^k for tk in t, k = 0:degree] .* sqrt.(wz)
    q = A \ (y .* sqrt.(wz))
    Polynomials.Polynomial(q)(Polynomials.Polynomial([-c / s, 1 / s]))
end

"Gauss-Legendre nodes on [-L, L] and weights times the normal density"
function gaussLegendreNodes(n, L)
    q = GaussLegendre(n)
    z = L .* q.x
    z, L .* q.w .* exp.(-z .^ 2 ./ 2)
end

"undiscounted vanilla price of g(X_i) under the latent mixture"
function latentMarginalPrice(g, mix::LatentMixture, i::Int, isCall::Bool, strike::Float64)
    sum(mix.weights[m] * (gm = nodeMarginal(g, mix.shift[m, i], mix.scale[m, i]);
                          Collocation.priceEuropean(gm, isCall, strike, basketForward([gm], [1.0]), 1.0)) for m in eachindex(mix.weights))
end

function priceEuropean(
    p::MixtureCollocationBasketPricer,
    isCall::Bool,
    strike::T,
    discountFactor::T,
    marginals::AbstractVector,
    weight::AbstractArray{<:T},
    mix::LatentMixture,
)::T where {T}
    d = length(marginals)
    price = zero(T)
    for m in eachindex(mix.weights)
        gm = [nodeMarginal(marginals[i], mix.shift[m, i], mix.scale[m, i]) for i = 1:d]
        price += mix.weights[m] * priceEuropean(p.inner, isCall, strike, discountFactor, gm, weight, mix.correlation[m])
    end
    price
end

"prices for several strikes: the states (and, for the collocated basket, the basket collocation of each state) are built once"
function priceEuropean(
    p::MixtureCollocationBasketPricer,
    isCall::AbstractVector{Bool},
    strikes::AbstractVector{T},
    discountFactor::T,
    marginals::AbstractVector,
    weight::AbstractArray{<:T},
    mix::LatentMixture,
)::Vector{T} where {T}
    d = length(marginals)
    price = zeros(T, length(strikes))
    for m in eachindex(mix.weights)
        gm = [nodeMarginal(marginals[i], mix.shift[m, i], mix.scale[m, i]) for i = 1:d]
        price .+= mix.weights[m] .* statePrices(p.inner, isCall, strikes, discountFactor, gm, weight, mix.correlation[m])
    end
    price
end
statePrices(inner::CollocationMomentBasketPricer, isCall, strikes, df, gm, weight, corr) = priceEuropean(inner, isCall, strikes, df, gm, weight, corr)
statePrices(inner, isCall, strikes, df, gm, weight, corr) = [priceEuropean(inner, c, K, df, gm, weight, corr) for (c, K) in zip(isCall, strikes)]
