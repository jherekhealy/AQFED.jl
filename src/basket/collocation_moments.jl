#Vanilla basket options with smile, in the spirit of the SABR basket of Hagan et al.: each asset is a stochastic
#collocation S_i = g_i(X_i) of a standard normal X_i (polynomial, fitted to its smile), the X_i follow a Gaussian copula
#of correlation ρ, and the basket B = Σ w_i g_i(X_i) is itself represented by a collocation G(Y) of a single standard
#normal variable Y, a monotone cubic matching the first four moments of B. The moments are exact: with the Hermite
#expansions w_i g_i(x) = Σ_a h_ia He_a(x), the moments of products of Hermite polynomials of correlated standard normals are
#sums over the Gaussian pairings (Wick), E[Π_k He_{a_k}(X_{i_k})] = Π_k a_k! Σ_N Π_{k<l} ρ_{i_k i_l}^{n_kl} / n_kl!, over the
#symmetric matrices N of nonnegative integers with zero diagonal and row sums a_k. The vanilla option on the basket is
#then priced by the closed form of the collocation (Collocation.priceEuropean).
import LeastSquaresOptim
export CollocationMomentBasketPricer, basketMoments, basketCollocation

#shape = :cubic: G is a monotone cubic matching the first four moments of B.
#shape = :conditional: G(y) = E[B | Λ = σ_Λ y] + δ_1 He_1(y) + δ_2 He_2(y) + δ_3 He_3(y), the conditional mean given the first order
#factor Λ = Σ β_i X_i (β_i = w_i E[g_i'(X_i)]), a polynomial of the degree of the marginals, exact for comonotone assets,
#corrected by the low order Hermite terms δ which match the variance, third and fourth central moments of B.
#shape = :factor: G(y) = Σ_i w_i E[g_i(λ r_i y + √(1-λ²r_i²) Z)] = Σ_a (Σ_i h_ia (λ r_i)^a) He_a(y), the conditional mean
#given Λ with the loadings r_i = corr(X_i, Λ) scaled by λ to match the variance of B. Monotone for nonnegative r_i,
#exact for comonotone assets and for Bachelier marginals.
struct CollocationMomentBasketPricer <: BasketPricer
    shape::Symbol
end
CollocationMomentBasketPricer(; shape::Symbol=:factor) = CollocationMomentBasketPricer(shape)

#fourth central moment from the Hermite coefficients h (n × d) and the powers C[k+1] = (ρ_ij^k), summed over the six
#pair counts (p_ij, p_ik, p_il, p_jk, p_jl, p_kl) of four factors, each contraction over the assets in O(d⁴)
function fourthCentralMoment(h::Matrix{Float64}, C::Vector{Matrix{Float64}}, hm::HermiteMoments)
    n, d = size(h)
    Ht = similar(h)
    for i = 1:d, a = 1:n
        Ht[a, i] = hm.factorials[a] * h[a, i]
    end
    f = hm.factorials
    Q = zeros(d, d)
    Mi = zeros(d, d)
    A = zeros(d, d)
    m4 = 0.0
    N = n - 1
    for pij = 0:N, pik = 0:N-pij, pil = 0:N-pij-pik
        a = pij + pik + pil
        a >= 1 || continue
        for pjk = 0:N-pij, pjl = 0:N-pij-pjk
            b = pij + pjk + pjl
            b >= 1 || continue
            for pkl = 0:N-max(pik + pjk, pil + pjl)
                c = pik + pjk + pkl
                e = pil + pjl + pkl
                (c >= 1 && e >= 1 && c <= N && e <= N) || continue
                #Q_kl = H_kc H_le ρ_kl^pkl
                Cpkl = C[pkl+1]
                @inbounds for l = 1:d, k = 1:d
                    Q[k, l] = Ht[c+1, k] * Ht[e+1, l] * Cpkl[k, l]
                end
                Cpik, Cpil, Cpjk, Cpjl, Cpij = C[pik+1], C[pil+1], C[pjk+1], C[pjl+1], C[pij+1]
                s = 0.0
                @inbounds for i = 1:d
                    Hia = Ht[a+1, i]
                    Hia == 0 && continue
                    for l = 1:d, k = 1:d
                        Mi[k, l] = Cpik[i, k] * Q[k, l] * Cpil[i, l]
                    end
                    mul!(A, Cpjk, Mi)
                    si = 0.0
                    for j = 1:d
                        t = 0.0
                        @simd for l = 1:d
                            t += A[j, l] * Cpjl[j, l]
                        end
                        si += Ht[b+1, j] * Cpij[i, j] * t
                    end
                    s += Hia * si
                end
                m4 += s / (f[pij+1] * f[pik+1] * f[pil+1] * f[pjk+1] * f[pjl+1] * f[pkl+1])
            end
        end
    end
    m4
end

#Hermite coefficients (n × d) of w_i g_i(x) for polynomial marginals
function hermiteMatrix(marginals, weight)
    coefs = [marginalCoefficients(g) for g in marginals]
    n = maximum(length.(coefs))
    hm = cachedHermiteMoments(n)
    h = zeros(n, length(marginals))
    for (i, c) in enumerate(coefs)
        a = zeros(n)
        a[1:length(c)] .= weight[i] .* c
        h[:, i] = hm.H * a
    end
    h, hm
end

"""
    basketMoments(marginals, weight, correlation)

mean, variance, third and fourth central moments of Σ w_i g_i(X_i), X ~ N(0, correlation), for polynomial marginals g_i.
"""
function basketMoments(marginals::AbstractVector{<:Polynomials.AbstractPolynomial}, weight, correlation::AbstractMatrix)
    h, hm = hermiteMatrix(marginals, weight)
    n, d = size(h)
    C = correlationPowers(correlation, n)
    mean, variance, m3 = conditionalMoments(h, C, hm, MomentWorkspace(n, d))
    m4 = fourthCentralMoment(h, C, hm)
    return mean, variance, m3, m4
end

#skewness and kurtosis of the monotone cubic P(y) = α²y³/3 + αβ y² + (β² + 1) y of a standard normal y
function cubicStandardizedMoments(α, β)
    hm = cachedHermiteMoments(4)
    a = [0.0, β^2 + 1, α * β, α^2 / 3]
    h = reshape(hm.H * a, 4, 1)
    C = [ones(1, 1) for _ = 1:4]
    _, v, m3 = conditionalMoments(h, C, hm, MomentWorkspace(4, 1))
    m4 = fourthCentralMoment(h, C, hm)
    return m3 / v^1.5, m4 / v^2, sqrt(v), h[1, 1]
end

"""
    basketCollocation(mean, variance, m3, m4)

monotone cubic G of a standard normal variable with the given mean, variance and third and fourth central moments
(least squares in the skewness and kurtosis when they are out of reach of a monotone cubic). Returns (G, residual).
"""
function basketCollocation(mean, variance, m3, m4)
    skew = m3 / variance^1.5
    kurt = m4 / variance^2
    function obj!(out, x)
        s, k, _, _ = cubicStandardizedMoments(x[1], x[2])
        out[1] = s - skew
        out[2] = (k - kurt) / 4
        out
    end
    #start from the cubic of the Cornish-Fisher expansion, P(y) ≈ y + skew/6 (y²-1) + (kurt-3)/24 (y³-3y)
    d3 = max((kurt - 3) / 24, 1e-4)
    α0 = sqrt(3d3)
    β0 = skew / 6 / α0
    x0 = [α0, β0]
    res = LeastSquaresOptim.optimize!(LeastSquaresOptim.LeastSquaresProblem(x=x0, f! = obj!, output_length=2, autodiff=:central),
        LeastSquaresOptim.LevenbergMarquardt(); x_tol=1e-14, f_tol=1e-16, iterations=200)
    α, β = res.minimizer
    _, _, sd, m = cubicStandardizedMoments(α, β)
    #G(y) = mean + sqrt(variance) (P(y) - E[P]) / sd(P)
    scale = sqrt(variance) / sd
    G = Polynomials.Polynomial([mean - scale * m, scale * (β^2 + 1), scale * α * β, scale * α^2 / 3])
    return G, sqrt(res.ssr)
end

function priceEuropean(
    p::CollocationMomentBasketPricer,
    isCall::Bool,
    strike::T,
    discountFactor::T,
    marginals::AbstractVector{<:Polynomials.AbstractPolynomial},
    weight::AbstractArray{<:T},
    correlation::AbstractMatrix{<:T},
)::T where {T}
    if p.shape == :factor
        G, _, mean = basketFactorCollocation(marginals, weight, correlation)
        return Collocation.priceEuropean(G, isCall, strike, mean, discountFactor)
    end
    mean, variance, m3, m4 = basketMoments(marginals, weight, correlation)
    G = if p.shape == :cubic
        first(basketCollocation(mean, variance, m3, m4))
    else
        first(basketConditionalCollocation(marginals, weight, correlation, variance, m3, m4))
    end
    return Collocation.priceEuropean(G, isCall, strike, mean, discountFactor)
end

"basket collocation G and the basket forward: the same for all the strikes"
function basketCollocationOf(p::CollocationMomentBasketPricer, marginals, weight, correlation)
    p.shape == :factor && return (G = basketFactorCollocation(marginals, weight, correlation); (G[1], G[3]))
    mean, variance, m3, m4 = basketMoments(marginals, weight, correlation)
    G = p.shape == :cubic ? first(basketCollocation(mean, variance, m3, m4)) :
        first(basketConditionalCollocation(marginals, weight, correlation, variance, m3, m4))
    G, mean
end

"prices for several strikes (and call/put flags), building the basket collocation once"
function priceEuropean(
    p::CollocationMomentBasketPricer,
    isCall::AbstractVector{Bool},
    strikes::AbstractVector{T},
    discountFactor::T,
    marginals::AbstractVector{<:Polynomials.AbstractPolynomial},
    weight::AbstractArray{<:T},
    correlation::AbstractMatrix{<:T},
)::Vector{T} where {T}
    G, mean = basketCollocationOf(p, marginals, weight, correlation)
    [Collocation.priceEuropean(G, c, K, mean, discountFactor) for (c, K) in zip(isCall, strikes)]
end

"conditional mean E[Σ w_i g_i(X_i) | Λ = σ_Λ y] as a polynomial of y (ascending coefficients)"
function conditionalMeanOfFactor(marginals, weight, correlation)
    d = length(marginals)
    coefs = [marginalCoefficients(g) for g in marginals]
    n = maximum(length.(coefs))
    β = [weight[i] * gaussianSmoothing(Float64.(collect(Polynomials.coeffs(Polynomials.derivative(Polynomials.Polynomial(coefs[i]))))), 1.0)[1] for i = 1:d]
    σΛ = sqrt(max(β' * correlation * β, 0.0))
    r = correlation * β / σΛ
    out = zeros(n)
    for i = 1:d
        c = vcat(coefs[i], zeros(n - length(coefs[i])))
        s = gaussianSmoothing(c, sqrt(max(1 - r[i]^2, 0.0)))
        rm = 1.0
        for m = 1:n
            out[m] += weight[i] * s[m] * rm
            rm *= r[i]
        end
    end
    out
end

"""
    basketConditionalCollocation(marginals, weight, correlation, variance, m3, m4)

G(y) = E[B | Λ = σ_Λ y] + δ_1 He_1(y) + δ_2 He_2(y) + δ_3 He_3(y) matching the variance, third and fourth central
moments of B (least squares). Returns (G, residual).
"""
function basketConditionalCollocation(marginals, weight, correlation, variance, m3, m4)
    mc = conditionalMeanOfFactor(marginals, weight, correlation)
    n = max(length(mc), 4)
    hm = cachedHermiteMoments(n)
    a = zeros(n); a[1:length(mc)] .= mc
    h0 = hm.H * a #Hermite coefficients of the conditional mean
    C = [ones(1, 1) for _ = 1:n]
    ws = MomentWorkspace(n, 1)
    sd = sqrt(variance)
    function moments(δ)
        h = copy(h0)
        h[2] += δ[1] * sd; h[3] += δ[2] * sd; h[4] += δ[3] * sd
        hh = reshape(h, n, 1)
        _, v, t3 = conditionalMoments(hh, C, hm, ws)
        return v, t3, fourthCentralMoment(hh, C, hm), h
    end
    function obj!(out, δ)
        v, t3, t4, _ = moments(δ)
        out[1] = v / variance - 1
        out[2] = (t3 - m3) / variance^1.5
        out[3] = (t4 - m4) / variance^2 / 4
        out
    end
    res = LeastSquaresOptim.optimize!(LeastSquaresOptim.LeastSquaresProblem(x=zeros(3), f! = obj!, output_length=3, autodiff=:central),
        LeastSquaresOptim.LevenbergMarquardt(); x_tol=1e-14, f_tol=1e-16, iterations=200)
    _, _, _, h = moments(res.minimizer)
    #back to monomials: He coefficients -> x^k
    G = Polynomials.Polynomial(UpperTriangular(hm.H) \ h)
    return G, sqrt(res.ssr)
end

"""
    basketFactorCollocation(marginals, weight, correlation)

G(y) = Σ_a (Σ_i h_ia (λ r_i)^a) He_a(y) with r = ρβ/σ_Λ and λ ∈ (0, 1/max|r_i|] matching the variance of the basket
(the largest admissible λ when the variance is out of reach). Returns (G, λ, mean).
"""
function basketFactorCollocation(marginals, weight, correlation)
    h, hm = hermiteMatrix(marginals, weight)
    n, d = size(h)
    β = [h[2, i] for i = 1:d] #w_i E[g_i'(X)] is the coefficient of He_1
    σΛ = sqrt(max(β' * correlation * β, 0.0))
    r = correlation * β / σΛ
    target = 0.0
    for a = 2:n, i = 1:d, j = 1:d
        target += hm.factorials[a] * h[a, i] * h[a, j] * correlation[i, j]^(a - 1)
    end
    coef(λ) = [sum(h[a, i] * (λ * r[i])^(a - 1) for i = 1:d) for a = 1:n]
    #Var G_λ = Σ_a a! s_a² λ^(2a) with s_a = Σ_i h_ia r_i^a, increasing in λ
    s2 = [hm.factorials[a] * sum(h[a, i] * r[i]^(a - 1) for i = 1:d)^2 for a = 1:n]
    varOf(λ) = (l2 = λ^2; v = 0.0; la = 1.0; for a = 2:n; la *= l2; v += s2[a] * la; end; v)
    hi = 1 / maximum(abs.(r))
    λ = if varOf(hi) <= target
        hi
    else
        lo = 0.0
        for _ = 1:80
            mid = (lo + hi) / 2
            varOf(mid) < target ? (lo = mid) : (hi = mid)
        end
        (lo + hi) / 2
    end
    c = coef(λ)
    G = Polynomials.Polynomial(UpperTriangular(hm.H) \ c)
    return G, λ, c[1]
end
