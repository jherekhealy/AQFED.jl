#Vanilla basket options with the smile of each asset. Each asset is the stochastic collocation S_i = g_i(X_i) of a
#standard normal variable X_i, fitted to the vanilla options of the asset: either a polynomial g_i (AbstractPolynomial,
#Collocation.makeIsotonicCollocation) or a polynomial of exp(σ_i X_i) (Collocation.LogPolynomial). The X_i follow a
#Gaussian copula with correlation matrix ρ. The basket B = Σ w_i S_i is priced as in Deelstra et al.: given the first
#order factor Λ = Σ β_i X_i, β_i = w_i E[g_i'(X_i)], B is approximated by the shifted lognormal variable matching its
#first three conditional moments, and the price is integrated over Λ.
#
#Polynomial g_i: given Λ, X_i = r_i x + v_i U_i (x = Λ/σ_Λ, U standard normals of correlation c_ij), and g_i(r_i x + v_i u)
#is a polynomial of u, expanded on the probabilists' Hermite polynomials He_a. The conditional moments are then exact
#and in closed form, from E[He_a(U_i) He_b(U_j)] = δ_ab a! c_ij^a and
#E[He_a(U_i) He_b(U_j) He_c(U_k)] = a!b!c!/((s-a)!(s-b)!(s-c)!) c_ij^(s-c) c_ik^(s-b) c_jk^(s-a), with s = (a+b+c)/2.
#With nDirections = 1, the residual long-short combination of largest variance is integrated numerically in addition
#to Λ; for two assets nothing is left, the conditional basket is a polynomial in the residual factor, and the price is
#exact up to the quadrature in Λ.
#
#LogPolynomial g_i(x) = Σ_k c_ik exp(k σ_i x): the basket is a Black-Scholes basket of lognormal pseudo-assets
#c_ik exp(k σ_i X_i), and its conditional moments are sums of exponentials.
using AQFED.Math
using LinearAlgebra
import AQFED.Collocation
import Polynomials
export CollocationBasketPricer, basketForward

struct CollocationBasketPricer <: BasketPricer
    q::GaussLegendre #quadrature in x = Λ/σ_Λ, on each piece of [-ndev, ndev] split at the crossings of the strike by E[B|Λ]
    nDirections::Int #0 or 1 (polynomial marginals only)
    qz::GaussLegendre #quadrature in the residual factor, on each panel of width 2 of [-zMax, zMax], split at the crossings of the strike
    ndev::Float64
    zMax::Float64
end
CollocationBasketPricer(; q::GaussLegendre=GaussLegendre(48), nDirections::Int=0, qz::GaussLegendre=GaussLegendre(6), ndev=8.0, zMax=6.0) =
    CollocationBasketPricer(q, nDirections, qz, ndev, zMax)

fact(m::Int) = m < 2 ? 1.0 : prod(2.0:Float64(m))

#H[j+1, m+1] is the coefficient of He_j in u^m: u^m = Σ_k m!/(2^k k! (m-2k)!) He_{m-2k}(u)
function monomialToHermite(n::Int)
    H = zeros(n, n)
    for m = 0:n-1, k = 0:div(m, 2)
        H[m-2k+1, m+1] = fact(m) / (2.0^k * fact(k) * fact(m - 2k))
    end
    H
end

#nonzero third moments of Hermite polynomials: (a, b, c, a!b!c!/((s-a)!(s-b)!(s-c)!), n_ij, n_ik, n_jk) for a, b, c ≥ 1
function hermiteTriples(n::Int)
    triples = NTuple{7,Float64}[]
    for a = 1:n-1, b = 1:n-1, c = 1:n-1
        iseven(a + b + c) || continue
        s = div(a + b + c, 2)
        (s >= a && s >= b && s >= c) || continue
        push!(triples, (a, b, c, fact(a) * fact(b) * fact(c) / (fact(s - a) * fact(s - b) * fact(s - c)), s - c, s - b, s - a))
    end
    triples
end

#coefficients (ascending) of p(μ + y), in place
function taylorShift!(a::AbstractVector, μ)
    n = length(a)
    for i = 1:n-1, j = n-1:-1:i
        a[j] += μ * a[j+1]
    end
    a
end

#coefficients of E[p(y + v U)], U standard normal
function gaussianSmoothing(c::AbstractVector, v)
    n = length(c)
    out = zeros(n)
    for k = 0:n-1, j = 0:2:k
        out[k-j+1] += c[k+1] * binomial(k, j) * v^j * (j < 2 ? 1.0 : prod(1.0:2.0:Float64(j - 1)))
    end
    out
end

#∫_a^b z^k φ(z) dz for k = 0..n-1 (a, b may be infinite)
function gaussianPolynomialMoments(n::Int, a, b)
    M = zeros(n)
    pa = isinf(a) ? 0.0 : normpdf(a)
    pb = isinf(b) ? 0.0 : normpdf(b)
    M[1] = normcdf(b) - normcdf(a)
    n > 1 && (M[2] = pa - pb)
    for k = 2:n-1
        ta = isinf(a) ? 0.0 : a^(k - 1) * pa
        tb = isinf(b) ? 0.0 : b^(k - 1) * pb
        M[k+1] = (k - 1) * M[k-1] + ta - tb
    end
    M
end

#real roots of the polynomial (ascending coefficients c) inside (lo, hi), sorted
function realRootsInside(c::AbstractVector, lo, hi)
    m = findlast(x -> x != 0, c)
    (m === nothing || m == 1) && return Float64[]
    r = Polynomials.roots(Polynomials.Polynomial(c[1:m]))
    out = Float64[]
    for ri in r
        x = real(ri)
        if abs(imag(ri)) <= 1e-9 * (1 + abs(x)) && lo < x < hi
            push!(out, x)
        end
    end
    sort!(out)
end

marginalCoefficients(p::Polynomials.AbstractPolynomial) = Float64.(collect(Polynomials.coeffs(p)))

"forward of the basket Σ w_i E[g_i(X_i)]"
basketForward(marginals::AbstractVector{<:Polynomials.AbstractPolynomial}, weight) = sum(w * gaussianSmoothing(marginalCoefficients(g), 1.0)[1] for (w, g) in zip(weight, marginals))
basketForward(marginals::AbstractVector{<:Collocation.LogPolynomial}, weight) = sum(w * Collocation.hermiteIntegral(g) for (w, g) in zip(weight, marginals))

#state of the conditional moments for polynomial marginals of n coefficients
struct HermiteMoments
    H::Matrix{Float64}
    factorials::Vector{Float64}
    triples::Vector{NTuple{7,Float64}}
end
HermiteMoments(n::Int) = HermiteMoments(monomialToHermite(n), [fact(a) for a = 0:n-1], hermiteTriples(n))
#the tables depend only on n: shared (read-only) between the calls
const HERMITE_MOMENTS_CACHE = Dict{Int,HermiteMoments}()
const HERMITE_MOMENTS_LOCK = ReentrantLock()
cachedHermiteMoments(n::Int) = lock(() -> get!(() -> HermiteMoments(n), HERMITE_MOMENTS_CACHE, n), HERMITE_MOMENTS_LOCK)

#Hermite coefficients (columns) of w_i g_i(μ_i + v_i u)
function hermiteCoefficients!(h::Matrix{Float64}, a::Vector{Float64}, hm::HermiteMoments, coefs, weight, μ, v)
    n = size(h, 1)
    for i in eachindex(coefs)
        fill!(a, 0.0)
        c = coefs[i]
        a[1:length(c)] .= c
        taylorShift!(a, μ[i])
        vm = 1.0
        for m = 1:n
            a[m] *= weight[i] * vm
            vm *= v[i]
        end
        mul!(view(h, :, i), hm.H, a)
    end
    h
end

#mean, variance and third central moment from the Hermite coefficients h (n × d) and the powers C[k+1] = (c_ij^k).
#With the pair counts p = n_ij, q = n_ik, r = n_jk (a = p+q, b = p+r, c = q+r) and H_ia = a! h_ia, the third moment is
#Σ_{p,q,r} 1/(p!q!r!) Σ_ij H_{i,p+q} H_{j,p+r} C^p_ij M^{qr}_ij with M^{qr} = C^q diag(H_{·,q+r}) C^r': O(n² d³) in matrix
#products and O(n³ d²) in the sums, instead of O(n³ d³).
struct MomentWorkspace
    Ht::Matrix{Float64}
    W::Matrix{Float64}
    M::Matrix{Float64}
end
MomentWorkspace(n::Int, d::Int) = MomentWorkspace(zeros(n, d), zeros(d, d), zeros(d, d))

function conditionalMoments(h::Matrix{Float64}, C::Vector{Matrix{Float64}}, hm::HermiteMoments, ws::MomentWorkspace)
    n, d = size(h)
    mean = sum(view(h, 1, :))
    variance = 0.0
    @inbounds for a = 1:n-1
        ha = view(h, a + 1, :)
        variance += hm.factorials[a+1] * dot(ha, C[a+1], ha)
    end
    Ht = ws.Ht
    @inbounds for i = 1:d, a = 1:n
        Ht[a, i] = hm.factorials[a] * h[a, i]
    end
    m3 = 0.0
    @inbounds for q = 0:n-1, r = 0:n-1-q
        q + r >= 1 || continue
        Hqr = view(Ht, q + r + 1, :)
        all(iszero, Hqr) && continue
        mul!(ws.W, C[q+1], Diagonal(Hqr))
        mul!(ws.M, ws.W, transpose(C[r+1]))
        for p = 0:n-1
            a = p + q
            b = p + r
            (a >= 1 && b >= 1 && a <= n - 1 && b <= n - 1) || continue
            Cp = C[p+1]
            acc = 0.0
            for j = 1:d
                Hbj = Ht[b+1, j]
                Hbj == 0 && continue
                accj = 0.0
                @simd for i = 1:d
                    accj += Ht[a+1, i] * Cp[i, j] * ws.M[i, j]
                end
                acc += accj * Hbj
            end
            m3 += acc / (hm.factorials[p+1] * hm.factorials[q+1] * hm.factorials[r+1])
        end
    end
    return mean, max(variance, 0.0), m3
end

#direct O(n³ d³) sum over the nonzero Hermite triples, for the tests
function conditionalMomentsDirect(h::Matrix{Float64}, C::Vector{Matrix{Float64}}, hm::HermiteMoments)
    n, d = size(h)
    mean = sum(view(h, 1, :))
    variance = sum(h[a+1, i] * h[a+1, j] * hm.factorials[a+1] * C[a+1][i, j] for a = 1:n-1, i = 1:d, j = 1:d)
    m3 = 0.0
    for k = 1:d, j = 1:d, i = 1:d, (a, b, c, t, nij, nik, njk) in hm.triples
        m3 += h[Int(a)+1, i] * h[Int(b)+1, j] * h[Int(c)+1, k] * t * C[Int(nij)+1][i, j] * C[Int(nik)+1][i, k] * C[Int(njk)+1][j, k]
    end
    return mean, max(variance, 0.0), m3
end

function correlationPowers(Σ::AbstractMatrix, n::Int)
    d = size(Σ, 1)
    c = zeros(d, d)
    for i = 1:d, j = 1:d
        c[i, j] = (Σ[i, i] > 1e-14 && Σ[j, j] > 1e-14) ? clamp(Σ[i, j] / sqrt(Σ[i, i] * Σ[j, j]), -1.0, 1.0) : 0.0
    end
    C = [ones(d, d)]
    for k = 1:n-1
        push!(C, C[end] .* c)
    end
    C
end

#integral of φ f over [-L, L], split at the given points and on panels of width at most `panel`, with the quadrature q on each piece
function piecewiseIntegral(q::GaussLegendre, f, L, splits; panel=Inf)
    grid = isinf(panel) ? Float64[] : collect(-L+panel:panel:L-panel/2)
    knots = sort!(unique!(vcat(-L, grid, filter(x -> -L < x < L, splits), L)))
    value = 0.0
    for k = 1:length(knots)-1
        value += Math.integrate(q, x -> normpdf(x) * f(x), knots[k], knots[k+1])
    end
    value
end

function priceEuropean(
    p::CollocationBasketPricer,
    isCall::Bool,
    strike::T,
    discountFactor::T,
    marginals::AbstractVector{<:Polynomials.AbstractPolynomial},
    weight::AbstractArray{<:T},
    correlation::AbstractMatrix{<:T},
)::T where {T}
    d = length(marginals)
    coefs = [marginalCoefficients(g) for g in marginals]
    n = maximum(length.(coefs))
    hm = cachedHermiteMoments(n)
    #factor Λ = Σ β_i X_i, β_i = w_i E[g_i'(X_i)]
    β = zeros(T, d)
    for i = 1:d
        dc = Polynomials.coeffs(Polynomials.derivative(Polynomials.Polynomial(coefs[i])))
        β[i] = weight[i] * gaussianSmoothing(collect(Float64.(dc)), 1.0)[1]
    end
    σΛ = sqrt(max(β' * correlation * β, 0.0))
    r = σΛ > 0 ? correlation * β / σΛ : zeros(T, d)
    Σres = correlation - r * r'
    forwardB = basketForward(marginals, weight)
    h = zeros(n, d)
    a = zeros(n)
    #conditional mean E[B | x] (polynomial in x) and its crossings of the strike
    function conditionalMeanPolynomial(Σc, shift, slope)
        out = zeros(n)
        for i = 1:d
            c = vcat(coefs[i], zeros(n - length(coefs[i])))
            s = taylorShift!(gaussianSmoothing(c, sqrt(max(Σc[i, i], 0.0))), shift[i])
            sm = 1.0
            for m = 1:n
                out[m] += weight[i] * s[m] * sm
                sm *= slope[i]
            end
        end
        out
    end
    meanX = conditionalMeanPolynomial(Σres, zeros(d), r)
    meanX[1] -= strike
    splitsX = realRootsInside(meanX, -p.ndev, p.ndev)

    useResidual = false
    ℓ = zeros(T, d)
    Σres2 = Σres
    if p.nDirections > 0 && d > 1
        D = Diagonal(β)
        eig = eigen(Symmetric(D * Σres * D))
        if eig.values[end] > 1e-12 * max(σΛ^2, eps(T))
            e = eig.vectors[:, end]
            u = Σres * (D * e)
            ℓ = u / sqrt(max(dot(D * e, u), eps(T)))
            Σres2 = Σres - ℓ * ℓ'
            useResidual = true
        end
    end
    v = sqrt.(max.(diag(Σres2), 0.0))
    C = correlationPowers(Σres2, n)
    ws = MomentWorkspace(n, d)
    deterministic = maximum(v) <= 1e-7

    function conditionalCall(μ)
        hermiteCoefficients!(h, a, hm, coefs, weight, μ, v)
        mean, variance, m3 = conditionalMoments(h, C, hm, ws)
        return shiftedLognormal3Call(mean, variance, m3, strike)
    end
    function residualCall(x)
        mz = conditionalMeanPolynomial(Σres2, r .* x, ℓ)
        mz[1] -= strike
        roots = realRootsInside(mz, -Inf, Inf)
        if deterministic #(m(z) - K)^+ integrated exactly
            knots = vcat(-Inf, roots, Inf)
            value = 0.0
            for k = 1:length(knots)-1
                lo, hi = knots[k], knots[k+1]
                mid = isinf(lo) ? (isinf(hi) ? 0.0 : hi - 1) : (isinf(hi) ? lo + 1 : (lo + hi) / 2)
                if Polynomials.Polynomial(mz)(mid) > 0
                    value += dot(mz, gaussianPolynomialMoments(n, lo, hi))
                end
            end
            return value
        end
        return piecewiseIntegral(p.qz, z -> conditionalCall(@. r * x + ℓ * z), p.zMax, roots, panel=2.0)
    end
    callPrice = if useResidual
        piecewiseIntegral(p.q, residualCall, p.ndev, splitsX)
    else
        piecewiseIntegral(p.q, x -> conditionalCall(r .* x), p.ndev, splitsX)
    end
    price = isCall ? callPrice : callPrice - (forwardB - strike)
    return discountFactor * price
end

function priceEuropean(
    p::CollocationBasketPricer,
    isCall::Bool,
    strike::T,
    discountFactor::T,
    marginals::AbstractVector{<:Collocation.LogPolynomial},
    weight::AbstractArray{<:T},
    correlation::AbstractMatrix{<:T},
)::T where {T}
    p.nDirections == 0 || throw(DomainError(p.nDirections, "nDirections must be 0 with LogPolynomial marginals"))
    d = length(marginals)
    #pseudo-assets coef_m exp(a_m X_{asset_m})
    asset = Int[]
    coef = Float64[]
    ex = Float64[]
    for (i, g) in enumerate(marginals)
        c = Polynomials.coeffs(g.p)
        for k = 0:length(c)-1
            c[k+1] == 0 && continue
            push!(asset, i)
            push!(coef, weight[i] * c[k+1])
            push!(ex, k * g.σ)
        end
    end
    N = length(coef)
    β = zeros(T, d)
    for m = 1:N
        β[asset[m]] += coef[m] * ex[m] * exp(ex[m]^2 / 2)
    end
    σΛ = sqrt(max(β' * correlation * β, 0.0))
    r = correlation * β / σΛ
    Σ = correlation - r * r'
    E = [exp(ex[m] * ex[l] * Σ[asset[m], asset[l]]) - 1 for m = 1:N, l = 1:N] #conditional covariance factors, without cancellation
    A = zeros(T, N)
    conditionalForwards!(A, x) = (@. A = coef * exp(ex * r[asset] * x + ex^2 * $(diag(Σ))[asset] / 2); A)
    function conditionalCall(x)
        conditionalForwards!(A, x)
        mean = sum(A)
        variance = 0.0
        m3 = 0.0
        @inbounds for m = 1:N, l = 1:N
            t = A[m] * A[l] * E[m, l]
            variance += t
            for k = 1:N
                #E[(B-m)^3] = Σ A_m A_l A_k (e_ml e_mk + e_ml e_lk + e_mk e_lk + e_ml e_mk e_lk)
                eml, emk, elk = E[m, l], E[m, k], E[l, k]
                m3 += A[m] * A[l] * A[k] * (eml * emk + eml * elk + emk * elk + eml * emk * elk)
            end
        end
        return shiftedLognormal3Call(mean, max(variance, 0.0), m3, strike)
    end
    #crossing of the strike by the conditional mean, increasing in x for positive weights
    meanAt(x) = (conditionalForwards!(A, x); sum(A) - strike)
    splits = Float64[]
    lo, hi = -p.ndev, p.ndev
    if meanAt(lo) < 0 < meanAt(hi)
        for _ = 1:200
            mid = (lo + hi) / 2
            meanAt(mid) < 0 ? (lo = mid) : (hi = mid)
            hi - lo < 1e-13 && break
        end
        push!(splits, (lo + hi) / 2)
    end
    callPrice = piecewiseIntegral(p.q, conditionalCall, p.ndev, splits)
    forwardB = basketForward(marginals, weight)
    price = isCall ? callPrice : callPrice - (forwardB - strike)
    return discountFactor * price
end
