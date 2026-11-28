#Long-step local volatility Markov chain consistent with the backward Euler (BDF1) finite difference scheme
#(Andreasen and Huge 2011), on a uniform grid in the forward, with zero drift and absorbing boundaries.
#
#Between two consecutive dates t_{k-1} < t_k, the discrete local variance a_j = σ_j² K_j²/2 at node K_j is implied exactly
#from the undiscounted call prices C on the grid nodes (the discrete Dupire equation of the BDF1 step):
#    a_j = h (C_k - C_{k-1})_j / (Δt p_k,j),   p_k,j = (C_{k,j-1} - 2C_{k,j} + C_{k,j+1}) / h,
#where p_k are the probabilities on the nodes. The Fokker-Planck BDF1 step then maps p_{k-1} to p_k exactly, and the
#rows of the inverse of the backward step matrix A = I - Δt diag(a) D² are the transition probabilities from t_{k-1} to t_k.
#
#A single step between two dates is the long-step chain. It is the local volatility diffusion run over an exponentially
#distributed random time of mean Δt, as (I - Δt L)⁻¹ = ∫₀^∞ e^{-s} e^{sΔt L} ds. Many small calibrated steps converge
#to the Dupire local volatility model.
using LinearAlgebra
export LongStepChain, calibrateLongStepChain, transitionMatrix, priceForwardStart, priceEuropean, LongStepSampler, simulateLongStep

struct LongStepChain{T}
    strikes::Vector{T}            #uniform grid K_j = K_0 + j h, the states of the chain
    times::Vector{T}
    steps::Vector{Tridiagonal{T,Vector{T}}} #backward step matrix of [times[k], times[k+1]]
    probabilities::Vector{Vector{T}} #probabilities of the states at each time
end

#probabilities on the nodes consistent with C_j = Σ_i p_i (K_i - K_j)⁺, for a grid starting at K_0 = 0 or deep in-the-money
function nodeProbabilities(c::AbstractVector{T}, h::T) where {T}
    p = zeros(T, length(c))
    for j in 2:length(c)-1
        p[j] = (c[j-1] - 2c[j] + c[j+1]) / h
    end
    p[1] = 1 - (c[1] - c[2]) / h
    p[end] = 1 - sum(@view p[1:end-1])
    return p
end

"""
    calibrateLongStepChain(strikes, times, prices; pmin=1e-13)

Calibrates the long-step chain exactly to the undiscounted call prices `prices[j, k]` of strike `strikes[j]` and expiry
`times[k]`. The strikes must be uniform, the first expiry may be zero (prices max(F-K,0) with F on a node).
In the far tails where the node probabilities are below `pmin`, the local volatility of the nearest valid node is used.
"""
function calibrateLongStepChain(strikes::AbstractVector{T}, times::AbstractVector{T}, prices::AbstractMatrix{T}; pmin=1e-13) where {T}
    h = strikes[2] - strikes[1]
    M = length(strikes) - 1
    probabilities = [nodeProbabilities(prices[:, k], h) for k in eachindex(times)]
    steps = Tridiagonal{T,Vector{T}}[]
    for k in 2:length(times)
        dt = times[k] - times[k-1]
        c0, c1, p1 = view(prices, :, k - 1), view(prices, :, k), probabilities[k]
        valid = [j > 1 && j <= M && p1[j] > pmin && c1[j] > c0[j] for j in 1:M+1]
        idx = findall(valid)
        isempty(idx) && throw(DomainError(times[k], "no node with positive probability and increasing price"))
        r = zeros(T, M - 1)
        for j in 2:M
            jn = valid[j] ? j : idx[argmin(abs.(idx .- j))]
            a = h * (c1[jn] - c0[jn]) / (dt * p1[jn]) * (strikes[j] / strikes[jn])^2
            r[j-1] = dt * a / h^2
        end
        push!(steps, Tridiagonal(vcat(-r, zero(T)), vcat(one(T), 1 .+ 2r, one(T)), vcat(zero(T), -r)))
    end
    return LongStepChain(collect(strikes), collect(times), steps, probabilities)
end

"""
    transitionMatrix(chain, k0, k1)

Dense matrix of the transition probabilities from the states at `times[k0]` to the states at `times[k1]`.
"""
function transitionMatrix(chain::LongStepChain{T}, k0::Int, k1::Int) where {T}
    X = Matrix{T}(I, length(chain.strikes), length(chain.strikes))
    for k in k1-1:-1:k0
        X = chain.steps[k] \ X
    end
    return X
end

"""
    priceForwardStart(chain, k0, k1, ks)

Exact undiscounted prices E[(S(t₁)/S(t₀) - k)⁺] of forward-start calls with t₀ = `times[k0]`, t₁ = `times[k1]`.
"""
function priceForwardStart(chain::LongStepChain{T}, k0::Int, k1::Int, ks::AbstractVector) where {T}
    X = transitionMatrix(chain, k0, k1)
    K, p0 = chain.strikes, chain.probabilities[k0]
    prices = zeros(T, length(ks))
    for i in eachindex(K)
        (p0[i] > 0 && K[i] > 0) || continue
        for (l, k) in enumerate(ks)
            prices[l] += p0[i] * sum(X[i, j] * max(K[j] / K[i] - k, zero(T)) for j in eachindex(K))
        end
    end
    return prices
end

"""
    priceEuropean(chain, k, isCall, strike)

Undiscounted vanilla price of expiry `times[k]` from the chain probabilities, linear in the strike between the nodes.
"""
priceEuropean(chain::LongStepChain{T}, k::Int, isCall::Bool, strike) where {T} =
    sum(p * (isCall ? max(x - strike, zero(T)) : max(strike - x, zero(T))) for (p, x) in zip(chain.probabilities[k], chain.strikes))

"""
    LongStepSampler(chain)

Monte-Carlo sampler of the chain paths on its dates. It stores the cumulative transition probabilities of each step,
(m+1)² numbers per step, and samples a step by bisection. Andreasen and Huge propose instead to walk from the diagonal
of the cumulative distribution, which needs only O(m) numbers per step.
"""
struct LongStepSampler{T}
    chain::LongStepChain{T}
    cumulative::Vector{Matrix{T}} #cumulative[k][j, i]: probability to move from state i to a state ≤ j over step k
    start::Int
end

function LongStepSampler(chain::LongStepChain{T}) where {T}
    cumulative = map(chain.steps) do A
        X = Matrix(transpose(A \ Matrix{T}(I, size(A))))
        cumsum!(X, X, dims=1)
        for i in axes(X, 2)
            X[:, i] ./= X[end, i]
        end
        X
    end
    p0 = chain.probabilities[1]
    start = argmax(p0)
    p0[start] > 1 - sqrt(eps(T)) || throw(DomainError(p0[start], "the chain must start from a single state"))
    return LongStepSampler(chain, cumulative, start)
end

"""
    simulateLongStep(sampler, rng, nPaths)

Simulates `nPaths` paths of the chain with the uniform random numbers `rand(rng)`. Returns a matrix of the states,
one path per row, one date per column.
"""
function simulateLongStep(sampler::LongStepSampler{T}, rng, nPaths::Int) where {T}
    nSteps = length(sampler.cumulative)
    paths = zeros(T, nPaths, nSteps + 1)
    K = sampler.chain.strikes
    for p in 1:nPaths
        i = sampler.start
        paths[p, 1] = K[i]
        for k in 1:nSteps
            col = view(sampler.cumulative[k], :, i)
            i = min(searchsortedfirst(col, rand(rng)), length(K))
            paths[p, k+1] = K[i]
        end
    end
    return paths
end
