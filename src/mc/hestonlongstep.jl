# Two variants of the Heston schemes of heston.jl, in the step! interface (simulateScheme, schemePathGen):
#   DVSS2   the original splitting scheme of Lenkšas and Mackevičius: DVSS2X with the discrete variable ξ of five moments
#           of the normal law in place of the Gaussian, both drawn from one uniform per step (no inverse normal).
#   QELong  QE on small steps for the variance, the log-asset on the long steps between observations: the integral of
#           the variance accumulates over the small steps and one Gaussian per observation completes the log-asset
#           (the conditional law of QE without the martingale correction).
# Neither runs with a Brownian bridge.

export DVSS2, QELong

struct DVSS2 <: PathGenerator
    withBB::Bool
end
DVSS2(; withBB::Bool=false) = withBB ? throw(ArgumentError("DVSS2 draws discrete variables, the Brownian bridge does not apply")) : DVSS2(false)

struct QELong <: PathGenerator
    withBB::Bool
end
QELong(; withBB::Bool=false) = withBB ? throw(ArgumentError("QELong draws a Gaussian per observation only, no Brownian bridge")) : QELong(false)

variatesPerStep(::HestonModel, ::DVSS2) = 1
variatesPerStep(::HestonModel, ::QELong) = 2
bbcachetype(::Union{DVSS2,QELong}) = Vector{Float64}

# ---- DVSS2: the state, constants and step of DVSS2X ----

init_scheme_state(::DVSS2, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T} = init_scheme_state(DVSS2X(), T, payoff, nSim, nObs)
precompute_scheme(::DVSS2, model::HestonModel, common::CommonSimData) = precompute_scheme(DVSS2X(), model, common)
step!(st::DVSS2XState, ::DVSS2, model::HestonModel, common::CommonSimData, precalc::DVSS2XPrecalc, dim::Int) =
    step!(st, DVSS2X(), model, common, precalc, dim)

const _DVSS2_SMALL = sqrt(1 - sqrt(6.0) / 3)  # probability 3/8 each sign
const _DVSS2_LARGE = sqrt(1 + sqrt(6.0))      # probability 1/8 each sign

# one uniform U per step: U1 = ⌊8U⌋ chooses ξ, U2 = 8U - U1 chooses the variance
function load_step_variates!(st::DVSS2XState, ::DVSS2, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    skipTo!(rng, dim, start, length(st.u2))
    next!(rng, dim, st.u2)
    sh = common.sqrth[dim]
    @inbounds for j in eachindex(st.u2)
        u = 8 * st.u2[j]
        k = min(unsafe_trunc(Int, u), 7)
        st.u2[j] = u - k
        ξ = k < 3 ? _DVSS2_SMALL : k > 4 ? -_DVSS2_SMALL : k == 3 ? _DVSS2_LARGE : -_DVSS2_LARGE
        st.xsi[j] = sh * ξ
    end
    return nothing
end

# ---- QELong ----

struct QELongState{T,PV}
    logpathValues::Vector{T}
    v::Vector{T}
    obsPath::Matrix{T}
    payoffValues::PV
    z1::Vector{Float64}
    u2::Vector{Float64}
    vInt::Vector{T}        # integral of the variance since the last observation
end

function init_scheme_state(::QELong, ::Type{T}, payoff, nSim::Int, nObs::Int) where {T}
    return QELongState(Vector{T}(undef, nSim), Vector{T}(undef, nSim), Matrix{T}(undef, nSim, nObs),
        _allocate_payoff_values(payoff, nSim), Vector{Float64}(undef, nSim), Vector{Float64}(undef, nSim), Vector{T}(undef, nSim))
end

@inline function reset_state!(st::QELongState, model::HestonModel, lnf0)
    fill!(st.logpathValues, lnf0)
    fill!(st.v, model.v0)
    fill!(st.vInt, zero(eltype(st.vInt)))
    return nothing
end

precompute_scheme(::QELong, model::HestonModel, common::CommonSimData) = precompute_scheme(QE(), model, common)

_isObservationStep(common::CommonSimData, dim::Int) = insorted(dim, common.obsIdx)

# the uniform of the variance at every step, the Gaussian of the log-asset at the observation steps only
function load_step_variates!(st::QELongState, ::QELong, rng, start::Int, dim::Int, common::CommonSimData, withBB::Bool, bb, cache)
    d = 2 * dim - 1
    if _isObservationStep(common, dim)
        skipTo!(rng, d, start, length(st.z1))
        nextn!(rng, d, st.z1)
    end
    skipTo!(rng, d + 1, start, length(st.u2))
    next!(rng, d + 1, st.u2)
    return nothing
end

function step!(st::QELongState{T}, ::QELong, model::HestonModel{T}, common::CommonSimData{T}, precalc::QEPrecalc{T}, dim::Int) where {T}
    h = common.h[dim]
    lndrift = common.lnf[dim+1] - common.lnf[dim]
    ekdt = precalc.ekdt[dim]
    psiC = precalc.psiC
    κ, θ, σ, ρ = model.κ, model.θ, model.σ, model.ρ
    ρBar = common.ρBar
    isObs = _isObservationStep(common, dim)
    @inbounds for j in eachindex(st.v)
        vold = st.v[j]
        m = θ + (vold - θ) * ekdt
        s2 = vold * σ^2 * ekdt / κ * (1 - ekdt) + (θ * σ^2) / (2 * κ) * (1 - ekdt)^2
        psi = s2 / (m * m)
        vnew = if psi <= psiC
            psiInv = inv(psi)
            b2 = 2 * psiInv - 1 + sqrt(2 * psiInv * (2 * psiInv - 1))
            a = m / (1 + b2)
            a * (sqrt(b2) + norminv(st.u2[j]))^2
        else
            p = (psi - 1) / (psi + 1)
            st.u2[j] <= p ? zero(T) : log((1 - p) / (1 - st.u2[j])) * m / (1 - p)
        end
        vIntegral = (vnew + vold) / 2 * h
        st.logpathValues[j] += lndrift + ρ / σ * (vnew - vold - κ * θ * h) + (κ * ρ / σ - 1 / 2) * vIntegral
        st.vInt[j] += vIntegral
        if isObs
            st.logpathValues[j] += ρBar * _sqrtpos(st.vInt[j]) * st.z1[j]
            st.vInt[j] = zero(T)
        end
        st.v[j] = vnew
    end
    return nothing
end
