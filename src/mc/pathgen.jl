# Path generators: one implementation of the paths of each model, on observation dates, for a block of paths.
#
# A generator g fills a PathBuffer with the paths start+1, ..., start+rows of a random sequence:
#   buf.S[r, j, i]   spot of asset i at the date j of observationDates(g)
#   buf.V[r, j, a]   auxiliary state a (the variance of Heston, the volatility of Schobel-Zhu)
#   buf.X[r, j]      short rate state x(t) = r(t) - phi(t), zero for deterministic rates
#   buf.IX[r, j]     its integral from 0 to the date
#   buf.LW[r, j]     likelihood ratio weight of the path up to the date: exactly 1, its derivative is the score of the
#                    discrete laws drawn (DVSS2X, Alfonsi2), so the derivative of LW times a cash flow paid at the date is
#                    unbiased; 1 for the other schemes. An empty LW (0 x 0) is not filled.
# The number type of the buffer is the number type of the generator, so ForwardDiff or Enzyme see the whole path.
# A date at 0 is filled with the spot. pathDiscount(g, x, ix, t, T) is the discount factor from 0 to T conditional on
# the state at t (the curve for deterministic rates).
#
#   pathWorkspace(g, rows)                  scratch of a worker, reused across its blocks
#   fillPaths!(buf, g, ws, rng, start, rows) paths start+1..start+rows: rng is positioned with skipTo!(rng, d, start, rows)
#
# Generators:
#   SchemePathGen   one asset, every scheme of the step! interface: HestonModel (FullTruncation, QE, IVI, DVSS2X,
#                   Alfonsi2), DoubleHestonModel (FullTruncation, DVSS2X), PiecewiseHestonModel (time-dependent Heston:
#                   FullTruncation, DVSS2X), SchobelZhuModel (EAE), HestonLVModel (QE) and SchobelZhuLVModel (EAE), the
#                   leverage calibrated once
#   LevyPathGen     exponential Levy model (CGMY, any characteristic function): exact increments between the dates
#   LVPathGen       local volatility on any number of correlated assets (log-Euler)
#   GaussianPathGen lognormal assets with a deterministic volatility term structure, exact on the dates, with an
#                   optional Hull-White short rate (Ho-Lee for a zero mean reversion) fitted to a discount curve

using LinearAlgebra
import ForwardDiff
import AQFED.TermStructure: LocalVolatilityModel, TSBlackModel, ConstantBlackModel, Curve, ConstantRateCurve,
    discountFactor, logForward, varianceByLogmoneyness
import AQFED.Random: AbstractSeq, AbstractRNGSeq, Chacha8SIMD, skipTo!, nextn!, next!
import CharFuncPricing

export PathGen, PathBuffer, SchemePathGen, LVPathGen, GaussianPathGen, HullWhite1F, LevyPathGen
export schemePathGen, lvPathGen, gaussianPathGen, blackPathGen, levyPathGen, pathBuffer, pathWorkspace, fillPaths!, pathDiscount
export observationDates, nassets, naux, pathDims, numberType, convergenceFromBlocks

abstract type PathGen end

struct PathBuffer{T}
    S::Array{T,3}
    V::Array{T,3}
    X::Matrix{T}
    IX::Matrix{T}
    LW::Matrix{T}
end
PathBuffer{T}(S, V, X, IX) where {T} = PathBuffer{T}(S, V, X, IX, Matrix{T}(undef, 0, 0))

observationDates(g::PathGen) = g.dates
nassets(g::PathGen) = length(g.spots)
naux(::PathGen) = 0
pathDims(g::PathGen) = g.nd
numberType(g::PathGen) = eltype(g.spots)

function pathBuffer(g::PathGen, rows::Int, ::Type{T}=numberType(g)) where {T}
    ng = length(observationDates(g))
    return PathBuffer{T}(Array{T,3}(undef, rows, ng, nassets(g)), Array{T,3}(undef, rows, ng, naux(g)),
        zeros(T, rows, ng), zeros(T, rows, ng), ones(T, rows, ng))
end

# Workspace of a worker: per number of rows (the last block of a run may be shorter), the scratch of the generator.
struct PathWorkspace
    byRows::Dict{Int,Any}
end
pathWorkspace(g::PathGen, rows::Int=0) = PathWorkspace(Dict{Int,Any}())
_scratch(ws::PathWorkspace, g::PathGen, rows::Int) = get!(() -> newScratch(g, rows), ws.byRows, rows)

fillPaths!(buf::PathBuffer, g::PathGen, ws::PathWorkspace, rng, start::Int, rows::Int) =
    fillScratch!(buf, g, _scratch(ws, g, rows), rng, start, rows)

# Dimensions d of rng seen as d + offset: the Brownian bridge of factor f reads its own block of dimensions.
struct DimOffsetSeq{R,N} <: AbstractSeq{N}
    rng::R
    offset::Int
end
DimOffsetSeq(rng::AbstractSeq{N}, offset::Int) where {N} = DimOffsetSeq{typeof(rng),N}(rng, offset)
skipTo!(s::DimOffsetSeq, d::Int, start::Int, n::Int) = skipTo!(s.rng, d + s.offset, start, n)
nextn!(s::DimOffsetSeq, d::Int, v::AbstractVector) = nextn!(s.rng, d + s.offset, v)

_split(dates) = (findall(==(0.0), dates), findall(>(0.0), dates))

function _checkDates(dates)
    d = collect(Float64, dates)
    (issorted(d) && allunique(d)) || throw(ArgumentError("observation dates must be sorted and distinct"))
    isempty(d) && throw(ArgumentError("no observation date"))
    return d
end

# Lower Cholesky factor for any number type (ForwardDiff, Enzyme). A zero pivot gives a zero column.
function _choleskyLower(C::AbstractMatrix{T}) where {T}
    m = size(C, 1)
    L = zeros(T, m, m)
    for j in 1:m
        s = C[j, j]
        for k in 1:j-1
            s -= L[j, k]^2
        end
        L[j, j] = s > 0 ? sqrt(s) : zero(T)
        for i in j+1:m
            s = C[i, j]
            for k in 1:j-1
                s -= L[i, k] * L[j, k]
            end
            L[i, j] = L[j, j] > 0 ? s / L[j, j] : zero(T)
        end
    end
    return L
end

# ============================================================
# One asset, the schemes of the step! interface
# ============================================================

_svModel(m) = m
_svModel(m::StochasticLocalVolatilityModel) = stochasticVolatilityModel(m)

struct SchemePathGen{T,M,G,C,P,Q} <: PathGen
    model::M
    method::G
    common::C              # grid, log forwards and observation steps (CommonSimData)
    precalc::P             # scheme constants, with the leverage for stochastic local volatility
    spots::Vector{T}
    v0::Vector{T}          # initial auxiliary states: the variance (two for double Heston)
    dates::Vector{Float64}
    zeroCols::Vector{Int}
    obsCols::Vector{Int}
    withBB::Bool
    nd::Int
    payoff::Q              # placeholder: a scheme state sizes its (unused) payoff values from a payoff
end
naux(g::SchemePathGen) = length(g.v0)
_v0s(m) = [m.v0]
_v0s(m::DoubleHestonModel) = [m.params.heston1.v0, m.params.heston2.v0]
_auxValues(st) = (st.v,)

"""
    schemePathGen(model, spot, dates; dt=1/200, method=FullTruncation(), withBB=method.withBB, leverage=nothing,
                  rngCalibration, nCalibration=2^16, calculator=CompactSupportCalculator(), mindt, tstop, maxdt)

Paths of a one-asset stochastic volatility or stochastic local volatility model on `dates`, by `method`. The grid is
that of `GridConfig(model, dates, dt, method; mindt, tstop, maxdt)`. For a stochastic local volatility model the
leverage is `leverage`, or calibrated once with `nCalibration` particles of `rngCalibration` on the same grid.
"""
function schemePathGen(model, spot, dates; dt::Real=1 / 200, method::PathGenerator=FullTruncation(),
    withBB::Bool=method.withBB, leverage=nothing, nCalibration::Int=2^16, rngCalibration=nothing,
    calculator::LocalComponentCalculator=CompactSupportCalculator(), gridKw...)
    d = _checkDates(dates)
    zeroCols, obsCols = _split(d)
    isempty(obsCols) && throw(ArgumentError("no positive observation date"))
    positive = d[obsCols]
    config = GridConfig(model, positive, Float64(dt), method; gridKw...)
    sv = _svModel(model)
    v0 = _v0s(sv)
    T = eltype(v0)
    sp = convert(T, spot)
    payoff = VanillaOption(true, 1.0, BulletCashFlow(positive[end], positive[end], false, 0.0), 0.0)
    common = _common_sim_data(sv, Float64(_primal(sp)), payoff, config)
    common = _withLogForward(common, sv, sp)
    nd = ndims(model, config)
    precalc = precompute_scheme(method, sv, common)
    if model isa StochasticLocalVolatilityModel
        if leverage === nothing
            rngc = rngCalibration === nothing ? AbstractRNGSeq(Chacha8SIMD(), nd) : rngCalibration
            leverage = calibrateLeverage(rngc, model, Float64(_primal(sp)), config, nCalibration; calculator=calculator, withBB=withBB)
        end
        leverage.genTimes == config.genTimes || throw(ArgumentError("the leverage was calibrated on another grid"))
        precalc = SLVPrecalc(precalc, model.lv.surface, leverage.conditionalVariances)
    end
    return SchemePathGen(model, method, common, precalc, [sp], v0, d, zeroCols, obsCols, withBB, nd, payoff)
end

_primal(x::Real) = x
_primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))
# the log forwards of the grid in the number type of the spot (the spot may carry derivatives)
function _withLogForward(c::CommonSimData{T}, sv, spot) where {T}
    lnf = T[logForward(sv, log(spot), t) for t in c.genTimes]
    return CommonSimData(c.specTimes, c.genTimes, c.h, c.sqrth, lnf, c.obsIdx, c.df, c.ρBar, c.nSteps, c.nObs)
end

function newScratch(g::SchemePathGen{T}, rows::Int) where {T}
    st = init_scheme_state(_svModel(g.model), g.method, T, g.payoff, rows, g.common.nObs)
    bb, cache = _make_bb(_svModel(g.model), g.method, g.common, g.withBB, 0)
    return (st, bb, cache)
end

function fillScratch!(buf::PathBuffer, g::SchemePathGen, scratch, rng, start::Int, rows::Int)
    st, bb, cache = scratch
    _fillScheme!(buf, g, st, bb, cache, rng, start, rows)
    return buf
end

# the bridge values of the previous block are not those of this one
_resetBB!(::Nothing) = nothing
_resetBB!(c::BBCache) = (empty!(c); nothing)
_resetBB!(c::Union{Tuple,AbstractVector}) = (foreach(_resetBB!, c); nothing)

function _fillScheme!(buf::PathBuffer, g::SchemePathGen, st, bb, cache, rng, start::Int, rows::Int)
    _resetBB!(cache)
    c = g.common
    reset_state!(st, _svModel(g.model), c.lnf[1])
    j = 1
    nObs = length(g.obsCols)
    @inbounds for dim in 1:c.nSteps
        load_step_variates!(st, g.method, rng, start, dim, c, g.withBB, bb, cache)
        step!(st, g.method, g.model, c, g.precalc, dim)
        while j <= nObs && dim == c.obsIdx[j]
            col = g.obsCols[j]
            @views buf.S[1:rows, col, 1] .= exp.(st.logpathValues)
            for (a, v) in enumerate(_auxValues(st))
                @views buf.V[1:rows, col, a] .= v
            end
            _copyWeight!(buf.LW, scoreWeight(st), col, rows)
            j += 1
        end
    end
    for col in g.zeroCols
        @views buf.S[1:rows, col, 1] .= g.spots[1]
        for a in eachindex(g.v0)
            @views buf.V[1:rows, col, a] .= g.v0[a]
        end
        isempty(buf.LW) || @views buf.LW[1:rows, col] .= one(eltype(buf.LW))
    end
    return buf
end
_copyWeight!(LW, ::Nothing, col, rows) = nothing
_copyWeight!(LW, lw, col, rows) = (isempty(LW) || @views(LW[1:rows, col] .= lw); nothing)

pathDiscount(g::SchemePathGen, x, ix, t, T) = discountFactor(_svModel(g.model), T)

# ============================================================
# Local volatility, any number of assets
# ============================================================

struct LVPathGen{T,S,C} <: PathGen
    surfaces::Vector{S}
    spots::Vector{T}
    dates::Vector{Float64}
    zeroCols::Vector{Int}
    obsCols::Vector{Int}
    genTimes::Vector{Float64}
    obsSteps::Vector{Int}     # step after which each positive date is observed
    lnf::Matrix{T}            # log forward, genTimes x assets
    L::Matrix{Float64}        # Cholesky factor of the correlation
    disc::C
    withBB::Bool
    nd::Int
end

"""
    lvPathGen(models, spots, correlation, dates; dt=1/200, withBB=false)

Paths of correlated assets, each with its own `LocalVolatilityModel`, by the log-Euler scheme on the grid
`pathgenTimes(models[1], dates, dt)`. Without the bridge, the normal of asset i at step k is the dimension
(k - 1) * nAssets + i. With the bridge, asset i reads the dimensions (i - 1) * nSteps + 1, ..., i * nSteps.
Payments are discounted with the discount curve of the first model.
"""
function lvPathGen(models::AbstractVector{<:LocalVolatilityModel}, spots::AbstractVector, correlation::AbstractMatrix, dates;
    dt::Real=1 / 200, withBB::Bool=false)
    n = length(models)
    length(spots) == n || throw(ArgumentError("one spot per model is needed"))
    size(correlation) == (n, n) || throw(ArgumentError("the correlation matrix must be nAssets x nAssets"))
    d = _checkDates(dates)
    zeroCols, obsCols = _split(d)
    isempty(obsCols) && throw(ArgumentError("no positive observation date"))
    genTimes = pathgenTimes(models[1], d[obsCols], Float64(dt))
    obsSteps = [findfirst(t -> abs(t - d[c]) < 1e-8, genTimes) - 1 for c in obsCols]
    sp = collect(promote(spots...))
    lnf = [logForward(models[i], log(sp[i]), t) for t in genTimes, i in 1:n]
    L = Matrix(cholesky(Symmetric(Float64.(correlation))).L)
    surfaces = [m.surface for m in models]
    return LVPathGen(surfaces, sp, d, zeroCols, obsCols, genTimes, obsSteps, lnf, L, models[1].discountCurve, withBB,
        n * (length(genTimes) - 1))
end

function newScratch(g::LVPathGen{T}, rows::Int) where {T}
    n = length(g.spots)
    x = Matrix{T}(undef, rows, n)
    z = Matrix{Float64}(undef, rows, n)
    zc = Matrix{Float64}(undef, rows, n)
    bb = g.withBB ? BrownianBridgeConstruction(g.genTimes[2:end]) : nothing
    caches = g.withBB ? [BBCache{Int,Vector{Float64}}(ceil(Int, log2(length(g.genTimes))) * 4) for _ in 1:n] : nothing
    return (x, z, zc, bb, caches)
end

function fillScratch!(buf::PathBuffer, g::LVPathGen, scratch, rng, start::Int, rows::Int)
    x, z, zc, bb, caches = scratch
    _resetBB!(caches)
    n = length(g.spots)
    nSteps = length(g.genTimes) - 1
    for i in 1:n
        @views x[:, i] .= g.lnf[1, i]
    end
    j = 1
    for k in 1:nSteps
        t0, t1 = g.genTimes[k], g.genTimes[k+1]
        h = t1 - t0
        for i in 1:n
            zi = view(z, :, i)
            if g.withBB
                transformByDim!(bb, DimOffsetSeq(rng, (i - 1) * nSteps), start, k, zi, caches[i])
            else
                d = (k - 1) * n + i
                skipTo!(rng, d, start, rows)
                nextn!(rng, d, zi)
            end
        end
        mul!(zc, z, transpose(g.L))
        g.withBB || (zc .*= sqrt(h))
        for i in 1:n
            dlnf = g.lnf[k+1, i] - g.lnf[k, i]
            lvStep!(view(x, :, i), g.surfaces[i], g.lnf[k+1, i], dlnf, t0, t1, h, view(zc, :, i))
        end
        while j <= length(g.obsCols) && g.obsSteps[j] == k
            for i in 1:n
                @views buf.S[1:rows, g.obsCols[j], i] .= exp.(x[:, i])
            end
            j += 1
        end
    end
    for col in g.zeroCols, i in 1:n
        @views buf.S[1:rows, col, i] .= g.spots[i]
    end
    return buf
end

pathDiscount(g::LVPathGen, x, ix, t, T) = discountFactor(g.disc, T)

# ============================================================
# Lognormal assets, deterministic volatility term structure, optional Hull-White short rate
# ============================================================

"""
    HullWhite1F(a, σ, curve)

Short rate r(t) = x(t) + phi(t) with dx = -a x dt + σ dW_r, x(0) = 0, and phi fitted to the discount curve, so the
expected discount factor to T is discountFactor(curve, T). a = 0 is the Ho-Lee model.
"""
struct HullWhite1F{T,C}
    a::T
    σ::T
    curve::C
end
HullWhite1F(a, σ, curve) = HullWhite1F(promote(a, σ)..., curve)

# Integrals of the Ornstein-Uhlenbeck kernel over a step of length h, stable for a small mean reversion.
#   B  = (1 - exp(-a h)) / a                 B2 = (1 - exp(-2 a h)) / (2 a)
#   G1 = (h - B) / a      G2 = (B - B2) / a   G3 = (h - 2 B + B2) / a^2
function _hwKernel(a, h)
    u = a * h
    if abs(u) < 1e-3
        B = h * (1 - u / 2 + u^2 / 6 - u^3 / 24)
        B2 = h * (1 - u + 2u^2 / 3 - u^3 / 3)
        G1 = h^2 * (1 / 2 - u / 6 + u^2 / 24 - u^3 / 120)
        G2 = h^2 * (1 / 2 - u / 2 + 7u^2 / 24 - u^3 / 8)
        G3 = h^3 * (1 / 3 - u / 4 + 7u^2 / 60 - u^3 / 24)
    else
        B = -expm1(-u) / a
        B2 = -expm1(-2u) / (2a)
        G1 = (h - B) / a
        G2 = (B - B2) / a
        G3 = (h - 2B + B2) / a^2
    end
    return B, B2, G1, G2, G3
end

# variance of the integral of x from t to T, given x(t)
_hwV(rate::HullWhite1F, h) = rate.σ^2 * _hwKernel(rate.a, h)[5]

struct GaussianPathGen{T,R,C} <: PathGen
    spots::Vector{T}
    dates::Vector{Float64}
    zeroCols::Vector{Int}
    obsCols::Vector{Int}
    steps::Vector{Float64}       # the positive dates
    lnDet::Matrix{T}             # steps x assets: log forward - total variance / 2 (+ variance of the rate integral / 2)
    L::Vector{Matrix{T}}         # per step, Cholesky factor of the covariance of (x, ∫x, then the assets' diffusions)
    eA::Vector{T}                # per step, exp(-a h)
    Bh::Vector{T}                # per step, B(h)
    rate::R                      # HullWhite1F or nothing
    disc::C
    lnP0::Vector{T}              # per date, log P(0, t) and V(0, t) / 2 (the variance of the integral of x): the
    halfV0::Vector{T}            # discount factor of a payment on an observation date without kernel evaluations
    nf::Int                      # normals per step
    withBB::Bool
    nd::Int
end

"""
    gaussianPathGen(spots, dates, lnForward, totalVariance, correlation; rate=nothing, rateCorrelation=zeros, disc,
                    withBB=false)

Lognormal assets observed exactly on `dates`. `lnForward(i, t)` is the log forward of asset i and
`totalVariance(i, t)` its total variance to t (nondecreasing). With `rate = HullWhite1F(a, σ, curve)` the short rate is
stochastic, `rateCorrelation[i]` is the correlation of asset i with the rate, and the forwards must be
S_i(0) exp(-q_i t) / P(0, t) for the P of the rate curve. Without the bridge the normal f of step k is the dimension
(k - 1) * nf + f, where the factors are x, ∫x (with a rate), then the assets. With the bridge, factor f reads the
dimensions (f - 1) * nSteps + 1, ..., f * nSteps.
"""
function gaussianPathGen(spots::AbstractVector, dates, lnForward, totalVariance, correlation::AbstractMatrix;
    rate=nothing, rateCorrelation=zeros(length(spots)), disc, withBB::Bool=false)
    n = length(spots)
    size(correlation) == (n, n) || throw(ArgumentError("the correlation matrix must be nAssets x nAssets"))
    d = _checkDates(dates)
    zeroCols, obsCols = _split(d)
    isempty(obsCols) && throw(ArgumentError("no positive observation date"))
    steps = d[obsCols]
    m = length(steps)
    w = [totalVariance(i, t) for t in steps, i in 1:n]
    lnF = [lnForward(i, t) for t in steps, i in 1:n]
    T = promote_type(eltype(w), eltype(lnF), eltype(spots), eltype(correlation),
        rate === nothing ? Float64 : promote_type(typeof(rate.a), typeof(rate.σ), eltype(rateCorrelation)))
    nr = rate === nothing ? 0 : 2
    nf = n + nr
    lnDet = Matrix{T}(undef, m, n)
    L = Vector{Matrix{T}}(undef, m)
    eA = Vector{T}(undef, m)
    Bh = Vector{T}(undef, m)
    tp = 0.0
    wp = zeros(T, n)
    for k in 1:m
        h = steps[k] - tp
        dw = [w[k, i] - wp[i] for i in 1:n]
        any(<(0), dw) && throw(ArgumentError("the total variance must not decrease"))
        sv = sqrt.(dw ./ h)                     # volatility of each asset over the step
        C = zeros(T, nf, nf)
        for i in 1:n, j in 1:n
            C[nr+i, nr+j] = correlation[i, j] * sv[i] * sv[j] * h
        end
        if rate === nothing
            eA[k], Bh[k] = one(T), zero(T)
            for i in 1:n
                lnDet[k, i] = lnF[k, i] - w[k, i] / 2
            end
        else
            a, s = rate.a, rate.σ
            B, B2, G1, G2, G3 = _hwKernel(a, h)
            eA[k], Bh[k] = exp(-a * h), B
            C[1, 1] = s^2 * B2
            C[2, 2] = s^2 * G3
            C[1, 2] = C[2, 1] = s^2 * G2
            for i in 1:n
                C[1, 2+i] = C[2+i, 1] = rateCorrelation[i] * s * sv[i] * B
                C[2, 2+i] = C[2+i, 2] = rateCorrelation[i] * s * sv[i] * G1
                lnDet[k, i] = lnF[k, i] - w[k, i] / 2 + _hwV(rate, steps[k]) / 2
            end
        end
        L[k] = _choleskyLower(C)
        tp = steps[k]
        wp .= w[k, :]
    end
    lnP0 = T[log(discountFactor(disc, t)) for t in d]
    halfV0 = rate === nothing ? zeros(T, length(d)) : T[_hwV(rate, t) / 2 for t in d]
    return GaussianPathGen(collect(T, spots), d, zeroCols, obsCols, steps, lnDet, L, eA, Bh, rate, disc, lnP0, halfV0, nf,
        withBB, nf * m)
end

"""
    gaussianPathGen(models, spots, correlation, dates; rate=nothing, rateCorrelation, withBB=false)

From `ConstantBlackModel` or `TSBlackModel` assets: the at-the-money forward total variance of each model, and its
forward. Payments are discounted with the rate curve, or the discount curve of the first model.
"""
function gaussianPathGen(models::AbstractVector, spots::AbstractVector, correlation::AbstractMatrix, dates; rate=nothing,
    rateCorrelation=zeros(length(spots)), withBB::Bool=false)
    lnF(i, t) = logForward(models[i], log(spots[i]), t)
    w(i, t) = varianceByLogmoneyness(models[i], 0.0, t) * t
    disc = rate !== nothing ? rate.curve : _modelCurve(models[1])
    return gaussianPathGen(spots, dates, lnF, w, correlation; rate=rate, rateCorrelation=rateCorrelation, disc=disc, withBB=withBB)
end
_modelCurve(m::TSBlackModel) = m.discountCurve
_modelCurve(m::ConstantBlackModel) = ConstantRateCurve(m.r)

"""
    blackPathGen(spots, vols, r, q, correlation, dates; rate=nothing, rateCorrelation, withBB=true)

Flat volatilities, a flat rate r (or the curve of `rate`) and dividend yields q, in any number type: for sensitivities.
With Sobol' numbers the Brownian bridge (the default) reduces the error of most products; withBB=false steps in time.
"""
function blackPathGen(spots::AbstractVector, vols::AbstractVector, r, q::AbstractVector, correlation::AbstractMatrix, dates;
    rate=nothing, rateCorrelation=zeros(length(spots)), withBB::Bool=true)
    disc = rate !== nothing ? rate.curve : ConstantRateCurve(r)
    lnF(i, t) = log(spots[i]) - q[i] * t - log(discountFactor(disc, t))
    w(i, t) = vols[i]^2 * t
    return gaussianPathGen(spots, dates, lnF, w, correlation; rate=rate, rateCorrelation=rateCorrelation, disc=disc, withBB=withBB)
end

function newScratch(g::GaussianPathGen{T}, rows::Int) where {T}
    n = length(g.spots)
    m = length(g.steps)
    bb = g.withBB ? BrownianBridgeConstruction(g.steps) : nothing
    caches = g.withBB ? [BBCache{Int,Vector{Float64}}(ceil(Int, log2(m + 1)) * 4) for _ in 1:g.nf] : nothing
    return (Matrix{Float64}(undef, rows, g.nf), zeros(T, rows), zeros(T, rows), Matrix{T}(undef, rows, n), bb, caches)
end

fillScratch!(buf::PathBuffer, g::GaussianPathGen, scratch, rng, start::Int, rows::Int) =
    _fillGaussian!(buf, g, scratch, rng, start, rows)

function _fillGaussian!(buf::PathBuffer{T}, g::GaussianPathGen, scratch, rng, start::Int, rows::Int) where {T}
    z, x, ix, Y, bb, caches = scratch
    _resetBB!(caches)
    n = length(g.spots)
    m = length(g.steps)
    nf = g.nf
    nr = nf - n
    fill!(x, zero(eltype(x)))
    fill!(ix, zero(eltype(ix)))
    fill!(Y, zero(eltype(Y)))
    tp = 0.0
    for k in 1:m
        h = g.steps[k] - tp
        for f in 1:nf
            zf = view(z, :, f)
            if g.withBB
                transformByDim!(bb, DimOffsetSeq(rng, (f - 1) * m), start, k, zf, caches[f])
                zf ./= sqrt(h)
            else
                d = (k - 1) * nf + f
                skipTo!(rng, d, start, rows)
                nextn!(rng, d, zf)
            end
        end
        Lk = g.L[k]
        col = g.obsCols[k]
        eA, Bh = g.eA[k], g.Bh[k]
        # column by column, so the loops over the rows vectorize
        if nr == 2
            l11, l21, l22 = Lk[1, 1], Lk[2, 1], Lk[2, 2]
            @inbounds @simd for r in 1:rows
                ix[r] += x[r] * Bh + l21 * z[r, 1] + l22 * z[r, 2]
                x[r] = x[r] * eA + l11 * z[r, 1]
                buf.X[r, col] = x[r]
                buf.IX[r, col] = ix[r]
            end
        end
        for i in 1:n
            f = nr + i
            for j in 1:f
                l = Lk[f, j]
                @inbounds @simd for r in 1:rows
                    Y[r, i] += l * z[r, j]
                end
            end
            c = g.lnDet[k, i]
            @inbounds @simd for r in 1:rows
                buf.S[r, col, i] = exp(c + ix[r] + Y[r, i])
            end
        end
        tp = g.steps[k]
    end
    for col in g.zeroCols
        for i in 1:n
            @views buf.S[1:rows, col, i] .= g.spots[i]
        end
        @views buf.X[1:rows, col] .= 0
        @views buf.IX[1:rows, col] .= 0
    end
    return buf
end

# D(0, t) P(t, T) given x(t) and the integral ix of x to t:
#   P(0, T) exp(-ix - B(T - t) x + V(t, T) / 2 - V(0, T) / 2), V(t, T) the variance of the integral of x over [t, T]
# With j, the index of t in the generator's dates (known to the caller): a payment on that date reads the tables.
pathDiscount(g::PathGen, x, ix, t, T, j::Int) = pathDiscount(g, x, ix, t, T)
pathDiscount(g::GaussianPathGen{T,Nothing}, x, ix, t, T2) where {T} = discountFactor(g.disc, T2)
pathDiscount(g::GaussianPathGen{T,Nothing}, x, ix, t, T2, j::Int) where {T} = discountFactor(g.disc, T2)
@inline function pathDiscount(g::GaussianPathGen, x, ix, t, T2, j::Int)
    t == T2 && return @inbounds exp(g.lnP0[j] - ix - g.halfV0[j])
    return pathDiscount(g, x, ix, t, T2)
end
function pathDiscount(g::GaussianPathGen, x, ix, t, T2)
    rate = g.rate
    B = _hwKernel(rate.a, T2 - t)[1]
    return discountFactor(rate.curve, T2) * exp(-ix - B * x + (_hwV(rate, T2 - t) - _hwV(rate, T2)) / 2)
end

# ============================================================
# Exponential Levy models: exact increments between the dates
# ============================================================
#
# S(t) = F(0, t) exp(X(t)), X a Levy process with E exp(X(t)) = 1 given by its characteristic function (CharFuncPricing).
# The increment of X between two dates is drawn from its distribution function, tabulated once per distinct interval
# length by the Fourier-cosine series of the density on [a, b]:
#   F(x) = (x - a) / (b - a) + 2 sum_{k>=1} Re(phi(u_k) e^{-i u_k a}) sin(u_k (x - a)) / (k pi),   u_k = k pi / (b - a),
# made non-decreasing from 0 to 1, and inverted by linear interpolation. The tabulated law is exactly a martingale: the
# log of its mean exponential is removed from each increment. One uniform per interval (dimension k for interval k).

struct LevyTable
    x::Vector{Float64}     # increments, increasing
    F::Vector{Float64}     # their distribution function, from 0 to 1
    mcorr::Float64         # log E exp(X) of the tabulated law
end

struct LevyPathGen{CF,C} <: PathGen
    cf::CF
    spots::Vector{Float64}
    dates::Vector{Float64}
    zeroCols::Vector{Int}
    obsCols::Vector{Int}
    lnf::Vector{Float64}           # log forward at the positive dates
    tables::Vector{LevyTable}      # per interval between the positive dates (from 0 for the first)
    disc::C
    nd::Int
end

"""
    levyPathGen(cf, spot, dates; driftCurve=ConstantRateCurve(0.0), discountCurve=driftCurve, nTerms=4096,
                nPoints=8192, L=12, bounds=nothing)

Paths of the exponential Levy model of the characteristic function `cf` (for example `DefaultCharFunc(CGMYParams(...))`)
on `dates`, exact in law at the dates. `bounds(τ)` gives the truncation interval [a, b] of an increment over τ; by
default c1 ± L sqrt(c2 + sqrt(c4)) from the cumulants of the characteristic function. Float64 only.
"""
function levyPathGen(cf, spot::Real, dates; driftCurve=ConstantRateCurve(0.0), discountCurve=driftCurve, nTerms::Int=4096,
    nPoints::Int=8192, L::Real=12, bounds=nothing)
    d = _checkDates(dates)
    zeroCols, obsCols = _split(d)
    positive = d[obsCols]
    isempty(positive) && throw(ArgumentError("no positive observation date"))
    τs = diff(vcat(0.0, positive))
    cache = Dict{Float64,LevyTable}()
    tables = [get!(() -> _levyTable(cf, τ, bounds === nothing ? _levyBounds(cf, τ, L) : bounds(τ), nTerms, nPoints), cache, τ)
              for τ in τs]
    lnf = [log(spot) - log(discountFactor(driftCurve, t)) for t in positive]
    return LevyPathGen(cf, [Float64(spot)], d, zeroCols, obsCols, lnf, tables, discountCurve, length(positive))
end
pathDiscount(g::LevyPathGen, x, ix, t, T) = discountFactor(g.disc, T)

# cumulants c1, c2, c4 from the log characteristic function psi(u) = i u c1 - u^2 c2 / 2 + u^4 c4 / 24 + ...
function _levyBounds(cf, τ, L)
    ψ(u) = CharFuncPricing.evaluateLogCharFunc(cf, u, τ)
    h0 = 1e-4
    c2 = max(-2 * real(ψ(h0)) / h0^2, 1e-16)
    h = 0.05 / sqrt(c2)
    c1 = imag(ψ(h0)) / h0
    c4 = max(2 * (real(ψ(2h)) - 4 * real(ψ(h))) / h^4, 0.0)       # psi(2h) - 4 psi(h) = c4 h^4 / 2 + O(h^6)
    w = L * sqrt(c2 + sqrt(c4))
    return (c1 - w, c1 + w)
end

function _levyTable(cf, τ, (a, b), nTerms::Int, nPoints::Int)
    x = collect(range(a, b, length=nPoints))
    F = (x .- a) ./ (b - a)
    θ = π .* (x .- a) ./ (b - a)
    rot = cis.(θ)                  # e^{i θ_j}, the sines by rotation
    e = ones(ComplexF64, nPoints)
    for k in 1:nTerms
        u = k * π / (b - a)
        A = real(exp(CharFuncPricing.evaluateLogCharFunc(cf, u, τ) - im * u * a))
        c = 2 * A / (k * π)
        @inbounds for j in 1:nPoints
            e[j] *= rot[j]
            F[j] += c * imag(e[j])
        end
    end
    accumulate!(max, F, clamp.(F, 0.0, 1.0))
    F .= (F .- F[1]) ./ (F[end] - F[1])
    m = 0.0                         # E exp(X): X linear in the uniform on each cell
    for j in 1:nPoints-1
        dF = F[j+1] - F[j]
        dF > 0 || continue
        dx = x[j+1] - x[j]
        m += dF * (abs(dx) > 1e-14 ? (exp(x[j+1]) - exp(x[j])) / dx : exp(x[j]))
    end
    return LevyTable(x, F, log(m))
end

@inline function _levyDraw(t::LevyTable, u::Float64)
    F, x = t.F, t.x
    j = clamp(searchsortedlast(F, u), 1, length(F) - 1)
    while j < length(F) - 1 && F[j+1] == F[j]
        j += 1
    end
    dF = F[j+1] - F[j]
    return (dF > 0 ? x[j] + (u - F[j]) / dF * (x[j+1] - x[j]) : x[j]) - t.mcorr
end

newScratch(g::LevyPathGen, rows::Int) = (Vector{Float64}(undef, rows), Vector{Float64}(undef, rows))
function fillScratch!(buf::PathBuffer, g::LevyPathGen, scratch, rng, start::Int, rows::Int)
    u, X = scratch
    fill!(X, 0.0)
    for k in eachindex(g.tables)
        skipTo!(rng, k, start, rows)
        next!(rng, k, view(u, 1:rows))
        t = g.tables[k]
        col = g.obsCols[k]
        @inbounds for r in 1:rows
            X[r] += _levyDraw(t, u[r])
            buf.S[r, col, 1] = exp(g.lnf[k] + X[r])
        end
    end
    for col in g.zeroCols
        @views buf.S[1:rows, col, 1] .= g.spots[1]
    end
    return buf
end

# ============================================================
# Library payoffs (MCPayoff) on the paths of a generator
# ============================================================

# Values of the payoff on the paths start+1..start+nSim (one block), the generator on the payoff's dates, discounted by df.
function _payoffValues(g::PathGen, payoff, rng, start::Int, nSim::Int, df)
    buf = pathBuffer(g, nSim)
    fillPaths!(buf, g, pathWorkspace(g), rng, start, nSim)
    T = numberType(g)
    dimOut = dimensionOut(payoff)[1]
    vals = dimOut == 1 ? zeros(T, nSim) : zeros(T, dimOut, nSim)
    _finalize_payoffs!(vals, payoff, view(buf.S, :, :, 1), df, nSim)
    # paid at the last date: the likelihood ratio weight of the whole path (1, with the score as derivative)
    lw = view(buf.LW, :, size(buf.LW, 2))
    vals isa AbstractVector ? (vals .*= lw) : (vals .*= transpose(lw))
    return vals
end
_meanStdErr(v::AbstractVector) = (m = sum(v) / length(v); (m, sqrt(sum(abs2, v .- m) / (length(v) - 1)) / sqrt(length(v))))
function _meanStdErr(v::AbstractMatrix)
    n = size(v, 2)
    m = vec(sum(v; dims=2)) ./ n
    return m, [sqrt(sum(abs2, v[k, :] .- m[k]) / (n - 1) / n) for k in eachindex(m)]
end

# ============================================================
# Statistics from the sums of blocks
# ============================================================

"""
    convergenceFromBlocks(s1, s2, rows; minSamples=2^7)

Estimates of the mean and its standard error on the first paths, from the sum `s1[b]` and the sum of squares `s2[b]`
of the values of each block, `rows[b]` the paths of block b, in block order. The estimates are given at the first
block boundaries past each power of two from `minSamples`, and on all the paths.
"""
function convergenceFromBlocks(s1::AbstractVector, s2::AbstractVector, rows::AbstractVector{Int}; minSamples::Int=2^7)
    means, stderrs, samples = Float64[], Float64[], Int[]
    a1 = a2 = 0.0
    n = 0
    next = minSamples
    nb = length(s1)
    for b in 1:nb
        a1 += s1[b]
        a2 += s2[b]
        n += rows[b]
        if n >= next || b == nb
            mu = a1 / n
            push!(means, mu)
            push!(stderrs, n > 1 ? sqrt(max(a2 / n - mu^2, 0.0) / (n - 1)) : NaN)
            push!(samples, n)
            while next <= n
                next *= 2
            end
        end
    end
    return MCConvergenceResult(means, stderrs, samples)
end
