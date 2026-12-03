using Statistics
using LinearAlgebra
import AQFED.TermStructure: ConstantBlackModel, TSBlackModel, discountFactor, forward, logForward, varianceByLogmoneyness

export simulateLongstaffSchwartz, simulateLongstaffSchwartzIter, ndims
export NormalEquations, ExerciseRule, fitExercise, continuationValue, exercises, simulateEarlyExercise

function ndims(models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}}, specificTimes::Vector{Float64}, timestepSize::Float64)
    genTimes = pathgenTimes(models[1], specificTimes, timestepSize)
    return (length(genTimes) - 1) * length(models)
end

function ndims(models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}}, config::GridConfig)
    return (length(config.genTimes) - 1) * length(models)
end

function ndims(model::Union{ConstantBlackModel, TSBlackModel}, config::GridConfig)
    return length(config.genTimes) - 1
end

# ============================================================
# Least squares Monte Carlo (Longstaff-Schwartz): the engine
# ============================================================
#
# The engine knows nothing of the product or of the model. On each of the K exercise dates, a training path p gives
#   I[p, k]     the exercise value, in time 0 units (discounted)
#   B[p, k, :]  the regression variables
#   A[p, k]     the time 0 value of the other cash flows of the product paid up to date k (0 for a plain Bermudan)
#   Aend[p]     the time 0 value of all the other cash flows
# fitExercise regresses, date by date backwards, the continuation value on the regression variables. The holder
# exercises on date k when the exercise value is positive and at least the regressed continuation value
# (exercises(rule, k, ex, basis)). simulateEarlyExercise runs the training and the pricing paths over self-scheduled
# blocks: the pricing paths are out of sample, each stops at its first exercise.

"""
    NormalEquations()

Least squares by the normal equations: X'X and X'y are summed over chunks of rows on all threads, then solved by
Cholesky. The fastest regression of `fitExercise` for many training paths and few regression variables.
"""
struct NormalEquations <: RegressionMethod end

function _regressRows(::NormalEquations, B, k, y, rows::Vector{Int}, nb::Int)
    T = eltype(B)
    nT = max(1, min(Threads.nthreads(), length(rows) ÷ 1024))
    XtX = [zeros(T, nb, nb) for _ in 1:nT]
    Xty = [zeros(T, nb) for _ in 1:nT]
    Threads.@threads :static for c in 1:nT
        G, h = XtX[c], Xty[c]
        for j in ((c-1)*length(rows)÷nT+1):(c*length(rows)÷nT)
            p = rows[j]
            for a in 1:nb
                ba = B[p, k, a]
                h[a] += ba * y[p]
                for b in 1:a
                    G[a, b] += ba * B[p, k, b]
                end
            end
        end
    end
    # (new names: assigning G or h out here would make the tasks above share one captured variable)
    XtXs, Xtys = sum(XtX), sum(Xty)
    for a in 1:nb, b in a+1:nb
        XtXs[a, b] = XtXs[b, a]
    end
    C = cholesky(Symmetric(XtXs, :L); check=false)
    return issuccess(C) ? C \ Xtys : pinv(Symmetric(XtXs, :L)) * Xtys
end
function _regressRows(method::RegressionMethod, B, k, y, rows::Vector{Int}, nb::Int)
    X = Matrix{eltype(B)}(undef, length(rows), nb)
    for (j, p) in enumerate(rows), l in 1:nb
        X[j, l] = B[p, k, l]
    end
    return regress(method, X, y[rows]).beta
end

"""
    ExerciseRule(coefs, exactLast)

The exercise rule fitted by `fitExercise`: the regression coefficients of the continuation value on each exercise
date; with `exactLast`, nothing is paid after the last date, so its continuation value is zero.
"""
struct ExerciseRule{T}
    coefs::Vector{Vector{T}}
    exactLast::Bool
end

@inline function continuationValue(rule::ExerciseRule, k::Int, basis)
    (k == length(rule.coefs) && rule.exactLast) && return 0.0
    c = rule.coefs[k]
    cv = zero(eltype(c))
    for l in eachindex(c)
        cv += basis[l] * c[l]
    end
    return cv
end
# The holder exercises when the exercise value is positive and at least the continuation value.
@inline exercises(rule::ExerciseRule, k::Int, ex, basis) = ex > 0 && ex >= continuationValue(rule, k, basis)

"""
    fitExercise(I, B, A, Aend; regMethod=NormalEquations(), useAllPaths=false, isTsitsiklisVanRoy=false)

Backward induction on the training paths (see the engine above). The continuation of date k is the value from date
k + 1 on plus the other cash flows between the two dates. The regression of date k uses the paths with a positive
exercise value, or all paths with `useAllPaths`. With `isTsitsiklisVanRoy` (approximate value iteration, Tsitsiklis and
Van Roy 2001), the value of a path that continues is the regressed continuation value instead of its realized value,
on the paths of the regression (the others keep their realized value).
"""
# value at date k of a path that does not exercise: the regressed continuation where the regression applies (with
# `regressed`), else the realized continuation
@inline _keepValue(regressed::Bool, e, cv, cont, useAllPaths::Bool) = regressed && (e > 0 || useAllPaths) ? cv : cont

# Tsitsiklis-Van Roy value of one path (row 1 of I, B, A) under the fitted rule: the backward recursion with the
# regressed continuation, plus the other cash flows paid up to the first date. Not a lower bound.
function _regressedValue(rule::ExerciseRule, I, B, A, aend, useAllPaths::Bool)
    K = size(I, 2)
    V = zero(eltype(I))
    for k in K:-1:1
        cont = k == K ? aend - A[1, K] : V + (A[1, k+1] - A[1, k])
        e = I[1, k]
        if k == K && rule.exactLast
            V = e > 0 ? e : cont
        else
            cv = continuationValue(rule, k, view(B, 1, k, :))
            V = (e > 0 && e >= cv) ? e : _keepValue(true, e, cv, cont, useAllPaths)
        end
    end
    return A[1, 1] + V
end

function fitExercise(I::AbstractMatrix{T}, B::AbstractArray{T,3}, A::AbstractMatrix{T}, Aend::AbstractVector{T};
    regMethod::RegressionMethod=NormalEquations(), useAllPaths::Bool=false, isTsitsiklisVanRoy::Bool=false) where {T}
    n, K, nb = size(I, 1), size(I, 2), size(B, 3)
    coefs = Vector{Vector{T}}(undef, K)
    V = Vector{T}(undef, n)
    cont = [Aend[p] - A[p, K] for p in 1:n]
    exactLast = all(iszero, cont)                   # nothing after the last date: its continuation is known (zero)
    for k in K:-1:1
        if k < K
            @inbounds for p in 1:n
                cont[p] = V[p] + (A[p, k+1] - A[p, k])
            end
        end
        exact = k == K && exactLast
        rows = [p for p in 1:n if I[p, k] > 0 || useAllPaths]
        coefs[k] = exact || length(rows) < nb ? zeros(T, nb) : _regressRows(regMethod, B, k, cont, rows, nb)
        rule = ExerciseRule(coefs, exactLast)
        @inbounds for p in 1:n
            if exact
                V[p] = I[p, k] > 0 ? I[p, k] : cont[p]
            else
                cv = continuationValue(rule, k, view(B, p, k, :))
                V[p] = (I[p, k] > 0 && I[p, k] >= cv) ? I[p, k] :
                       _keepValue(isTsitsiklisVanRoy, I[p, k], cv, cont[p], useAllPaths)
            end
        end
    end
    return ExerciseRule(coefs, exactLast)
end

"""
    simulateEarlyExercise(nPaths, nTrain, K, nb; newBuffer, fillBlock!, trainPath!, pricePath, block=4096,
                          nT=Threads.nthreads(), regMethod, useAllPaths, isTsitsiklisVanRoy, estimator)

Least squares Monte Carlo on paths 1..nPaths of a sequence, by blocks of `block` paths on a fixed grid, taken from an
atomic counter by nT workers: the paths do not depend on the threads.
  newBuffer()                       the buffer of a worker (paths, scratch, random sequence)
  fillBlock!(buf, s, rows)          fills the paths s+1..s+rows
  trainPath!(I, B, A, p, buf, r)    the exercise data of row r of the block, training path p; returns Aend[p]
  pricePath(rule, buf, r)           the value of row r under the exercise rule (time 0 units)
The first nTrain paths train, they are stored on the exercise dates only (nTrain * K * (nb + 2) numbers). The others
are priced and not stored, by the estimator
  :policy   each path stops at its first exercise under the fitted rule (pricePath): a lower bound, up to noise
  :value    the backward recursion of the path with the regressed continuation values (trainPath! into the scratch of
            one path): the original estimator of Tsitsiklis and Van Roy, not a bound
The default is :value with isTsitsiklisVanRoy, :policy otherwise. Returns the mean, its standard error, and the sums of the values and of their squares per
block (block order, for convergenceFromBlocks).
"""
function simulateEarlyExercise(nPaths::Int, nTrain::Int, K::Int, nb::Int; newBuffer, fillBlock!, trainPath!, pricePath,
    block::Int=4096, nT::Int=Threads.nthreads(), regMethod::RegressionMethod=NormalEquations(), useAllPaths::Bool=false,
    isTsitsiklisVanRoy::Bool=false, estimator::Symbol=(isTsitsiklisVanRoy ? :value : :policy))
    2 <= nTrain < nPaths || throw(ArgumentError("need 2 <= nTrain < nPaths"))
    estimator in (:policy, :value) || throw(ArgumentError("estimator must be :policy or :value"))
    I = zeros(nTrain, K)
    B = zeros(nTrain, K, nb)
    A = zeros(nTrain, K)
    Aend = zeros(nTrain)
    function blocks(f, lo, hi)
        b0, b1 = (lo - 1) ÷ block + 1, cld(hi, block)
        counter = Threads.Atomic{Int}(b0 - 1)
        work = () -> begin
            buf = newBuffer()
            while (b = Threads.atomic_add!(counter, 1) + 1) <= b1
                s = (b - 1) * block
                rows = min(block, nPaths - s)
                fillBlock!(buf, s, rows)
                f(buf, s, rows)
            end
        end
        nT == 1 ? work() : foreach(wait, [Threads.@spawn(work()) for _ in 1:min(nT, b1 - b0 + 1)])
    end
    blocks(1, nTrain) do buf, s, rows
        for r in 1:min(rows, nTrain - s)
            Aend[s+r] = trainPath!(I, B, A, s + r, buf, r)
        end
    end
    rule = fitExercise(I, B, A, Aend; regMethod=regMethod, useAllPaths=useAllPaths, isTsitsiklisVanRoy=isTsitsiklisVanRoy)
    nBlocks = cld(nPaths, block)
    s1 = zeros(nBlocks)
    s2 = zeros(nBlocks)
    blocks(nTrain + 1, nPaths) do buf, s, rows
        a1 = a2 = 0.0
        Ip, Bp, Ap = zeros(1, K), zeros(1, K, nb), zeros(1, K)       # one path, for :value
        for r in max(1, nTrain - s + 1):rows
            v = if estimator === :policy
                pricePath(rule, buf, r)
            else
                aend = trainPath!(Ip, Bp, Ap, 1, buf, r)
                _regressedValue(rule, Ip, Bp, Ap, aend, useAllPaths)
            end
            a1 += v
            a2 += v^2
        end
        s1[s÷block+1] = a1
        s2[s÷block+1] = a2
    end
    m = nPaths - nTrain
    mu = sum(s1) / m
    se = sqrt(max(sum(s2) / m - mu^2, 0.0) * m / (m - 1) / m)
    # (a new name: a function-level `rows` would be captured, shared and raced on by the workers above)
    b0 = nTrain ÷ block + 1                         # the blocks that hold pricing paths
    pricingRows = [min(block, nPaths - (b - 1) * block) - max(0, nTrain - (b - 1) * block) for b in b0:nBlocks]
    return mu, se, s1[b0:end], s2[b0:end], pricingRows, rule
end

# ============================================================
# Bermudan payoffs of payoffs.jl on any path generator
# ============================================================

function _exerciseCols(g::PathGen, payoff)
    exCols = [findfirst(t -> abs(t - te) < 1e-8, observationDates(g)) for te in exerciseTimes(payoff)]
    any(isnothing, exCols) && throw(ArgumentError("the exercise times must be dates of the generator"))
    return Int.(exCols)
end

# exercise value of row r on exercise date k, discounted to time 0 (the conditional discount factor of the path for
# a stochastic rate), its regression variables written in reg
@inline function _exerciseValue(payoff, g, buf, exCols, spotVec, reg, r, k)
    j = exCols[k]
    for a in eachindex(spotVec)
        spotVec[a] = buf.S[r, j, a]
    end
    t = observationDates(g)[j]
    return evaluateEarlyExercise!(payoff, spotVec, reg) * pathDiscount(g, buf.X[r, j], buf.IX[r, j], t, t)
end

"""
    simulateLongstaffSchwartz(rng, g::PathGen, payoff::EarlyExerciseMCPayoff, nTraining, nSim; block=4096, nT=1,
                              regMethod=QRRegression(), useAllPaths=false, isTsitsiklisVanRoy=false, estimator)

Longstaff-Schwartz price and standard error of a Bermudan payoff on the paths of any generator whose dates hold the
exercise times: training paths 1..nTraining, pricing paths nTraining+1..nTraining+nSim of `rng`. With
`isTsitsiklisVanRoy`, the regression and, by default, the price are those of Tsitsiklis and Van Roy (the regressed
continuation values); `estimator=:policy` prices by the stopping rule instead (see simulateEarlyExercise). With nT > 1 each
worker reads a copy of `rng` positioned by skipTo!, so the sequence must support it (Sobol, Chacha, Philox).
"""
function simulateLongstaffSchwartz(rng, g::PathGen, payoff::EarlyExerciseMCPayoff, nTraining::Int, nSim::Int; kwargs...)
    mu, se = _simulateLS(rng, g, payoff, nTraining, nSim; kwargs...)
    return mu, se
end

function _simulateLS(rng, g::PathGen, payoff::EarlyExerciseMCPayoff, nTraining::Int, nSim::Int; block::Int=_LS_BLOCK,
    nT::Int=1, regMethod::RegressionMethod=QRRegression(), useAllPaths::Bool=false, isTsitsiklisVanRoy::Bool=false,
    estimator::Symbol=(isTsitsiklisVanRoy ? :value : :policy))
    exCols = _exerciseCols(g, payoff)
    K, nb, nA = length(exCols), regressionVariablesDimension(payoff), nassets(g)
    newBuffer = () -> (buf=pathBuffer(g, block), ws=pathWorkspace(g), rng=(nT == 1 ? rng : deepcopy(rng)),
        spotVec=zeros(nA), reg=zeros(nb))
    fillBlock! = (w, s, rows) -> fillPaths!(w.buf, g, w.ws, w.rng, s, rows)
    trainPath! = (I, B, A, p, w, r) -> begin
        for k in 1:K
            I[p, k] = _exerciseValue(payoff, g, w.buf, exCols, w.spotVec, view(B, p, k, :), r, k)
        end
        0.0
    end
    pricePath = (rule, w, r) -> begin
        for k in 1:K
            ex = _exerciseValue(payoff, g, w.buf, exCols, w.spotVec, w.reg, r, k)
            exercises(rule, k, ex, w.reg) && return ex
        end
        0.0
    end
    return simulateEarlyExercise(nTraining + nSim, nTraining, K, nb; newBuffer=newBuffer, fillBlock! = fillBlock!,
        trainPath! = trainPath!, pricePath=pricePath, block=block, nT=nT, regMethod=regMethod, useAllPaths=useAllPaths,
        isTsitsiklisVanRoy=isTsitsiklisVanRoy, estimator=estimator)
end

const _LS_BLOCK = 4096

# lognormal assets: the Gaussian generator on the exercise dates (exact, so timestepSize is not needed)
_lsGenerator(models, spots, correlation, payoff, withBB::Bool) =
    gaussianPathGen(models, spots, correlation, specificTimes(payoff); withBB=withBB)

_lsKeywords(regMethod, useAllPaths, isTsitsiklisVanRoy) =
    (regMethod=regMethod, useAllPaths=useAllPaths, isTsitsiklisVanRoy=isTsitsiklisVanRoy)

function simulateLongstaffSchwartz(
    rng,
    model::Union{ConstantBlackModel, TSBlackModel},
    spot::Float64,
    payoff::EarlyExerciseMCPayoff,
    nTraining::Int,
    nSim::Int,
    timestepSize::Float64;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false
)
    return simulateLongstaffSchwartz(rng, [model], [spot], ones(1, 1), payoff, nTraining, nSim, timestepSize;
        regMethod = regMethod, withBB = withBB, cacheSize = cacheSize, isAntithetic = isAntithetic)
end

function simulateLongstaffSchwartz(
    rng,
    models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}},
    spots::AbstractVector{T},
    correlation::AbstractMatrix{T},
    payoff::EarlyExerciseMCPayoff,
    config::GridConfig,
    nTraining::Int,
    nSim::Int;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false
) where {T}
    return simulateLongstaffSchwartz(rng, models, spots, correlation, payoff, nTraining, nSim, config.mindt;
        regMethod = regMethod, withBB = withBB, cacheSize = cacheSize, isAntithetic = isAntithetic)
end

function simulateLongstaffSchwartz(
    rng,
    models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}},
    spots::AbstractVector{T},
    correlation::AbstractMatrix{T},
    payoff::EarlyExerciseMCPayoff,
    nTraining::Int,
    nSim::Int,
    timestepSize::Float64;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false,
    useAllPaths::Bool = false,
    isTsitsiklisVanRoy::Bool = false
) where {T}
    g = _lsGenerator(models, spots, correlation, payoff, withBB)
    return simulateLongstaffSchwartz(rng, g, payoff, nTraining, nSim; _lsKeywords(regMethod, useAllPaths, isTsitsiklisVanRoy)...)
end

function simulateLongstaffSchwartzIter(
    rng,
    model::Union{ConstantBlackModel, TSBlackModel},
    spot::Float64,
    payoff::EarlyExerciseMCPayoff,
    nTraining::Int,
    nSim::Int,
    timestepSize::Float64;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false
)
    return simulateLongstaffSchwartzIter(rng, [model], [spot], ones(1, 1), payoff, nTraining, nSim, timestepSize;
        regMethod = regMethod, withBB = withBB, cacheSize = cacheSize, isAntithetic = isAntithetic)
end

function simulateLongstaffSchwartzIter(
    rng,
    models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}},
    spots::AbstractVector{T},
    correlation::AbstractMatrix{T},
    payoff::EarlyExerciseMCPayoff,
    config::GridConfig,
    nTraining::Int,
    nSim::Int;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false
) where {T}
    return simulateLongstaffSchwartzIter(rng, models, spots, correlation, payoff, nTraining, nSim, config.mindt;
        regMethod = regMethod, withBB = withBB, cacheSize = cacheSize, isAntithetic = isAntithetic)
end

# The same as simulateLongstaffSchwartz, with the convergence table of the pricing paths (at the block boundaries).
function simulateLongstaffSchwartzIter(
    rng,
    models::AbstractVector{<:Union{ConstantBlackModel, TSBlackModel}},
    spots::AbstractVector{T},
    correlation::AbstractMatrix{T},
    payoff::EarlyExerciseMCPayoff,
    nTraining::Int,
    nSim::Int,
    timestepSize::Float64;
    regMethod::RegressionMethod = QRRegression(),
    withBB::Bool = false,
    cacheSize::Int = 0,
    isAntithetic::Bool = false,
    useAllPaths::Bool = false,
    isTsitsiklisVanRoy::Bool = false,
    start::Int = 1,
    isRestart::Bool = true,
    block::Int = 1024
) where {T}
    g = _lsGenerator(models, spots, correlation, payoff, withBB)
    _, _, s1, s2, rows = _simulateLS(rng, g, payoff, nTraining, nSim; block=block,
        _lsKeywords(regMethod, useAllPaths, isTsitsiklisVanRoy)...)
    return convergenceFromBlocks(s1, s2, rows; minSamples=block)
end
