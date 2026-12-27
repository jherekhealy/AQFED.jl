#Stochastic collocation towards an exponential bspline and the normal density
#LEGACY: the single-slice method of Le Floc'h and Oosterlee (2019, Part II), kept for the README examples and tests.
#The same model (ln S a quadratic B-spline of Z, slopes piecewise linear, lognormal tails) is in logspline.jl
#(Collocation.LogSplineModel), parameterized by the slopes at the knots, fitted by sequential QP, with surfaces
#free of calendar arbitrage in vol/logspline_surface.jl. Prefer it for new work.
using Roots
import AQFED.Math: quadRootsReal, normcdf, normpdf, norminv, inv, ClosedTransformation, FitResult, LogisticTransformation
import AQFED.Black: blackScholesFormula, blackScholesVega, impliedVolatility
using LeastSquaresOptim
using BSplines
using SpecialFunctions


struct ExpBSplineCollocation{T,U}
    g::QuadraticPP{T,U} #a bspline, can I express price directly in terms of bspline basis?
    forward::U
end

function solvePositiveStrike(c::ExpBSplineCollocation{U,T}, expStrike)::Tuple{U,Int} where {U, T <: Number}
    #Note: specifying types above makes a drastic difference in performance
    pp = c.g
    n = length(pp.x)
    strike = log(expStrike)
   # println("logstrike ",strike, " ",pp.a)
    if strike <= pp.a[1] # is zero
        leftSlope = pp.b[1]
        return (strike - pp.a[1]) / leftSlope + pp.x[1], 0
    elseif strike >= pp.a[n]
        rightSlope = evaluateDerivativePiece(pp, n-1, pp.x[n]) #linear extrapolation a + b x-xn = strike
        return (strike - pp.a[n]) / rightSlope + pp.x[n], n
    end
    i = searchsortedfirst(pp.a, strike)  # x[i-1]<z<=x[i]
    if strike == pp.a[i]
        return pp.x[i], i
    end
    if i > 1
        i -= 1
    end
    return solveStrikeAt(pp,i,strike)
end




function priceEuropean(
    c::ExpBSplineCollocation{T,U},
    isCall::Bool,
    strike,
    forward,
    discountDf,
)::T where {T,U}
    ck, ckIndex = solvePositiveStrike(c, strike)
    #println("strike ", strike, " ",ck, " ",ckIndex)
    useForward = false
    if useForward || isCall
        valuef = hermiteIntegralBounded(c, ck, ckIndex)
        valuek = normcdf(-ck)
        callPrice = valuef - strike * valuek
        putPrice = -(forward - strike) + callPrice
        if isCall
            return callPrice * discountDf
        else
            return putPrice * discountDf
        end
    else #put
        integral = zero(ck)
        pp = c.g
        n = length(pp.x)
        if ck < pp.x[1]
            integral += firstMomentExtrapolationBounded(c, 1, -300.0, ck)
        else
            integral += firstMomentExtrapolationBounded(c, 1, -300.0, pp.x[1])
        end
        for j = 1:ckIndex-1
            integral += firstMomentBounded(c, j, pp.x[j], pp.x[j+1])
        end
        if ckIndex >= n
            integral += firstMomentExtrapolationBounded(c, n, pp.x[n], ck)
        elseif ckIndex >= 1
            integral += firstMomentBounded(c, ckIndex, pp.x[ckIndex], ck)
        end
        return strike * normcdf(ck) - integral
    end
end


function density(c::ExpBSplineCollocation{T,U}, strike::U)::U where {T, U <: Number}
    ck, ckIndex = solvePositiveStrike(c, strike)
    dp = evaluateDerivative(c.g, ck)
    an = normpdf(ck) / (dp * strike)
    return an
end


function adjustForward(lsc::ExpBSplineCollocation)
    theoForward = hermiteIntegral(lsc)
    lnTheo = log(theoForward)
    if isnan(lnTheo) || isinf(lnTheo)
        @debug string("inf forward ", theoForward, " ", lsc.g)
    else
     #    println("for ",theoForward)
        lnf = log(lsc.forward)
        lsc.g.a .+= lnf - lnTheo
    end
end

function hermiteIntegral(p::ExpBSplineCollocation{T,U})::T where {T,U}
    return hermiteIntegralBounded(p,-300.0, 1)
end


function firstMomentExtrapolationBounded(p::ExpBSplineCollocation{T,U}, i::Int, x0t, x1t)::T where {T,U}
    pp = p.g
    # i = length(pp.x) or i = 1
    x0 = pp.x[i]
    slope = evaluateDerivativePiece(pp, min(i,length(pp.x)-1),x0)
    a0 = pp.a[i] + x0 * (-slope)
    a1 = slope
    e = exp(a0 + a1^2 / 2)
    if isinf(e) || e == 0 || isnan(e)
        return zero(a0)
    end
    s = (x0 >= zero(x0t)) ? one(x0t) : -one(x0t)
    ndiff = (normcdf(s * (-x0t + a1)) - normcdf(s * (-x1t + a1)))
    if ndiff == zero(ndiff) #necessary for ForwardDiff
        return ndiff
    else
        return s * e * ndiff
    end
end

function firstMomentBounded(p::ExpBSplineCollocation{T,U}, i::Int, a::Union{U,T}, b::Union{U,T})::T where {T,U}
    pp = p.g
    x0 = pp.x[i]
    x1 = pp.x[i+1]
    x0t = max(a, x0)
    x1t = min(b, x1)
    c0 = pp.c[i,1]
    a0 = pp.a[i] + x0 * (-pp.b[i] + x0 * c0)
    a1 = pp.b[i] - 2 * x0 * c0
    a2 = c0
    return firstMomentExpQuadraticBounded(x0t, x1t, a0, a1, a2)
end
_finiteD(x::Real) = true
_finiteD(x::ForwardDiff.Dual) = all(isfinite, x.partials)
_finiteD(a::AbstractArray) = all(_finiteD, a)

function firstMomentExpQuadraticBounded(x0t, x1t, a0, a1, a2)
    if abs(x0t-x1t) < 100eps(x0t)
        return zero(x0t)
    end
    #a2 = min(0.49, a2)
    onec = -2a2+1
    lne = a0 + a1^2 / (2 * onec)
    if abs2(lne) > 100^2
        lne = one(x0t)*100^2
    end
    e = exp(lne)
    if iszero(e)
        return e
    elseif isinf(e) || isnan(e)
        return zero(onec)
    elseif abs(onec) < eps(one(onec))
        @assert _finiteD(e)
        return e * (x1t - x0t) / sqrt(2 * pi())
    elseif onec > zero(onec)
        sqrtonec = sqrt(onec)
        x0tt = (-x0t * sqrtonec + a1 / sqrtonec)
        x1tt = (-x1t * sqrtonec + a1 / sqrtonec)
        s = (x0tt >= zero(x0tt)) ? -one(x0tt) : one(x0tt)
        # if abs(x0tt) > 20 && abs(x1tt) > 20
        #     return zero(x0tt)
        # end
        ndiff = normcdf(s * x0tt) - normcdf(s * x1tt)
        if ndiff == zero(ndiff) #necessary for ForwardDiff
            return ndiff
        else
            value = s * e * (ndiff) / sqrtonec
            #println("value ",value)
            @assert _finiteD(value)
            return value
        end
    else
        sqrtonec = sqrt(-onec)
        fip = x1t * sqrtonec + a1 / sqrtonec
        fi = x0t * sqrtonec + a1 / sqrtonec
        s = (fi >= zero(fi)) ? one(x0t) : -one(x0t)
        useDawson = true
        if !useDawson
            ndiff = (erfi(-s * fi / sqrt(2)) - erfi(-s * fip / sqrt(2)))
            if ndiff == zero(ndiff) #necessary for ForwardDiff
                return ndiff
            else
                value = s * e * ndiff / (2 * sqrtonec)
      @assert _finiteD(value)
      
                if isinf(value) || isnan(value)
                    @debug string("naninfo line190 ", e, " ", fi, " ", fip, " ", sqrtonec)
                    #return zero(x0t)
                end
                return value
            end
        else
            ea = exp(-x0t^2 * onec / 2 + a1 * x0t + a0)
            if iszero(ea)
                return ea
            end
            ebma = exp(-(x1t^2 - x0t^2) * onec / 2 + a1 * (x1t - x0t))
            #  if isinf(ea) || isinf(ebma) || isnan(ea) || isnan(ebma)
            #     return zero(ea)
            # end
            erfb = dawson(-s * fip / sqrt(2)) * 2 / sqrt(pi)
            erfa = dawson(-s * fi / sqrt(2)) * 2 / sqrt(pi)
            ndiff = iszero(erfb) ? erfa : (erfa - ebma * erfb) #issue if ebma large and erfb small, derivative will be 0.
            if iszero(ndiff) #necessary for ForwardDiff
                return ndiff
            end
            fdif = s * ea * ndiff
            if iszero(fdif)
                return fdif
            end
            value = fdif / (2 * sqrtonec)
            if isnan(value) || isinf(value)
                @debug string("naninf line213 ", onec, " ", -x1t^2 * onec / 2 + a1 * x1t + a0, " a ",-x0t^2 * onec / 2 + a1 * x0t + a0," ea ", ea, " ", ebma, " dawson ", erfa, " ", erfb)
            end
            return value
        end
    end
end

function hermiteIntegralBounded(p::ExpBSplineCollocation{T,U}, ck, ckIndex::Int)::T where {T,U}
    pp = p.g
    n = length(pp.x)
    i = ckIndex
    if i > length(pp.x)
        i -= 1
    end
    integral = zero(ck)
    if ck <= pp.x[1]
        integral += firstMomentExtrapolationBounded(p, 1, ck, pp.x[1])
        i = 0
    elseif ck < pp.x[n] && i < n
        #include logck to x[i] with i-1 coeffs
        integral += firstMomentBounded(p, i, ck, pp.x[i+1])
    end
    for j = i+1:n-1
        integral += firstMomentBounded(p, j, pp.x[j], pp.x[j+1])
    end
    integral += firstMomentExtrapolationBounded(p, n, max(pp.x[n], ck), 300.0)
    if isnan(integral) || isinf(integral)
        @debug string(ck, " ", ckIndex, " inf integral ", p.g)
        throw(DomainError("infinite integral"))
    end
    return integral
end


function makeExpBSplineCollocationGuess(
    strikes::Vector{T},
    callPrices::Vector{T},
    weights::Vector{T},
    τ::T,
    forward::T,
    discountDf::T;
    size = 0,
    isFlat = false,
    extrapolationFactor = 1.25
) where {T}
    b = fitExpBSplineBachelier(strikes, callPrices, weights, τ, forward, discountDf, size = size, isFlat=isFlat, extrapolationFactor=extrapolationFactor)
end

function makeExpBSplineCollocation(
    strikes::Vector{T},
    callPrices::Vector{T},
    weights::Vector{T},
    τ::T,
    forward::T,
    discountDf::T;
    minSlope = 1e-4,
    penalty = 0.0,
    size = 0,
    rawFit = false,
    extrapolationFactor = 1.25,
    minSlopeKnots = minSlope, isFlatGuess=false
)::Tuple{ExpBSplineCollocation,FitResult} where {T} #return collocation and error measure
    strikesf, pricesf, weightsf = filterConvexPrices(
        strikes,
        callPrices ./ discountDf,
        weights,
        forward,
        tol = minSlope + sqrt(eps(one(minSlope)))    )
    (strikesk, pricesk, weightsk) = (minSlopeKnots == minSlope) ? (strikesf, pricesf, weightsf) : filterConvexPrices(
        strikes,
        callPrices ./ discountDf,
        weights,
        forward,
        tol = minSlopeKnots + sqrt(eps(one(minSlopeKnots))))

    isoc = makeExpBSplineCollocationGuess(strikesk, pricesk, weightsk, τ, forward, 1.0, size = size, isFlat=isFlatGuess, extrapolationFactor=extrapolationFactor)
    isoc, m =
        rawFit ? fit(isoc, strikes, callPrices, weights, forward, discountDf, minSlope = minSlope, penalty = penalty) :
        fit(isoc, strikesf, pricesf, weightsf, forward, discountDf, minSlope = minSlope, penalty = penalty)
    return isoc, m
end

using FastGaussQuadrature
function fitExpBSplineBachelier(strikes, prices, weights, τ, forward, discountDf; size::Int = 0, extrapolationFactor=1.25,slopeTolerance::Float64 = sqrt(eps(Float64)), isFlat = false)
    # need to use black because ys need to be > 0. xs < 0 ok.
    strikesf, pif, xf = makeXFromUndiscountedPrices(strikes, prices, slopeTolerance = slopeTolerance)
    #println("xf ",xf, strikesf)
    mindx = minimum(xf[2:end] - xf[1:end-1])
    if mindx < zero(xf[1])
        throw(DomainError(mindx, "dx negative, x is decreasing"))
    end

    local x::Vector{Float64}
    local n::Int
    if size == 0
        n = length(xf)
        x = copy(xf)
        #@. x[1:n-1] = xf[1:n-1]+xf[2:n])/2
        # x[1:n-1] = xf[1:n-1]
        x[n] = max(xf[end] * extrapolationFactor, 2.0)
        x[1] = min(xf[1]*extrapolationFactor,2.0)
        #x[1] = xf[2] - (xf[2] - xf[1]) / 2
    else
        n = max(size, 3) + 1
        #x = collect(range(min(xf[1], -3.0), stop = max(xf[end] * 1.0, 3.0), length = n))
        x = collect(range(min(xf[1]*extrapolationFactor, -2.0), stop = max(xf[end]*extrapolationFactor, 2.0), length = n))
    
        # for m=n:n*10
        #     xg = gausshermite(m)[1]
        #     x = filter(x -> x >= xf[1]*1.25 && x <= xf[end]*1.25, xg)
        #     if length(x) >= n
        #         break
        #     end
        # end
        n = length(x)
        # x = x .* (max(-xf[1] * 1.2, xf[end] * 1.2, 1.5) / x[end])
        # x = @. (xf[end]-xf[1])*1.1 / (x[end]-x[1]) * (x-x[1]) + xf[1]*1.1
        # x = collect(range(start=xf[1],stop=max(xf[end],1.5),length=n))
    end
    σ = if isFlat || size != 0
		m = length(strikes)
		i = findfirst(x -> x > forward, strikes)
		if i === nothing
			i = m
		elseif i == 1
			i = 2
		end
		price = (prices[i] * (forward - strikes[i-1]) + prices[i-1] * (strikes[i] - forward)) / (strikes[i] - strikes[i-1])
		strike = forward
		#bvol = Bachelier.bachelierImpliedVolatility(price, true, strike, τ, forward, discountDf)
		# isoc = IsotonicCollocation(Polynomials.Polynomial([sqrt(bvol * sqrt(τ))]), Polynomials.Polynomial([0.0]), forward)
		vol = impliedVolatility(true, price, forward, strike, τ, discountDf)
		vol * sqrt(τ) * ones(Float64, n)
	else
		map((k, price) -> impliedVolatility(true, price, forward, k, τ, discountDf) * sqrt(τ), strikesf, prices)
    end

    # println("x=", x, " ",length(x))
    a = @. (-σ^2 / 2  + log(forward) + σ * x)
    b = copy(σ)
    c = zeros(Float64, (n - 1, 1))
    pp = PP(2, a, b, c, x)
    isoc = ExpBSplineCollocation(pp, forward)
   #println(hermiteIntegral(isoc))
     adjustForward(isoc)
    return isoc
end

Base.length(p::ExpBSplineCollocation) = Base.length(p.g.x)
Base.broadcastable(p::ExpBSplineCollocation) = Ref(p)

using ForwardDiff

function fit(isoc::ExpBSplineCollocation{TZ,TX}, strikes, prices, weights, forward, discountDf; minSlope = 1e-8, penalty = 0.0) where {TZ,TX}
    iter = 0
    basis = BSplineBasis(3, isoc.g.x)
    t = BSplines.knots(basis)
    c = zeros(Float64, length(basis)) # = length x + 1
    spl = convert(BSplines.Spline, isoc.g)
    ct = zeros(Float64, length(spl.coeffs) - 1)
    minValue = max(1e-8 * (spl.coeffs[end] - spl.coeffs[1]), minSlope)
    maxValue = 2 * (spl.coeffs[end] - spl.coeffs[1])
    # println("initial coeffs ",spl.coeffs)
    #transform = ExpMinTransformation(minValue)
    transform = LogisticTransformation(minValue, maxValue)
    for i = 1:length(ct)
        ct[i] = inv(transform, min(max(spl.coeffs[i+1] - spl.coeffs[i], minValue), maxValue))
        # println(i, " ", spl.coeffs[i+1] - spl.coeffs[i]," ct ",ct[i])
    end
    function obj!(fvec, ct0::AbstractArray{T}) where {T}

        ct = @. transform(ct0)
        α = zeros(T, length(basis)) # = length x + 1
        α[1] = -sum(ct) #balance out theoretical forward such that it does not explode
        for i = 2:length(α)
            α[i] = ct[i-1] + α[i-1]
        end
        # println("iteration ",iter," ", ForwardDiff.value.(ct0))
        spl = BSplines.Spline(basis, α)
        pp = convert(QuadraticPP{T,TX}, spl)
        lsc = ExpBSplineCollocation(pp, forward)
        # println("lsc ",α)
        adjustForward(lsc)
        iter += 1
        n = length(strikes)
        @. fvec[1:n] = weights * (priceEuropean(lsc, true, strikes, forward, discountDf) - prices)

        if penalty > 0
             @. fvec[n+1:end] = ((1/lsc.g.b[2:end] - 1/lsc.g.b[1:end-1]) * penalty) #more appropriate if transform is unbounded > 0
            
            # return vcat(verr, vpen)
        else
            # return vcat(verr)
        end
        fvec
    end
    #     function obj!(fvec, x)
    #     fvec[:] = obj(x)
    #     fvec
    # end
#     cfg = ForwardDiff.JacobianConfig(obj, ct)
# function jac!(fvec, x)
#         fvec[:] = ForwardDiff.jacobian(obj, x, cfg)
#         #println("jac ",ForwardDiff.value.(fvec))
#         if isnan(ForwardDiff.value.(fvec[1]))
#             println("NaN in fvec for x ", x)
#         end
#         fvec
#     end
    # xerr = [0.39995341844904403, 0.5701199797586093, 0.5719276151194864, 0.5749687387719313, 0.5792870114145262, 0.5849459867261593, 0.5920318162549387, 0.6006571022625484, 0.6109662554578916, 0.6231428961116537, 0.637420114896599, 0.6540948511536501, 0.6735483718820394, 0.6962760710263824, 0.7229319988442942, 0.7543975847042282, 0.7918919014142847, 0.8373318965074066, 0.8941117058099329, 0.968128639742918, 1.0708664149833151, 1.2290358686740526, 1.528853236357424, 3.1467136183063698, 0.6495297531849857, 0.2032851901865146, 0.1649241311004164, 0.16488058052073906, 0.1945626540660544, 0.4238521533062266, 0.3181125312715509, 0.20542436305187858, 0.1820776017058426, 0.16554249062832802, 0.15359025795483686, 0.14744503512937399, 0.14343801501723907, 0.13812943948290135, 0.13187658168464514, 0.12548380500682077, 0.11896539357695363, 0.1132340096687979, 0.10887520969143545, 0.10616838922548384, 0.10466025306165908, 0.10356814434805951, 0.10255067548487518, 0.10182025744343283, 0.10145458270349705, 0.10093016161063079, 0.09983396460674955, 0.09814047452830171, 0.09601978776914528, 0.09376538827320721, 0.09175270079823829, 0.0903275648714271, 0.08961473802430946, 0.08937007223655123, 0.08926136226468968, 0.08902365495660793, 0.08855590378343575, 0.08796143487378127, 0.0874257083869379, 0.08698206005804007, 0.08658184258148705, 0.08616569498269007, 0.08573478298521706, 0.08531502458771066, 0.08496648156850824, 0.08477127394096373, 0.08483486149431202, 0.08511029161991776, 0.08549169345727906, 0.08587987096959282, 0.08622352366061321, 0.08651601223406952, 0.08677746695661273, 0.08701303156828352, 0.08722439396408083, 0.08741327232368615, 0.08758138688337708, 0.08773043542525312, 0.08786207262280761, 0.08797789320757941, 0.08807941878729295, 0.0881680880488771, 0.08824525001618294, 0.08831215999677243, 0.08836997783949553, 0.08841976812961458, 0.08846250196607737, 0.08849905999232086, 0.08853023638406257, 0.08855674353241154, 0.08857921719602688, 0.08859822193060779, 0.0886142566364226, 0.08862776009442899, 0.08863911638821935, 0.08864866013245495, 0.06267943175334381]
    # fvec = ForwardDiff.jacobian(obj, xerr, cfg)
    # if isnan(fvec[1])
    #     throw(DomainError(fvec[1]))
    # end
    # throw(DomainError(0))
    outlen = length(strikes)
    if penalty > 0
        outlen += length(isoc.g.b) - 1
    end
     fvec = zeros(Float64, outlen)
    fit = LeastSquaresOptim.optimize!(
        LeastSquaresProblem(x = ct, f! = obj!, autodiff = :forward,
        # g! = jac!, #useful to debug issue with ForwardDiff NaNs
        output_length = outlen),
        LevenbergMarquardt();
        iterations = 1024,
    )
    obj!(fvec,fit.minimizer)
    # _, fit = GaussNewton.optimize!(obj!, ct, fvec, autodiff = :forward)
    # fit = fsolve(obj!, jac!, ct, outlen; show_trace=false, method=:lm, tol=1e-8) #fit.x
    #println(iter, " fit ", fit,  #obj(fit.x))  #fit.f
    ct0 = fit.minimizer


    ct = @. transform(ct0)
    c[1] = -sum(ct)
    for i = 2:length(c)
        c[i] = ct[i-1] + c[i-1]
    end
    spl = BSplines.Spline(basis, c)
    pp = convert(QuadraticPP{TZ,TX}, spl)
    measure = fit.ssr #sqrt(sum(x -> x^2, fit.f)/length(fit.f)) #fit.ssr
    lsc = ExpBSplineCollocation(pp, forward)
    adjustForward(lsc)
    return lsc, FitResult(fit.ssr, iter, fit.minimizer, fvec, fit)
end
