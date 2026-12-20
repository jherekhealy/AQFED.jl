using BSplines
import PPInterpolation
import PPInterpolation:PP,FIRST_DERIVATIVE,evaluateDerivative,C2,makeCubicPP,LinearAutoExtrapolation
#since PPInterpolation 0.8, the B-spline to piecewise polynomial conversion lives in its BSplines extension
bspp(args...) = Base.get_extension(PPInterpolation, :PPInterpolationBSplinesExt).bspp(args...)

#concrete PP types (PPInterpolation >= 0.8 stores the extrapolation; the constructors default to LinearAutoExtrapolation)
const FastPP{N,T,TX} = PP{N,T,TX,Vector{T},Matrix{T},Vector{TX},LinearAutoExtrapolation}
const CubicPP{T,TX} = FastPP{3,T,TX}
const QuadraticPP{T,TX} = FastPP{2,T,TX}

function Base.convert(::Type{FastPP{2,T,TX}}, spl::BSplines.Spline) where {T,TX}
    t = BSplines.knots(spl.basis)
    n = length(spl.basis) - 1
    a = zeros(T, n)
    b = zeros(T, n)
    c = zeros(T,( n - 1,1))
    x = spl.basis.breakpoints
    α = spl.coeffs
    for i = 1:n
        a[i] = (t[i+2] - t[i+1]) / (t[i+3] - t[i+1]) * (α[i+1] - α[i]) + α[i]
        b[i] = 2 * (α[i+1] - α[i]) / (t[i+3] - t[i+1])
        # if b[i] < zero(T)
        #     println(α, " ",t, " ",i)
        #     throw(DomainError("b negative"))
        # end
    end
    for i = 1:n-1
        c[i,1] = ((α[i+2] - α[i+1]) / (t[i+4] - t[i+2]) + (α[i] - α[i+1]) / (t[i+3] - t[i+1])) / (t[i+3] - t[i+2])
    end
    return PP(2,a, b, c, x)
end

# function Base.convert(::Type{CubicPP{T,TX}}, spl::BSplines.Spline) where {T,TX}
#     return Base.convert(PP{3,T,TX},spl)
# end
function Base.convert(::Type{FastPP{N,T,TX}}, spl::BSplines.Spline) where {N,T,TX}
        t = BSplines.knots(spl.basis)
        α = spl.coeffs
        n = length(α)
        breakA, coef, l = bspp(t, α, n, N+1)
        x = Vector(breakA)
        a = Vector(coef[1, :])
        b = Vector(coef[2, :])
        c = Matrix(coef[3:4, 1:l]')
        dx = (x[l+1] - x[l])
        a[l+1] = a[l] + dx * (b[l] + dx * (c[l, 1] + dx * (c[l, 2])))
        b[l+1] = b[l] + dx * (2 * c[l, 1] + dx * 3 * c[l, 2])
        return PP(N, a, b, c, x)
end

function changeSupport(pp::FastPP{3,T,TX}, xa::AbstractArray{TX})::FastPP{3,T,TX} where {N,T,TX}
#xa has same endpoints as x.
    ya = @. pp(xa)
return makeCubicPP(xa,ya,FIRST_DERIVATIVE, evaluateDerivative(pp,xa[1]),FIRST_DERIVATIVE,evaluateDerivative(pp,xa[end]),C2())
end

function insertKnots(pp::FastPP{3,T,TX}, za::AbstractArray{TX})::FastPP{3,T,TX} where {N,T,TX}
newPP = PP(N,T,TX,length(pp)+length(za))
newPP.a[ppIndex]=pp.a[ppIndex]
newPP.b[ppIndex]=pp.b[ppIndex]
newPP.c[ppIndex,:] = pp.c[ppIndex,:]

for (i,z) in enumerate(za)
    while (ppIndex < length(self.x) && (self.x[ppIndex] < z)) #Si[ppIndex]<=z<Si[ppIndex+1]  
        ppIndex += 1
        newIndex == ppIndex+i-1
        newPP.a[newIndex]=pp.a[ppIndex]
        newPP.b[newIndex]=pp.b[ppIndex]
        newPP.c[newIndex,:] = pp.c[ppIndex,:]
    end
    ppIndex -= 1
    ppIndex = min(max(ppIndex, 1), length(self.x) - 1)
    newIndex == ppIndex+i-1
    newPP.a[newIndex] = evaluatePiece(pp, ppIndex, z)
    newPP.b[newIndex] = evaluateDerivativePiece(pp, ppIndex, z)
    newPP.c[newIndex,1] = evaluateSecondDerivativePiece(pp, ppIndex, z)/2
    newPP.c[newIndex,2] = evaluateThirdDerivativePiece(pp, ppIndex, z)/6
end
return newPP
end