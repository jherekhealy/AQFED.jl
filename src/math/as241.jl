export norminvAS241, norminvBSMS, norminv!

const SPLIT1 = 0.425
const SPLIT2 = 5.0
const CONST1 = 0.180625
const CONST2 = 1.6

# Coefficients for P close to 0.5
const A0 = 3.3871328727963666080E0
const A1 = 1.3314166789178437745E+2
const A2 = 1.9715909503065514427E+3
const A3 = 1.3731693765509461125E+4
const A4 = 4.5921953931549871457E+4
const A5 = 6.7265770927008700853E+4
const A6 = 3.3430575583588128105E+4
const A7 = 2.5090809287301226727E+3
const B1 = 4.2313330701600911252E+1
const B2 = 6.8718700749205790830E+2
const B3 = 5.3941960214247511077E+3
const B4 = 2.1213794301586595867E+4
const B5 = 3.9307895800092710610E+4
const B6 = 2.8729085735721942674E+4
const B7 = 5.2264952788528545610E+3

#  Coefficients for P not close to 0, 0.5 or 1.
const C0 = 1.42343711074968357734E0
const C1 = 4.63033784615654529590E0
const C2 = 5.76949722146069140550E0
const C3 = 3.64784832476320460504E0
const C4 = 1.27045825245236838258E0
const C5 = 2.41780725177450611770E-1
const C6 = 2.27238449892691845833E-2
const C7 = 7.74545014278341407640E-4
const D1 = 2.05319162663775882187E0
const D2 = 1.67638483018380384940E0
const D3 = 6.89767334985100004550E-1
const D4 = 1.48103976427480074590E-1
const D5 = 1.51986665636164571966E-2
const D6 = 5.47593808499534494600E-4
const D7 = 1.05075007164441684324E-9

#  Coefficients for P near 0 or 1.
const E0 = 6.65790464350110377720E0
const E1 = 5.46378491116411436990E0
const E2 = 1.78482653991729133580E0
const E3 = 2.96560571828504891230E-1
const E4 = 2.65321895265761230930E-2
const E5 = 1.24266094738807843860E-3
const E6 = 2.71155556874348757815E-5
const E7 = 2.01033439929228813265E-7
const F1 = 5.99832206555887937690E-1
const F2 = 1.36929880922735805310E-1
const F3 = 1.48753612908506148525E-2
const F4 = 7.86869131145613259100E-4
const F5 = 1.84631831751005468180E-5
const F6 = 1.42151175831644588870E-7
const F7 = 2.04426310338993978564E-15


#InverseCdf computes the inverse cumulative normal distribution value using AS241 algorithm
function norminvAS241(p::Float64)::Float64
    #    DOUBLE PRECISION FUNCTION PPND16 (P, IFAULT)
    # ALGORITHM AS241  APPL. STATIST. (1988) VOL. 37, NO. 3
    # Produces the normal deviate Z corresponding to a given lower
    #   tail area of P Z is accurate to about 1 part in 10**16.
    #
    #   The hash sums below are the sums of the mantissas of the
    #   coefficients.   They are included for use in checking
    #  transcription.

    q = 0.0
    r = 0.0
    ppnd16 = 0.0

    q = p - 0.5
    if abs(q) <= SPLIT1
        r = CONST1 - q * q
        ppnd16 =
            q * (
                ((((((A7 * r + A6) * r + A5) * r + A4) * r + A3) * r + A2) * r + A1) * r +
                A0
            ) /
            (((((((B7 * r + B6) * r + B5) * r + B4) * r + B3) * r + B2) * r + B1) * r + 1.0)
        return ppnd16
    else
        if q < 0
            r = p
        else
            r = 1.0 - p
        end

        if r <= 0
            if p == 0.0
                ppnd16 = typemin(Float64)
            elseif p == 1.0
                ppnd16 = typemax(Float64)
            else
                ppnd16 = NaN
            end
            return ppnd16
        end

        r = sqrt(-log(r))
        if r <= SPLIT2
            r = r - CONST2
            ppnd16 =
                (
                    ((((((C7 * r + C6) * r + C5) * r + C4) * r + C3) * r + C2) * r + C1) *
                    r + C0
                ) / (
                    ((((((D7 * r + D6) * r + D5) * r + D4) * r + D3) * r + D2) * r + D1) *
                    r + 1.0
                )
        else
            r = r - SPLIT2
            ppnd16 =
                (
                    ((((((E7 * r + E6) * r + E5) * r + E4) * r + E3) * r + E2) * r + E1) *
                    r + E0
                ) / (
                    ((((((F7 * r + F6) * r + F5) * r + F4) * r + F3) * r + F2) * r + F1) *
                    r + 1.0
                )
        end
        return q < 0 ? -ppnd16 : ppnd16
    end
end



# ---- AS241 on arrays, in two passes ----
#
# About 85% of uniform numbers fall in the central region |p - 1/2| <= 0.425, where AS241 is a rational function of
# degree 7 in r = 0.180625 - (p - 1/2)^2: no logarithm and no branch. The first pass evaluates it on every element, in a
# loop the compiler vectorizes, and counts the tail elements. The second pass recomputes those (about 15%) with the
# scalar AS241. The values are those of norminvAS241, bit for bit, about twice as fast as the scalar function broadcast.

@inline function _as241Central(p::Float64)
    q = p - 0.5
    r = CONST1 - q * q
    return q * (((((((A7 * r + A6) * r + A5) * r + A4) * r + A3) * r + A2) * r + A1) * r + A0) /
           (((((((B7 * r + B6) * r + B5) * r + B4) * r + B3) * r + B2) * r + B1) * r + 1.0)
end

function _as241TwoPass!(out::AbstractVector{Float64}, p::AbstractVector{Float64})
    ntail = 0
    @inbounds @simd for i in eachindex(out, p)
        x = p[i]
        out[i] = _as241Central(x)
        ntail += abs(x - 0.5) > SPLIT1
    end
    if ntail > 0
        @inbounds for i in eachindex(out, p)
            x = p[i]
            abs(x - 0.5) > SPLIT1 && (out[i] = norminvAS241(x))
        end
    end
    return out
end

# the inputs of an in-place call, kept for the second pass (one buffer per task)
function _norminvScratch(n::Int)
    b = get!(() -> Float64[], task_local_storage(), :AQFEDnorminvScratch)::Vector{Float64}
    length(b) < n && resize!(b, n)
    return view(b, 1:n)
end

"""
    norminv!(out, p)

The inverse of the standard normal cumulative distribution function of each element of `p`, written in `out` (which
may be `p`). For Float64 vectors, AS241 in two passes: the values of `norminvAS241`, faster than a broadcast.
"""
function norminv!(out::AbstractVector{Float64}, p::AbstractVector{Float64})
    length(out) == length(p) || throw(DimensionMismatch("norminv!: $(length(out)) outputs for $(length(p)) inputs"))
    if Base.mightalias(out, p)
        s = _norminvScratch(length(p))
        copyto!(s, p)
        return _as241TwoPass!(out, s)
    end
    return _as241TwoPass!(out, p)
end
norminv!(out::AbstractArray{Float64}, p::AbstractArray{Float64}) = (norminv!(vec(out), vec(p)); out)
norminv!(out::AbstractArray, p::AbstractArray) = (out .= norminv.(p); out)

const BSMS_A0 = 2.5066282186077179315
const BSMS_A1 = -18.700226003845536893
const BSMS_A2 = 41.841057826285191701
const BSMS_A3 = -25.965959614983341521

const BSMS_B0 = -8.5075119518749713281
const BSMS_B1 = 23.298480931332967694
const BSMS_B2 = -21.419275595427556433
const BSMS_B3 = 3.2269921657498348465


const BSMS_C0 = 0.3374754822726147
const BSMS_C1 = 0.9761690190917186
const BSMS_C2 = 0.1607979714918209
const BSMS_C3 = 0.0276438810333863
const BSMS_C4 = 0.0038405729373609
const BSMS_C5 = 0.0003951896511919
const BSMS_C6 = 0.0000321767881768
const BSMS_C7 = 0.0000002888167364
const BSMS_C8 = 0.0000003960315187

function norminvBSMS(x::Float64)::Float64
    temp = x - 0.5
    local result
    if abs(temp) < 0.42
        result = temp*temp
        result =
            temp * (((BSMS_A3 * result + BSMS_A2) * result + BSMS_A1) * result + BSMS_A0) /
            (
                (((BSMS_B3 * result + BSMS_B2) * result + BSMS_B1) * result + BSMS_B0) *
                result + 1.0
            )
    else
        if (x < 0.5)
            result = x
        else
            result = 1.0 - x
        end
            result = log(-log(result))
            result =
                BSMS_C0 +
                result * (
                    BSMS_C1 +
                    result * (
                        BSMS_C2 +
                        result * (
                            BSMS_C3 +
                            result * (
                                BSMS_C4 +
                                result * (
                                    BSMS_C5 +
                                    result *
                                    (BSMS_C6 + result * (BSMS_C7 + result * BSMS_C8))
                                )
                            )
                        )
                    )
                )
        if (x < 0.5)
            result = -result
        end
    end

    return result
end
