# Jump ahead for the combined multiple recursive generators MRG32k3a and MRG63k3a (L'Ecuyer 1999).
# Each component is a linear recurrence s_{k+1} = A s_k mod m on three numbers, so the state after n draws is
# A^n s_0 mod m. The powers A^(2^j) are tabulated once, and a jump multiplies the seed by the powers of the set bits
# of n: at most 64 products of a 3x3 matrix by a vector, in Int128 arithmetic.
export skipTo!

@inline _mulmod(a::Int64, b::Int64, m::Int64) = Int64(mod(Int128(a) * Int128(b), Int128(m)))

function _matmulmod(A::NTuple{9,Int64}, B::NTuple{9,Int64}, m::Int64)
    return ntuple(9) do k
        i, j = divrem(k - 1, 3) .+ 1
        s = Int64(0)
        for l in 1:3
            s = Int64(mod(Int128(s) + Int128(_mulmod(A[3(i-1)+l], B[3(l-1)+j], m)), Int128(m)))
        end
        s
    end
end

# A^(2^j) for j = 0..63, row-major
function _powerTable(A::NTuple{9,Int64}, m::Int64)
    t = Vector{NTuple{9,Int64}}(undef, 64)
    t[1] = A
    for j in 2:64
        t[j] = _matmulmod(t[j-1], t[j-1], m)
    end
    return t
end

# the recurrences: component 1 s3' = a12 s2 - a13 s1, component 2 s3' = a21 s3 - a23 s1 (mod m)
const _MRG32_P1 = _powerTable((0, 1, 0, 0, 0, 1, mrg32m1 - mrg32a13, mrg32a12, 0), mrg32m1)
const _MRG32_P2 = _powerTable((0, 1, 0, 0, 0, 1, mrg32m2 - mrg32a23, 0, mrg32a21), mrg32m2)
const _MRG63_P1 = _powerTable((0, 1, 0, 0, 0, 1, mrg63m1 - mrg63a13n, mrg63a12, 0), mrg63m1)
const _MRG63_P2 = _powerTable((0, 1, 0, 0, 0, 1, mrg63m2 - mrg63a23n, 0, mrg63a21), mrg63m2)

# a * b mod m for 0 <= a, b < m, the modulus a compile-time constant (the division becomes a multiplication):
# 64-bit arithmetic when m < 2^32 (MRG32k3a), 128-bit otherwise
@inline _mm(a::Int64, b::Int64, ::Val{m}) where {m} = m < (1 << 32) ? Int64((UInt64(a) * UInt64(b)) % UInt64(m)) :
    Int64((UInt128(a) * UInt128(b)) % UInt128(m))
@inline _am(a::Int64, b::Int64, ::Val{m}) where {m} = (c = a + b - m; c < 0 ? c + m : c)   # a + b mod m, a, b < m < 2^63

function _jump(P::Vector{NTuple{9,Int64}}, s::NTuple{3,Int64}, n::UInt64, vm::Val)
    j = 1
    @inbounds while n != 0
        if isodd(n)
            A = P[j]
            s1, s2, s3 = s       # (no closure over s: it would be boxed, as it changes in the loop)
            row(i) = _am(_am(_mm(A[3i-2], s1, vm), _mm(A[3i-1], s2, vm), vm), _mm(A[3i], s3, vm), vm)
            s = (row(1), row(2), row(3))
        end
        n >>= 1
        j += 1
    end
    return s
end

# skipTo!(rng, n): the next draw is the (n+1)-th of the stream that starts at the seed (n is 0-based).
for (T, P1, P2, m1, m2) in ((:MRG32k3a, :_MRG32_P1, :_MRG32_P2, :mrg32m1, :mrg32m2),
    (:MRG63k3a, :_MRG63_P1, :_MRG63_P2, :mrg63m1, :mrg63m2))
    @eval function skipTo!(rng::$T, n::Integer)
        n < 0 && throw(ArgumentError("skipTo! position must be non-negative"))
        a = _jump($P1, (rng.s0[1], rng.s0[2], rng.s0[3]), UInt64(n), Val($m1))
        b = _jump($P2, (rng.s0[4], rng.s0[5], rng.s0[6]), UInt64(n), Val($m2))
        rng.s = (a..., b...)
        return rng
    end
end
