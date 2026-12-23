import Random123
import Random: rand, seed!
import RandomNumbers: AbstractRNG
export AbstractRNGSeq, ZRNGSeq, next!, nextn!, skipTo

@inline rand(r::AbstractRNG{UInt64}, ::Type{Float64}) = (Float64(Random.rand(r, UInt64)  >> 12 )+0.5) / 0x1p52
#@inline rand(r::AbstractRNG{UInt64}, ::Type{Float64}) = ldexp(Float64(Random.rand(r, UInt64)  >> 11 )+0.5, ~52)

@inline rand(r::AbstractRNG{UInt32}, ::Type{Float64}) = (Float64(Random.rand(r, UInt32) )+0.5) /0x1p32

# Random123 Philox4x: the n-th word of the stream (0-based). A block of the counter gives four words, so the block
# is set directly and the words before n in the block are drawn and discarded.
@inline function skipTo!(rng::Random123.Philox4x{T}, n::Integer) where {T<:Union{UInt32,UInt64}}
    block, offset = divrem(UInt64(n), UInt64(4))
    # a 32-bit counter word holds the low half of the block index, the next word the high half (the generator carries
    # into it): set_counter! would otherwise truncate the index silently
    ctr = T === UInt32 ? (block % UInt32, (block >> 32) % UInt32, 0, 0) : (block, 0, 0, 0)
    Random123.set_counter!(rng, ctr)
    for _ in 1:offset
        rand(rng, T)
    end
    return rng
end

@inline function skipTo!(
    rng::AbstractRNG{UInt32},
    n::UInt64,
)
    counter = n >> 2
    offset  = n & 0x03

    set_counter!(rng, (counter, 0, 0, 0))

    for _ in 1:offset
        rand(rng, UInt32)
    end

    return rng
end
