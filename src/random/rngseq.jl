import Random: rand, rand!, randn!, MersenneTwister
import RandomNumbers: AbstractRNG
import AQFED.Math: norminvAS241, norminvBSMS, norminv!
#import AQFED.Random: randz

export AbstractRNGSeq, ZRNGSeq, next!, nextn!, skipTo!


mutable struct AbstractRNGSeq{T,N} <: AbstractSeq{N} #where {T <: AbstractRNG}
    rng::T
    startIndex::Int
    currentIndex::Int
end

AbstractRNGSeq(rng::T, ndims::Int) where {T} = AbstractRNGSeq{T,ndims}(rng, 0, 0)

@inline function next!(s::AbstractRNGSeq, points::AbstractMatrix{<:Number})
    rand!(s.rng, points)
    s.currentIndex += length(points)
end

@inline function next!(s::AbstractRNGSeq, points::AbstractVector{<:Number})
    rand!(s.rng, points)
    s.currentIndex += length(points)
end

@inline function nextn!(s::AbstractRNGSeq, points::AbstractVector{<:AbstractFloat})
    rand!(s.rng, points)
    norminv!(points, points) #deterministic number of random numbers
    s.currentIndex += length(points)
end

@inline function nextn!(s::AbstractRNGSeq{T, N},  dim::Int, points::AbstractVector{<:AbstractFloat}) where {T,N}
    rand!(s.rng, points)
    norminv!(points, points) #deterministic number of random numbers
     # @. points = norminvBSMS(points)
    s.currentIndex += length(points)

end
@inline function next!(s::AbstractRNGSeq{T, N}, dim::Int, points::AbstractVector{<:Number}) where {T,N}
    rand!(s.rng, points)
    s.currentIndex += length(points)
end

# Dimension d of path p (both 1-based) is the stream word (d-1) * DIM_STRIDE + p - 1: each dimension has its own
# segment of the stream, indexed by the path, as a Sobol dimension is. The paths are then the same whatever the block
# size, the start of a block or the order of the blocks (generators with an O(1) skipTo!: Chacha, Philox). DIM_STRIDE
# bounds the number of paths (6.9e10), and the number of dimensions is bounded by the stream length / DIM_STRIDE.
const DIM_STRIDE = 1 << 36
# stream words per Float64 drawn by rand!: two for 32-bit generators
_wordsPerFloat(rng) = 1
_wordsPerFloat(::AbstractRNG{UInt32}) = 2

function skipTo!(
    s::AbstractRNGSeq,
    dim::Int,
    startIndex::Int,
    npoints::Int,
)
    startIndex + npoints <= DIM_STRIDE || throw(ArgumentError("at most $DIM_STRIDE paths"))
    target = ((dim - 1) * DIM_STRIDE + startIndex) * _wordsPerFloat(s.rng)
    # a generator without skipTo! is read sequentially (one run on one task); any other error is real
    applicable(skipTo!, s.rng, target) && skipTo!(s.rng, target)

    return s
end




function skipTo!(
    s::AbstractRNGSeq,
    startIndex::Int,
)
    n = ndims(s)
    target = startIndex * n

    if s.currentIndex != target
        try
            skipTo!(s.rng, target)
        catch
        end
        s.currentIndex = target
    end

    s.startIndex = startIndex

    return s
end


mutable struct ZRNGSeq{T,N} <: AbstractSeq{N} #where {T <: AbstractRNG}
    rng::T
    startIndex::Int
end

ZRNGSeq(rng::U, ndims::Int) where {U} = ZRNGSeq{U,ndims}(rng, 0)

@inline function next!(s::ZRNGSeq, points::AbstractVector{<:AbstractFloat})
    rand!(s.rng, points)
end

@inline function nextn!(s::ZRNGSeq, points::AbstractVector{<:AbstractFloat})
    randn!(s.rng, points)
end

@inline function nextn!(s::ZRNGSeq,  dim::Int, points::AbstractVector{<:AbstractFloat})
    randn!(s.rng, points)
end

@inline function next!(s::ZRNGSeq, dim::Int, points::AbstractVector{<:AbstractFloat})
    rand!(s.rng, points)
end

function skipTo!(s::ZRNGSeq, dim::Int, startIndex::Int, npoints::Int=0)
    #the following allows to not skip at every dim. Breaks BB use in some ways,
    #but is supported by most RNGs. Counter-based RNGs may have a specific impl.
    #presupposes that RNG is not used
    n = ndims(s)
    if s.startIndex != startIndex
        skipTo!(s.rng, startIndex*n)
        s.startIndex = startIndex
    end
end

function skipTo!(s::ZRNGSeq, startIndex::Int)
    n = ndims(s)
    if s.startIndex != startIndex
        skipTo!(s.rng, startIndex*n)
        s.startIndex = startIndex
    end
end
