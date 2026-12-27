using AQFED, Test
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD, next!, nextn!, skipTo!

# The sequence of random numbers before its dimensions had their own segment of the stream.
module OldRNGSeq
import AQFED.Random: AbstractSeq, ndims, next!, nextn!, skipTo!
import AQFED.Math: norminv
include("reference/rngseq_old.jl")
end

@testset "RNGSeq: same draws as the former sequence, read in order" begin
    new, old = AbstractRNGSeq(Chacha8SIMD(), 3), OldRNGSeq.AbstractRNGSeq(Chacha8SIMD(), 3)
    for draw! in (next!, nextn!), n in (16, 1000)
        a, b = zeros(n), zeros(n)
        draw!(new, a)
        draw!(old, b)
        @test a == b
    end
    a, b = zeros(3, 8), zeros(3, 8)
    @test (next!(new, a); a) == (next!(old, b); b)
end

# the points of n paths in nd dimensions, read dimension by dimension in blocks
function pointsByBlocks(seq, nd, n, block)
    points = zeros(n, nd)
    for start in 0:block:n-1, d in 1:nd
        skipTo!(seq, d, start, block)
        u = zeros(block)
        next!(seq, d, u)
        points[start+1:start+block, d] = u
    end
    return points
end

@testset "RNGSeq: the paths do not depend on the size of the blocks" begin
    nd, n = 3, 1024
    new(block) = pointsByBlocks(AbstractRNGSeq(Chacha8SIMD(), nd), nd, n, block)
    old(block) = pointsByBlocks(OldRNGSeq.AbstractRNGSeq(Chacha8SIMD(), nd), nd, n, block)
    @test new(1024) == new(256) == new(64)
    @test allunique(new(256))
    @test old(1024) != old(256) #the reason of the change
end
