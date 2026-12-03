using AQFED, Test
import AQFED.Random as R
import Random123

# Philox4x (Random123) skips word by word, so a sequence can address a block of dimensions and paths.
mkPhilox(T) = Random123.Philox4x(T, (20130129, 20100921), 10)

@testset "Philox skipTo! addresses words: skipped draws equal draws after discarding" begin
    for T in (UInt64, UInt32), n in (0, 1, 3, 4, 7, 10)
        r1 = mkPhilox(T)
        R.skipTo!(r1, n)
        w1 = [rand(r1, T) for _ in 1:3]
        r2 = mkPhilox(T)
        w2 = [rand(r2, T) for _ in 1:(n + 3)][n+1:end]
        @test w1 == w2
    end
end

@testset "Philox in AbstractRNGSeq: a dimension repeats after a skip, a later block differs" begin
    for T in (UInt64, UInt32)
        seq = R.AbstractRNGSeq(mkPhilox(T), 2)
        a = zeros(5); b = zeros(5); c = zeros(5)
        R.skipTo!(seq, 1, 0, 5); R.nextn!(seq, 1, a)
        R.skipTo!(seq, 1, 0, 5); R.nextn!(seq, 1, b)
        R.skipTo!(seq, 1, 1, 5); R.nextn!(seq, 1, c)
        @test a == b
        @test a != c
    end
end
