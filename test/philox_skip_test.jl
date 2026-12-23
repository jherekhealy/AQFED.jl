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

@testset "Pseudo-random paths do not depend on the block size" begin
    import AQFED.MonteCarlo as MC
    import AQFED.TermStructure: HestonModel, ConstantRateCurve
    hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
    payoff = MC.VanillaOption(true, 100.0, MC.BulletCashFlow(1.0, 1.0, false, 0.0), 0.0)
    n = 3000
    for method in (MC.DVSS2X(), MC.QE()), mk in (() -> R.Chacha8SIMD(), () -> R.Chacha8SIMD(UInt32), () -> mkPhilox(UInt64),
        () -> mkPhilox(UInt32), () -> R.Blabla8(), () -> R.MRG32k3a(), () -> R.MRG63k3a())
        g = MC.schemePathGen(hm, 100.0, MC.specificTimes(payoff); dt=1 / 16, method=method)
        nd = MC.pathDims(g)
        full = MC._payoffValues(g, payoff, R.AbstractRNGSeq(mk(), nd), 0, n, 1.0)
        for B in (1, 7, 256, 1000)
            rng = R.AbstractRNGSeq(mk(), nd)
            v = reduce(vcat, [MC._payoffValues(g, payoff, rng, s, min(B, n - s), 1.0) for s in 0:B:n-1])
            @test v == full
        end
    end
    # a 32-bit Philox counter: block indices past 2^32 go to the next counter word
    r1 = mkPhilox(UInt32); R.skipTo!(r1, (1 << 34) + 5)
    r2 = mkPhilox(UInt32); R.skipTo!(r2, 5)
    @test rand(r1, UInt32) != rand(r2, UInt32)
    # the payoff language: the same prices for every block size
    import AQFED.PathLib as NL
    call = NL.Product(rules=[NL.on(1.0) do st, m
        NL.pay(1.0, max(m.S - 100.0, 0.0))
    end])
    bk = NL.Book([call])
    g = MC.schemePathGen(hm, 100.0, bk.ds; dt=1 / 16, method=MC.DVSS2X())
    ref = NL.priceBook(bk, g, 5000; qmc=false, block=5000, nT=1)[1]
    for B in (64, 1000, 4096)
        @test NL.priceBook(bk, g, 5000; qmc=false, block=B)[1] ≈ ref rtol = 1e-14
    end
end

@testset "MRG32k3a and MRG63k3a jumps equal sequential draws" begin
    import Random
    for (mk, w) in ((R.MRG32k3a, 2), (R.MRG63k3a, 1)), k in (0, 1, 7, 1000, 99991)
        b = mk(); vb = zeros(k + 8); Random.rand!(b, vb)
        a = mk(); Random.rand!(a, zeros(3)); R.skipTo!(a, w * k); va = zeros(8); Random.rand!(a, va)
        @test va == vb[k+1:end]
    end
end
