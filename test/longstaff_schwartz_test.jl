using AQFED, Test
using Statistics
import AQFED.MonteCarlo as MC
import AQFED.TermStructure: HestonModel
import AQFED.Random: ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import AQFED.Random: AbstractRNGSeq
import AQFED.TermStructure: ConstantBlackModel, TSBlackModel, ConstantRateCurve
import AQFED.MonteCarlo:
    simulateLongstaffSchwartz,
    BermudanOption,
    BermudanBasketOption,
    QRRegression,
    SVDRegression,
    CholeskyRegression

@testset "LongstaffSchwartz 1D Black" begin
    spot = 40.0
    strike = 40.0
    vol = 0.4
    r = 0.06
    tte = 1.0
    nEx = 50
    exerciseTimes = [tte / nEx * i for i in 1:nEx]
    model = ConstantBlackModel(vol, r, 0.0)
    payoff = BermudanOption(false, strike, exerciseTimes; fixing=spot, degree=3)

    priceRef = 5.308
    nTraining = 8192
    nSim = 32768
    rng = AQFED.Random.MersenneTwister64(UInt64(20130129))
    seq = AbstractRNGSeq(rng, nEx)

    regMethods = [
        QRRegression(),
        SVDRegression(thin=true),
        SVDRegression(thin=false),
        CholeskyRegression(lambda=1e-5, withConditioning=true)
    ]

    for reg in regMethods
        price, stdErr = simulateLongstaffSchwartz(
            seq,
            model,
            spot,
            payoff,
            nTraining,
            nSim,
            tte / nEx;
            regMethod = reg
        )
        println("1D Bermudan Put ($(typeof(reg))): price = $price, err = $stdErr, diff = $(price - priceRef)")
        @test isapprox(priceRef, price, atol = 0.15)
    end
end

@testset "LongstaffSchwartz 2D Basket Black" begin
    spots = [100.0, 100.0]
    strike = 1.0
    vols = [0.4, 0.2]
    weights = [0.4, 0.6]
    r = 0.0
    correlation = [1.0 0.5; 0.5 1.0]
    tte = 1.0
    exTimes = [tte / 4.0, tte / 2.0, tte * 0.75, tte]

    models = [ConstantBlackModel(vols[1], r, r), ConstantBlackModel(vols[2], r, r)]
    payoff = BermudanBasketOption(false, strike, weights, exTimes; fixings=spots)

    priceRef = 0.0966674
    nTraining = 8192
    nSim = 32768
    timestepSize = 0.25

    rng = AQFED.Random.MersenneTwister64(UInt64(20130129))
    seq = AbstractRNGSeq(rng, 4 * 2)

    regMethods = [
        QRRegression(),
        SVDRegression(thin=true),
        CholeskyRegression(lambda=0.0, withConditioning=true)
    ]

    for reg in regMethods
        price, stdErr = simulateLongstaffSchwartz(
            seq,
            models,
            spots,
            correlation,
            payoff,
            nTraining,
            nSim,
            timestepSize;
            regMethod = reg
        )
        println("2D Bermudan Basket Put ($(typeof(reg))): price = $price, err = $stdErr, diff = $(price - priceRef)")
        @test isapprox(priceRef, price, atol = 0.01)
    end
end

@testset "LongstaffSchwartz Iterative" begin
    spot = 40.0
    strike = 40.0
    vol = 0.4
    r = 0.06
    tte = 1.0
    nEx = 50
    exerciseTimes = [tte / nEx * i for i in 1:nEx]
    model = ConstantBlackModel(vol, r, 0.0)
    payoff = BermudanOption(false, strike, exerciseTimes; fixing=spot, degree=3)

    priceRef = 5.308
    nTraining = 8192
    nSim = 32768
    rng = AQFED.Random.MersenneTwister64(UInt64(20130129))
    seq = AbstractRNGSeq(rng, nEx)

    res = AQFED.MonteCarlo.simulateLongstaffSchwartzIter(
        seq,
        model,
        spot,
        payoff,
        nTraining,
        nSim,
        tte / nEx;
        regMethod = SVDRegression(thin=true)
    )

    price, stdErr = AQFED.MonteCarlo.last_stat(res)
    println("Iterative 1D Bermudan Put: price = $price, err = $stdErr, samples = $(res.samples[end])")
    @test isapprox(priceRef, price, atol = 0.15)
end


@testset "LongstaffSchwartz on any generator" begin
    # monthly Bermudan put under Heston (QE), Sobol: the same price on 1 and 4 threads, above the European put on the
    # same paths, and the basis may use the variance (a user payoff of the EarlyExerciseMCPayoff interface)
    hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
    exT = collect(1:12) ./ 12
    g = MC.schemePathGen(hm, 100.0, exT; dt=1 / 100, method=MC.QE())
    payoff = BermudanOption(false, 100.0, exT; fixing=100.0, degree=3)
    n = 2^15
    seq() = ScrambledSobolSeq(MC.pathDims(g), 2n, Owen(30, ScramblingRngAdapter(Blabla8())))
    p1 = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; nT=1)
    p4 = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; nT=4)
    pn = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; nT=4, regMethod=MC.NormalEquations())
    european = BermudanOption(false, 100.0, [1.0]; fixing=100.0, degree=3)
    ge = MC.schemePathGen(hm, 100.0, [1.0]; dt=1 / 100, method=MC.QE())
    pe = MC.simulateLongstaffSchwartz(ScrambledSobolSeq(MC.pathDims(ge), 2n, Owen(30, ScramblingRngAdapter(Blabla8()))),
        ge, european, n, n)
    println("Heston Bermudan put: ", p1, "  4 threads ", p4, "  normal equations ", pn, "  European ", pe)
    @test p1[1] == p4[1] && p1[2] == p4[2]
    @test abs(pn[1] - p1[1]) < 1e-10
    @test p1[1] > pe[1] + 3 * p1[2]
    @test isapprox(p1[1], 6.0, atol=0.3)
end

@testset "LongstaffSchwartz: Tsitsiklis-Van Roy estimator" begin
    # monthly Bermudan put under Black, Sobol, training and pricing on 2^15 paths each
    spot, strike = 40.0, 40.0
    exT = collect(1:12) ./ 12
    g = MC.blackPathGen([spot], [0.4], 0.06, [0.0], ones(1, 1), exT)
    payoff = BermudanOption(false, strike, exT; fixing=spot, degree=3)
    n = 2^15
    seq() = ScrambledSobolSeq(MC.pathDims(g), 2n, Owen(30, ScramblingRngAdapter(Blabla8())))
    ls = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n)
    tvr = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; isTsitsiklisVanRoy=true)                   # :value
    tvrPolicy = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; isTsitsiklisVanRoy=true, estimator=:policy)
    lsValue = MC.simulateLongstaffSchwartz(seq(), g, payoff, n, n; estimator=:value)
    println("Longstaff-Schwartz ", ls, "  Tsitsiklis-Van Roy ", tvr, "  its stopping rule ", tvrPolicy,
        "  LS fit, regressed value ", lsValue)
    # the stopping rule of the Tsitsiklis-Van Roy fit is a lower bound, its regressed value is above it
    @test tvrPolicy[1] <= ls[1] + 3 * ls[2]
    @test tvr[1] > tvrPolicy[1]
    @test isapprox(tvr[1], 5.3, atol=0.3)
    # one exercise date: no regression, the two estimators are the same
    e = BermudanOption(false, strike, [1.0]; fixing=spot, degree=3)
    ge = MC.blackPathGen([spot], [0.4], 0.06, [0.0], ones(1, 1), [1.0])
    sq() = ScrambledSobolSeq(MC.pathDims(ge), 2n, Owen(30, ScramblingRngAdapter(Blabla8())))
    @test MC.simulateLongstaffSchwartz(sq(), ge, e, n, n; estimator=:value)[1] ==
          MC.simulateLongstaffSchwartz(sq(), ge, e, n, n)[1]
end
