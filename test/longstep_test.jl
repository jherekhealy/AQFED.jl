using AQFED, Test, CharFuncPricing, QuadGK, Distributions, Random
import AQFED.PDDE: calibrateLongStepChain, transitionMatrix, priceForwardStart, LongStepSampler, simulateLongStep
import AQFED.VolatilityModels: priceForwardStartHeston
import AQFED.Black

blackGrid(K, σ, t, f) = [t == 0 ? max(f - k, 0.0) : Black.blackScholesFormula(true, k, f, σ^2 * t, 1.0, 1.0) for k in K]
fwdVol(price, k, τ) = Black.impliedVolatility(true, price, 1.0, k, τ, 1.0)

@testset "LongStepFlat" begin
    f, σ = 100.0, 0.2
    K = collect(range(0.0, 400.0, length=801))
    #single step between 1 and 1.5, and 16 calibrated steps
    for (n, atmRef, tol) in ((1, nothing, 0.0), (16, σ, 0.003))
        times = vcat(0.0, collect(range(1.0, 1.5, length=n + 1)))
        prices = reduce(hcat, [blackGrid(K, σ, t, f) for t in times])
        chain = calibrateLongStepChain(K, times, prices)
        #vanilla prices are exact on the grid, up to the far tail nodes of probability below 1e-13 (extrapolated local volatility)
        X = transitionMatrix(chain, 1, length(times))
        p = X[findfirst(==(f), K), :]
        @test maximum(abs, [sum(p .* max.(K .- k, 0.0)) for k in K] .- prices[:, end]) < 1e-7
        fs = priceForwardStart(chain, 2, length(times), [1.0])
        if n == 1
            #one BDF1 step is the diffusion over an exponential time of mean Δt: the chain local volatility is not exactly flat,
            #the at-the-money forward volatility is close to the one of Black on an exponential clock (17.7%)
            clock = quadgk(s -> exp(-s) * Black.blackScholesFormula(true, 1.0, 1.0, σ^2 * 0.5 * s, 1.0, 1.0), 0, Inf)[1]
            @test abs(fwdVol(fs[1], 1.0, 0.5) - fwdVol(clock, 1.0, 0.5)) < 0.003
            @test fwdVol(fs[1], 1.0, 0.5) < 0.18
        else
            @test abs(fwdVol(fs[1], 1.0, 0.5) - atmRef) < tol
        end
    end
end

@testset "LongStepSampler" begin
    f, σ = 100.0, 0.2
    K = collect(range(0.0, 400.0, length=401))
    times = [0.0, 1.0, 1.5]
    chain = calibrateLongStepChain(K, times, reduce(hcat, [blackGrid(K, σ, t, f) for t in times]))
    exact = priceForwardStart(chain, 2, 3, [1.0])[1]
    sampler = LongStepSampler(chain)
    paths = simulateLongStep(sampler, MersenneTwister(1), 200_000)
    payoff = max.(paths[:, 3] ./ paths[:, 2] .- 1.0, 0.0)
    @test abs(sum(payoff) / length(payoff) - exact) < 4 * std(payoff) / sqrt(length(payoff))
    @test abs(sum(paths[:, 2]) / size(paths, 1) - f) < 4 * std(paths[:, 2]) / sqrt(size(paths, 1))
end

@testset "HestonForwardStart" begin
    p = CharFuncPricing.HestonParams(0.04, 1.5, 0.04, -0.7, 0.5)
    ks = [0.8, 1.0, 1.2]
    #start at 0: the vanilla price
    pricer = CharFuncPricing.makeCosCharFuncPricer(CharFuncPricing.DefaultCharFunc(p), 0.5, 2048, 16)
    vanilla = [CharFuncPricing.priceEuropean(pricer, true, k, 1.0, 0.5, 1.0) for k in ks]
    @test maximum(abs, priceForwardStartHeston(p, 0.0, 0.5, ks) .- vanilla) < 1e-10
    fs = priceForwardStartHeston(p, 1.0, 0.5, ks)
    #against a Monte-Carlo average over v(1) sampled from the exact law
    c = p.σ^2 * (1 - exp(-p.κ)) / (4p.κ)
    law = NoncentralChisq(4p.κ * p.θ / p.σ^2, 4p.κ * exp(-p.κ) * p.v0 / (p.σ^2 * (1 - exp(-p.κ))))
    rng = MersenneTwister(2)
    mc = map(1:4000) do _
        q = CharFuncPricing.makeCosCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(c * rand(rng, law), p.κ, p.θ, p.ρ, p.σ)), 0.5, 1024, 16)
        CharFuncPricing.priceEuropean(q, true, 1.0, 1.0, 0.5, 1.0)
    end
    @test abs(mean(mc) - fs[2]) < 4 * std(mc) / sqrt(length(mc))
end
