using Test, AQFED
include("chain_data.jl")

@testset "option-chain-data" begin
    for name in OPTION_CHAINS
        c = loadOptionChain(name); q = loadChainQuotes(name)
        @test issorted(c.ttes) && all(issorted, c.ys)
        @test all(all(b .<= v .<= a) for (b, v, a) in zip(c.bids, c.vols, c.asks))
        for i in eachindex(c.ttes)
            #the volatilities belong to listed strikes
            e = q[findfirst(x -> isapprox(x.days, 365c.ttes[i], atol=1e-6), q)]
            @test length(e.strikes) == c.listed[i]
            @test all(y -> minimum(abs.(e.strikes ./ c.forwards[i] .- exp(y))) < 1e-10, c.ys[i])
        end
    end
    @test sum(length, loadOptionChain("ant20261224").ys) == 1088
    @test sum(length, loadOptionChain("spx20261224").ys) == 2517
    @test sum(length, loadOptionChain("ndx20261224").ys) == 1556
    @test sum(length, loadOptionChain("qqq20261224").ys) == 1584
    @test sum(length, loadOptionChain("ant20261223").ys) == 1078
    @test sum(length, loadOptionChain("btc20261223").ys) == 371
    #European chain: the price of the mid volatility is the mid price
    c = loadOptionChain("spx20261224"); q = loadChainQuotes("spx20261224")
    for i in (1, 6, 12)
        e = q[findfirst(x -> x.days == round(Int, 365c.ttes[i]), q)]; F = c.forwards[i]
        for (y, v) in zip(c.ys[i], c.vols[i])
            j = argmin(abs.(e.strikes .- F * exp(y))); K = e.strikes[j]
            mid = K < F ? (e.putBids[j] + e.putAsks[j]) / 2 : (e.callBids[j] + e.callAsks[j]) / 2
            @test isapprox(AQFED.Black.blackScholesFormula(K >= F, K, F, v^2 * c.ttes[i], 1.0, c.dfs[i]), mid, rtol=1e-6)
        end
    end
end
