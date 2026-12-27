using AQFED, Test, Statistics
import AQFED.MonteCarlo as MC
import AQFED.Random: ScrambledSobolSeq, Owen, ScramblingRngAdapter, Blabla8
import AQFED.Black: blackScholesFormula

# Simulation driven by events: the payoff is advanced date by date on a block of paths and gives its cash flows as they are fixed, instead
# of being evaluated on the whole path. The discount factor of a payment is the same for all the paths with deterministic rates.
abstract type EventPayoff end

# Pays max(S/K-1, 0) at each date, one period late.
struct CouponStream <: EventPayoff
    strike::Float64
    lag::Float64
end
start(::CouponStream, n) = nothing
advance!(p::CouponStream, state, j, isLast, t, x) = (t + p.lag, @. max(x / p.strike - 1, 0.0))

# Call on the average of the dates.
struct AverageCall <: EventPayoff
    strike::Float64
end
start(::AverageCall, n) = zeros(n)
function advance!(p::AverageCall, sum, j, isLast, t, x)
    sum .+= x
    return isLast ? (t, @. max(sum / j - p.strike, 0.0)) : nothing
end

function simulateEvents(g::MC.PathGen, payoff::EventPayoff, rng, nSim; block=1024)
    dates = MC.observationDates(g)
    pv = zeros(nSim)
    ws, buf = MC.pathWorkspace(g), MC.pathBuffer(g, block)
    for first in 0:block:nSim-1
        MC.fillPaths!(buf, g, ws, rng, first, block)
        state = start(payoff, block)
        for (j, t) in enumerate(dates)
            payment = advance!(payoff, state, j, j == length(dates), t, view(buf.S, :, j, 1))
            isnothing(payment) && continue
            paymentTime, amounts = payment
            pv[first+1:first+block] .+= MC.pathDiscount(g, 0.0, 0.0, t, paymentTime) .* amounts
        end
    end
    return mean(pv), std(pv) / sqrt(nSim)
end

@testset "Event driven simulation" begin
    spot, vol, r, q = 100.0, 0.2, 0.03, 0.01
    dates = [0.25, 0.5, 0.75, 1.0]
    n = 2^14
    g = MC.blackPathGen([spot], [vol], r, [q], ones(1, 1), dates)
    sobol() = ScrambledSobolSeq(MC.pathDims(g), n, Owen(30, ScramblingRngAdapter(Blabla8())))

    coupons = CouponStream(105.0, 0.1)
    price, stderr = simulateEvents(g, coupons, sobol(), n)
    ref = sum(blackScholesFormula(true, 105.0, spot * exp((r - q) * t), vol^2 * t, 1.0, exp(-r * (t + 0.1))) for t in dates) / 105.0
    @test abs(price - ref) < stderr #Sobol' numbers are more accurate than the standard error
    #a block is a slice of the same paths
    @test simulateEvents(g, coupons, sobol(), n, block=4096)[1] ≈ price rtol = 1e-13

    #the same as the evaluation on the whole path
    average, _ = simulateEvents(g, AverageCall(100.0), sobol(), n)
    buf = MC.pathBuffer(g, n)
    MC.fillPaths!(buf, g, MC.pathWorkspace(g), sobol(), 0, n)
    asian = MC.AsianOption(true, 100.0, dates)
    @test average ≈ mean(MC.evaluatePayoffOnPath(asian, view(buf.S, k, :, 1), exp(-r)) for k in 1:n) rtol = 1e-12
end
