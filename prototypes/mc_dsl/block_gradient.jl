# Per-block gradients with thread-local shadows. The estimate is the mean of N paths, split into blocks, and each block
# has its own seed. Each block term is differentiated by Enzyme on one thread. Every worker keeps its own shadow vector,
# and the shadows are added at the end. The gradient is exact for the block-seeded estimator.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
using Enzyme, ForwardDiff

const BLK = 4096
prod = PL.autocall(obs=collect(range(1 / 12, stop=2.0, step=1 / 12)), coupon=0.05, barrier=1.0)
θ0 = [100.0, 0.2, 0.6, 0.03, 0.01]

# Sum of the payoffs of block b (paths seeded by b). Dividing by the total path count gives the mean.
blockSum(θ, b) = BLK * PL.price(PL.Logistic(0.5), prod, PL.HoLee(θ[1], θ[2], θ[3], θ[4], θ[5]), BLK;
    seed=1234 + 7919 * b, threaded=false)[1]

# Reverse-mode gradient of one block, accumulated into the shadow dθ (Enzyme adds into Duplicated shadows).
function accumulateBlock!(dθ, θ, b)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(blockSum), Enzyme.Active,
        Enzyme.Duplicated(copy(θ), dθ), Enzyme.Const(b))
    return dθ
end

# Serial reference: one shadow, blocks in order.
function gradSerial(θ, nb)
    dθ = zeros(length(θ))
    for b in 1:nb
        accumulateBlock!(dθ, θ, b)
    end
    return dθ ./ (nb * BLK)
end

# Threaded: self-scheduled blocks, one shadow per worker, shadows summed in worker order at the end.
function gradThreaded(θ, nb; nW=Threads.nthreads())
    counter = Threads.Atomic{Int}(0)
    shadows = [zeros(length(θ)) for _ in 1:nW]
    tasks = [Threads.@spawn begin
        while true
            b = Threads.atomic_add!(counter, 1) + 1
            b > nb && break
            accumulateBlock!(shadows[w], θ, b)
        end
    end for w in 1:nW]
    foreach(wait, tasks)
    return sum(shadows) ./ (nb * BLK)
end

nb = parse(Int, get(ENV, "NBLOCKS", "64"))
# warm up both paths (compile before timing and before concurrent calls)
accumulateBlock!(zeros(5), θ0, 1)
gS = gradSerial(θ0, nb)
gT = gradThreaded(θ0, nb)
println("threads=", Threads.nthreads(), "  blocks=", nb, "  max |threaded - serial| = ", maximum(abs.(gT .- gS)),
    "  max |gradient| = ", maximum(abs.(gS)))
if nb <= 16
    fd = ForwardDiff.gradient(θ -> sum(blockSum(θ, b) for b in 1:nb) / (nb * BLK), θ0)
    println("max |serial - ForwardDiff| = ", maximum(abs.(gS .- fd)))
end
tS = minimum(@elapsed(gradSerial(θ0, nb)) for _ in 1:2)
tT = minimum(@elapsed(gradThreaded(θ0, nb)) for _ in 1:2)
println("serial ", round(tS, digits=3), " s   threaded ", round(tT, digits=3), " s   speedup ", round(tS / tT, digits=2))
