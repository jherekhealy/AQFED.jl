# Per-worker finish times and block counts for the self-scheduled pricer. A balanced run has all workers finishing
# together. On mixed performance and efficiency cores the faster workers take more blocks.
include(joinpath(@__DIR__, "setup.jl"))
using Statistics
import AQFED.TermStructure: HestonModel, ConstantRateCurve

function balancedPrice(cfg, prod, src, nPaths; seed=1234, block=4096)
    ds, entries = NL.compileProduct(prod)
    ng = length(ds)
    nb = cld(nPaths, block)
    pvs = Vector{Float64}(undef, nPaths)
    counter = Threads.Atomic{Int}(0)
    nW = Threads.nthreads()
    blocksDone = zeros(Int, nW)
    finish = zeros(nW)
    t0 = time()
    tasks = [Threads.@spawn begin
        buf = newBlock(src, ng, block)
        while true
            b = Threads.atomic_add!(counter, 1) + 1
            b > nb && break
            s = (b - 1) * block
            rows = min(block, nPaths - s)
            fillBook!(buf, src, ds, s, rows, nPaths; seed=seed, qmc=false)
            pvs[s+1:s+rows] .= NL.evalBlock(cfg, prod, entries, src, buf, rows)
            blocksDone[w] += 1
        end
        finish[w] = time() - t0
    end for w in 1:nW]
    foreach(wait, tasks)
    return mean(pvs), blocksDone, finish
end

obs = [0.25, 0.5, 0.75, 1.0]
ac = NL.autocall(obs=obs, coupon=0.02, barrier=1.0)
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
hds, _ = NL.compileProduct(ac)
hg = hestonGen(hm, 100.0, hds)
gm = hoLeeGen([100.0], [0.2], 0.03, 0.01, [1.0 0.5; 0.5 1.0], hds)
n = 1_000_000
for (name, src) in (("Gaussian", gm), ("Heston", hg))
    balancedPrice(Digital(), ac, src, n)
    m, nblk, fin = balancedPrice(Digital(), ac, src, n)
    println(name, " threads=", Threads.nthreads(), " total ", round(maximum(fin), digits=3), " s")
    println("  blocks per worker: ", nblk)
    println("  finish times (s):  ", round.(fin, digits=3))
    flush(stdout)
end
