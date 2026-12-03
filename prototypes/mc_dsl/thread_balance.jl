# Per-worker finish times and block counts for the self-scheduled pricer. A balanced run has all workers finishing
# together. On mixed performance and efficiency cores the faster workers take more blocks.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics
import AQFED.TermStructure: HestonModel, ConstantRateCurve

function balancedPrice(cfg, prod, src, nPaths; seed=1234, block=4 * PL.CHUNK)
    ds, entries = PL.compileProduct(prod)
    ng = length(ds); na = length(src.spots); nk = na + 2
    nb = cld(nPaths, block)
    pvs = Vector{Float64}(undef, nPaths)
    counter = Threads.Atomic{Int}(0)
    nW = Threads.nthreads()
    blocksDone = zeros(Int, nW)
    finish = zeros(nW)
    t0 = time()
    tasks = [Threads.@spawn begin
        buf = PL.PathBlock(block, ng, na, src isa PL.Model ? nk : 0; nv=PL.auxWidth(src))
        while true
            b = Threads.atomic_add!(counter, 1) + 1
            b > nb && break
            s = (b - 1) * block
            rows = min(block, nPaths - s)
            PL.fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=false, bridge=true, nTotal=nPaths)
            pvs[s+1:s+rows] .= PL.evalBlock(cfg, prod, entries, src, buf, rows)
            blocksDone[w] += 1
        end
        finish[w] = time() - t0
    end for w in 1:nW]
    foreach(wait, tasks)
    return mean(pvs), blocksDone, finish
end

obs = [0.25, 0.5, 0.75, 1.0]
ac = PL.autocall(obs=obs, coupon=0.02, barrier=1.0)
gm = PL.assetModel([100.0, 90.0], [0.2, 0.25], 0.03, 0.01, [1.0 0.5 0.3; 0.5 1.0 0.4; 0.3 0.4 1.0])
hm = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(0.03), ConstantRateCurve(0.03))
hds, _ = PL.compileProduct(ac)
hg = hestonGen(hm, 100.0, hds)
n = 1_000_000
for (name, src) in (("Gaussian", gm), ("Heston", hg))
    balancedPrice(PL.Digital(), ac, src, n)
    m, nblk, fin = balancedPrice(PL.Digital(), ac, src, n)
    println(name, " threads=", Threads.nthreads(), " total ", round(maximum(fin), digits=3), " s")
    println("  blocks per worker: ", nblk)
    println("  finish times (s):  ", round.(fin, digits=3))
    flush(stdout)
end
