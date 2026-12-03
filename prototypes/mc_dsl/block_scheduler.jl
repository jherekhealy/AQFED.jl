# Self-scheduled block pricer: T workers take the next block index from an atomic counter, generate the block into
# their own buffer and evaluate it. No queues and no producer/consumer split. Paths are indexed globally, so the
# result is the same for any number of workers (for the streams that depend only on the path index).
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics

function blockPrice(cfg, prod, src, nPaths; seed=1234, block=4 * PL.CHUNK, nWorkers=Threads.nthreads())
    ds, entries = PL.compileProduct(prod)
    ng = length(ds); na = length(src.spots); nk = na + 2
    nb = cld(nPaths, block)
    pvs = Vector{Float64}(undef, nPaths)
    counter = Threads.Atomic{Int}(0)
    tasks = [Threads.@spawn begin
        buf = PL.PathBlock(block, ng, na, src isa PL.Model ? nk : 0; nv=PL.auxWidth(src))
        while true
            b = Threads.atomic_add!(counter, 1) + 1
            b > nb && break
            s = (b - 1) * block
            rows = min(block, nPaths - s)
            PL.fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=false, bridge=true, nTotal=nPaths)
            pvs[s+1:s+rows] .= PL.evalBlock(cfg, prod, entries, src, buf, rows)
        end
    end for _ in 1:nWorkers]
    foreach(wait, tasks)
    return mean(pvs), pvs
end
