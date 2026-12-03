# Help-first pipeline: every worker both generates and evaluates. A worker first evaluates a generated block that is
# waiting in the bounded full queue. Only if there is none does it generate the next block into a free buffer and put
# it on the queue. The queue and the buffers keep generation and evaluation decoupled, but no thread is fixed to a role.
include(joinpath(@__DIR__, "heston_adapter.jl"))
using Statistics

function helpFirstPrice(cfg, prod, src, nPaths; seed=1234, block=4 * PL.CHUNK, nWorkers=Threads.nthreads(), depth=2)
    ds, entries = PL.compileProduct(prod)
    ng = length(ds); na = length(src.spots); nk = na + 2
    nb = cld(nPaths, block)
    pvs = Vector{Float64}(undef, nPaths)
    nBuf = nWorkers * depth
    free = Channel{PL.PathBlock}(nBuf)
    full = Channel{Tuple{Int,PL.PathBlock,Int}}(nBuf)
    for _ in 1:nBuf
        put!(free, PL.PathBlock(block, ng, na, src isa PL.Model ? nk : 0; nv=PL.auxWidth(src)))
    end
    nextBlock = Threads.Atomic{Int}(0)
    done = Threads.Atomic{Int}(0)
    # check and take must be atomic, or two workers can both see an item and the second blocks forever
    lk = ReentrantLock()
    tryTake(ch) = lock(lk) do
        isready(ch) ? take!(ch) : nothing
    end
    function evaluate(b, buf, rows)
        s = (b - 1) * block
        pvs[s+1:s+rows] .= PL.evalBlock(cfg, prod, entries, src, buf, rows)
        Threads.atomic_add!(done, 1)
        put!(free, buf)
    end
    tasks = [Threads.@spawn begin
        while done[] < nb
            buf = nothing
            item = tryTake(full)
            if item !== nothing
                b, buf, rows = item
                evaluate(b, buf, rows)
            elseif (buf = tryTake(free)) !== nothing && (b = Threads.atomic_add!(nextBlock, 1) + 1) <= nb
                s = (b - 1) * block
                rows = min(block, nPaths - s)
                PL.fillPaths!(buf, src, ds, s, rows; seed=seed, qmc=false, bridge=true, nTotal=nPaths)
                put!(full, (b, buf, rows))
            else
                buf !== nothing && put!(free, buf)
                yield()
            end
        end
    end for _ in 1:nWorkers]
    foreach(wait, tasks)
    return mean(pvs), pvs
end
