# Gain of the lanes with threads: generation + evaluation of a block per worker (self-scheduled blocks), per path
# against date-major lanes. LANES=simd or tuple selects the lane type.
include(joinpath(@__DIR__, "vector_eval.jl"))
function runBook(mode, prs, ens, g, ds, n, B, nT)
    nb = cld(n, B)
    counter = Threads.Atomic{Int}(0)
    sums = zeros(length(prs), nb)
    @sync for _ in 1:nT
        Threads.@spawn begin
            buf = newBlock(g, length(ds), B)
            pv = zeros(B)
            while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
                fillBook!(buf, g, ds, (b - 1) * B, B, n; seed=1, qmc=true)
                for k in eachindex(prs)
                    if mode == :path
                        blockValues!(pv, Digital(), prs[k], ens[k], g, buf, B)
                    else
                        laneValuesDM!(pv, Digital(), prs[k], ens[k], g, buf, B, Val(8))
                    end
                    sums[k, b] = sum(pv)
                end
            end
        end
    end
    return vec(sum(sums; dims=2)) ./ n
end
cases = [("Asian alone", [asian]), ("cliquet alone", [cliquet]),
         ("5 lane products", [call, asian, autocall, kocall, cliquet])]
n = 2^20
println("LANES=", get(ENV, "LANES", "simd"), ", ", n, " paths, blocks of $B, ns per path (generation 132 ns/path on 1 thread)")
@printf("%-18s %4s %9s %9s %7s\n", "book", "nT", "per path", "lanes", "gain")
for (name, prs) in cases
    bk = Book(prs)
    gg = MC.blackPathGen([100.0], [0.2], r0, [0.0], ones(1, 1), bk.ds)
    for nT in (1, 4, 8, 14)
        a = runBook(:path, prs, bk.entries, gg, bk.ds, n, B, nT)
        c = runBook(:lanes, prs, bk.entries, gg, bk.ds, n, B, nT)
        maximum(abs.(a .- c)) == 0 || println("  drift ", maximum(abs.(a .- c)))
        tp = minimum([@elapsed(runBook(:path, prs, bk.entries, gg, bk.ds, n, B, nT)) for _ in 1:5])
        tl = minimum([@elapsed(runBook(:lanes, prs, bk.entries, gg, bk.ds, n, B, nT)) for _ in 1:5])
        @printf("%-18s %4d %9.1f %9.1f %6.2fx\n", name, nT, 1e9tp / n, 1e9tl / n, tp / tl)
    end
end
