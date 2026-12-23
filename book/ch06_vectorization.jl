# Chapter 6, section Vectorization: the order in which the paths and the dates are visited.
#   - layouts: a European call under Heston (full truncation, 100 steps), 65,536 paths, one thread, the same random
#     sequences, simulated path by path, all paths at once (date by date), and in blocks of 4096 paths (date by date in
#     each block, the path generator of the payoff language). Table tbl:random_vector.
#   - lanes: the payoff language evaluated per path or on lanes of 8 paths, generation excluded, 1 and 14 threads.
#     The numbers come from prototypes/mc_dsl/lanes_bench.jl (run 2026-12-04, Core Ultra 5 245KF, 6P+8E cores), copied
#     in data/ch06_lanes_eval.csv. Table tbl:lanes_book.
#   - inverse_normal_vector: erfcinv, AS241 and AS241 in two passes on a column of uniforms. Table tbl:inverse_normal_vector.

using AQFED, Statistics, Printf
import Random123
import AQFED.MonteCarlo as MC
import AQFED.Random as R
import AQFED.TermStructure: HestonModel, ConstantRateCurve, discountFactor

const VEC_N = 2^16
const VEC_BLOCK = 4096

# the Heston parameters of Table tbl:inversecdf_time (same grid: 100 steps, 65,536 paths)
vecModel() = HestonModel(0.133, 0.35, 0.321, -0.63, 1.388, ConstantRateCurve(0.02), ConstantRateCurve(0.02))   # drift, discount
vecCall() = MC.VanillaOption(true, 100.0, MC.BulletCashFlow(1.0, 1.0, false, 0.0), 0.0)

function vecSequence(kind::Symbol, nd::Int, n::Int)
    kind == :philox && return R.AbstractRNGSeq(Random123.Philox4x(UInt64, (20130129, 20109021)), nd)
    return R.ScrambledSobolSeq(nd, n, R.Digital{nd}(Random123.Philox4x(UInt32, (20130129, 20109021))), R.joe_kuo)
end

# the call priced on blocks of `block` paths with the path generator, one block buffer reused
function vecBlocks(model, seq, withBB, n, block)
    g = MC.schemePathGen(model, 100.0, [1.0]; dt=1 / 100, method=MC.FullTruncation(withBB=withBB), withBB=withBB)
    buf, ws = MC.pathBuffer(g, block), MC.pathWorkspace(g)
    df = discountFactor(model, 1.0)
    s = 0.0
    for b in 0:cld(n, block)-1
        rows = min(block, n - b * block)
        MC.fillPaths!(buf, g, ws, seq, b * block, rows)
        @inbounds for r in 1:rows
            s += max(buf.S[r, 1, 1] - 100.0, 0.0)
        end
    end
    return df * s / n
end

_vecPrice(r::Tuple) = _vecPrice(r[1])
_vecPrice(r::Real) = Float64(r)
_vecPrice(r) = r.means[end]          # MCConvergenceResult
_vecPrice(r::AbstractVector) = _vecPrice(r[1])

function vecTime(f; reps=5)
    f()
    return median([@elapsed(f()) for _ in 1:reps])
end

function vectorizationLayouts()
    model, call, dt = vecModel(), vecCall(), 1 / 100
    rows = NamedTuple[]
    for (name, kind, bb) in (("Philox", :philox, false), ("Sobol'", :sobol, false), ("Sobol'-BB", :sobol, true))
        nd = MC.ndims(model, MC.GridConfig(model, [1.0], dt, MC.FullTruncation(withBB=bb)))
        seq() = vecSequence(kind, nd, VEC_N)
        tp = vecTime(() -> MC.simulateFullTruncationIter(seq(), model, 100.0, call, 1, VEC_N, dt; withBB=bb))
        ta = vecTime(() -> MC.simulateFullTruncation(seq(), model, 100.0, call, 1, VEC_N, dt; withBB=bb))
        tb = vecTime(() -> vecBlocks(model, seq(), bb, VEC_N, VEC_BLOCK))
        vp = _vecPrice(MC.simulateFullTruncationIter(seq(), model, 100.0, call, 1, VEC_N, dt; withBB=bb))
        va = _vecPrice(MC.simulateFullTruncation(seq(), model, 100.0, call, 1, VEC_N, dt; withBB=bb))
        vb = vecBlocks(model, seq(), bb, VEC_N, VEC_BLOCK)
        @printf("%-10s path %7.1f ms  all %7.1f ms  blocks %7.1f ms   prices %.5f %.5f %.5f\n", name, 1e3tp, 1e3ta, 1e3tb, vp, va, vb)
        push!(rows, (sequence=name, path_ms=1e3tp, all_ms=1e3ta, blocks_ms=1e3tb, price_path=vp, price_all=va, price_blocks=vb))
    end
    return DataFrame(rows)
end

@compute "vectorization_layouts" begin
    writetable("ch06_vectorization_layouts.csv", vectorizationLayouts())
end

# ---- Inverse normal on vectors (section Normally distributed numbers): erfcinv of SpecialFunctions, AS241 element by
# element, AS241 in two passes (AQFED.Math.norminv!). Time per number on a column of 4096 uniforms (the block of the path
# generators), interleaved, best of 20, and the largest relative error against a 256-bit reference in ulp, in the
# centre and in the tails. Table tbl:inverse_normal_vector. Run with threads: the reference is computed in BigFloat.
import SpecialFunctions
import Random

invErfcinv(p::Float64) = -sqrt(2) * SpecialFunctions.erfcinv(2 * p)

# Newton on Phi(z) = p in 256 bits (MPFR erfc), from the Float64 value: three steps are far below a Float64 ulp
function invReference(p::Float64)
    setprecision(BigFloat, 256) do
        P, z = big(p), big(invErfcinv(p))
        for _ in 1:3
            z -= (SpecialFunctions.erfc(-z / sqrt(big(2))) / 2 - P) / (exp(-z^2 / 2) / sqrt(2 * big(pi)))
        end
        Float64(z)
    end
end

function invMaxUlp(f, ps)
    e = zeros(length(ps))
    Threads.@threads for i in eachindex(ps)
        r = invReference(ps[i])
        e[i] = abs(f(ps[i]) - r) / abs(r) / eps()
    end
    return maximum(e)
end

function inverseNormalVector()
    rng = Random.Xoshiro(2024)
    n = 20_000
    centre = [0.075 + 0.85 * rand(rng) for _ in 1:n]
    tails = [(x = exp(log(1e-300) + (log(0.075) - log(1e-300)) * rand(rng)); rand(rng) < 0.5 ? x : 1 - max(x, 1e-15)) for _ in 1:n]
    u = rand(rng, VEC_BLOCK)
    v = similar(u)
    methods = [("erfcinv", invErfcinv, () -> (v .= invErfcinv.(u); v)),
        ("AS241", AQFED.Math.norminvAS241, () -> (v .= AQFED.Math.norminvAS241.(u); v)),
        ("AS241, two passes", AQFED.Math.norminvAS241, () -> AQFED.Math.norminv!(v, u))]
    best = fill(Inf, length(methods))
    for _ in 1:20, (k, (_, _, f)) in enumerate(methods)
        f()
        best[k] = min(best[k], @elapsed(for _ in 1:200; f(); end) / (200 * VEC_BLOCK))
    end
    rows = NamedTuple[]
    for (k, (name, g, _)) in enumerate(methods)
        uc, ut = invMaxUlp(g, centre), invMaxUlp(g, tails)
        @printf("%-18s %.2f ns per number   max error %.1f ulp (centre) %.1f ulp (tails)\n", name, 1e9best[k], uc, ut)
        push!(rows, (method=name, ns=1e9best[k], ulp_centre=uc, ulp_tails=ut))
    end
    return DataFrame(rows)
end

@compute "inverse_normal_vector" begin
    writetable("ch06_inverse_normal_vector.csv", inverseNormalVector())
end
