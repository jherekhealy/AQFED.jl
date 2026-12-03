# Gradient of a whole book (the sum of the product values) with the per-path grammar, on many threads.
# Model: correlated lognormal assets with a flat rate, parameters θ = (S0_1..S0_n, σ_1..σ_n, r), generated in the
# number type of θ so ForwardDiff and Enzyme see the whole computation. Fixed normals Z (Const for AD).
# Self-scheduled blocks; each worker accumulates its gradient in its own shadow. The block size goes from 4096 down
# to 1: block 1 is the per-path adjoint (one reverse sweep per path, a tape that fits in cache).
include(joinpath(@__DIR__, "book.jl"))
import .PathLib as NL
import ForwardDiff, Enzyme

struct GBMAD{T}
    r::T
end
NL.dfTo(m::GBMAD, t, W, IW, T) = exp(-m.r * T)

# Book value of the paths s+1 .. s+rows (sum over paths and products). The products and their entries are tuples, so
# the loop over products is unrolled and each call is compiled for its product (a Vector{Any} of products would make
# every call dynamic, which Enzyme differentiates slowly). The generator is plain loops over columns: a closure per
# date (ntuple do ... end) made the reverse pass 2-3 times slower.
function blockPV(θ::AbstractVector{T}, prods::Tuple, entries::Tuple, ds, Z, s, rows, L, ::Val{N}, cfg) where {T,N}
    S0s = ntuple(i -> θ[i], Val(N)); σ = ntuple(i -> θ[N+i], Val(N)); r = θ[2N+1]
    ng = length(ds)
    S = Array{T,3}(undef, rows, ng, N)
    X = Matrix{T}(undef, rows, N)            # log spots of the rows, updated date by date: plain loops, no closures
    for i in 1:N, p in 1:rows
        X[p, i] = log(S0s[i])
    end
    tp = 0.0
    for g in 1:ng
        dt = ds[g] - tp
        sq = sqrt(max(dt, 0.0))
        for i in 1:N
            drift = (r - σ[i]^2 / 2) * dt
            vol = σ[i] * sq
            for p in 1:rows
                zc = 0.0
                for j in 1:i
                    zc += L[i, j] * Z[s+p, g, j]
                end
                X[p, i] += drift + vol * zc
                S[p, g, i] = exp(X[p, i])
            end
        end
        tp = ds[g]
    end
    model = GBMAD(r); W = zeros(rows, ng)
    return sumProducts(zero(T), prods, entries, cfg, model, S, W, S0s, rows)
end
sumProducts(acc, ::Tuple{}, ::Tuple{}, cfg, model, S, W, S0s, rows) = acc
function sumProducts(acc::T, prods::Tuple, entries::Tuple, cfg, model, S, W, S0s, rows) where {T}
    pv = Vector{T}(undef, rows)
    NL.evalPaths!(pv, cfg, first(prods), first(entries), model, S, W, W, S0s)
    return sumProducts(acc + sum(pv), Base.tail(prods), Base.tail(entries), cfg, model, S, W, S0s, rows)
end
function enzymeBlock!(dθ, θ, args...)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(blockPV), Enzyme.Active,
        Enzyme.Duplicated(copy(θ), dθ), map(Enzyme.Const, args)...)
    return dθ
end

# mode :price, :forward (ForwardDiff per block) or :reverse (Enzyme per block); self-scheduled over the workers
function bookRun(mode, θ, book, Z, L, N, cfg; block=4096, nW=Threads.nthreads())
    n = size(Z, 1)
    nb = cld(n, block)
    P, E = Tuple(book.prods), Tuple(book.entries)
    counter = Threads.Atomic{Int}(0)
    acc = [zeros(mode == :price ? 1 : length(θ)) for _ in 1:nW]
    tasks = [Threads.@spawn begin
        while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
            s = (b - 1) * block
            rows = min(block, n - s)
            args = (P, E, book.ds, Z, s, rows, L, Val(N), cfg)
            if mode == :price
                acc[w][1] += blockPV(θ, args...)
            elseif mode == :forward
                acc[w] .+= ForwardDiff.gradient(x -> blockPV(x, args...), θ)
            else
                enzymeBlock!(acc[w], θ, args...)
            end
        end
    end for w in 1:nW]
    foreach(wait, tasks)
    return sum(acc) ./ n
end

function run(name, book, θ, Lc, N, n)
    cfg = PL.Logistic(0.005)                     # smoothed over 0.5% of each barrier level
    Z = randn(PL.Xoshiro(11), n, length(book.ds), N)
    L = PL.cholesky_lower(Lc)
    bookRun(:price, θ, book, Z[1:64, :, :], L, N, cfg; block=16)
    bookRun(:forward, θ, book, Z[1:64, :, :], L, N, cfg; block=16)
    bookRun(:reverse, θ, book, Z[1:64, :, :], L, N, cfg; block=16)
    tmin(f) = minimum(@elapsed(f()) for _ in 1:2)
    tp = tmin(() -> bookRun(:price, θ, book, Z, L, N, cfg))
    gF = bookRun(:forward, θ, book, Z, L, N, cfg)
    tf = tmin(() -> bookRun(:forward, θ, book, Z, L, N, cfg))
    println(name, ": ", length(book.prods), " products, ", length(θ), " inputs, ", n, " paths, threads ", Threads.nthreads())
    println("  price ", round(tp, digits=3), " s   value ", round(bookRun(:price, θ, book, Z, L, N, cfg)[1], digits=6))
    println("  ForwardDiff, block 4096: ", round(tf, digits=3), " s (", round(tf / tp, digits=1), "x price)")
    for blk in (4096, 256, 64, 16, 1)
        gE = bookRun(:reverse, θ, book, Z, L, N, cfg; block=blk)
        x = @timed bookRun(:reverse, θ, book, Z, L, N, cfg; block=blk)
        println("  Enzyme reverse, block ", lpad(blk, 4), ": ", round(x.time, digits=3), " s (", round(x.time / tp, digits=1),
            "x price)  gc ", round(x.gctime, digits=3), " s  alloc ", round(x.bytes / 2^30, digits=2), " GiB  |Enzyme - ForwardDiff| ",
            round(maximum(abs.(gE .- gF)), sigdigits=2))
    end
    println("  gradient ", round.(gF, sigdigits=5))
end

n = parse(Int, get(ENV, "NPATHS", "65536"))
if n > 0
single = Book(singleAssetBook(NL))
run("one asset", single, [100.0, 0.2, 0.03], [1.0;;], 1, n)
basket = Book(basketBook(NL))
run("three assets", basket, [100.0, 100.0, 100.0, 0.2, 0.25, 0.3, 0.03], [1.0 0.5 0.4; 0.5 1.0 0.6; 0.4 0.6 1.0], 3, n)
end
