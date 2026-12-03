# Many payoffs on shared paths: the parallel designs of book.jl compared on four model/book pairs.
# Every design must give the same prices (same paths, block by block). Times are the minimum of a few runs.
include(joinpath(@__DIR__, "setup.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve

const N = parse(Int, get(ENV, "NPATHS", "262144"))
const DESIGNS = (:static, :dynamic, :twolevel, :pipeline, :store)
const REPS = parse(Int, get(ENV, "REPS", "3"))

r = 0.03
holee = ds -> hoLeeGen([100.0], [0.2], r, 0.01, [1.0 0.3; 0.3 1.0], ds)
heston = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
corr3 = [1.0 0.5 0.4; 0.5 1.0 0.6; 0.4 0.6 1.0]
gauss3 = ds -> hoLeeGen([100.0, 100.0, 100.0], [0.2, 0.25, 0.3], r, 0.01,
    [1.0 0.0 0.0 0.0; 0.0 1.0 0.5 0.4; 0.0 0.5 1.0 0.6; 0.0 0.4 0.6 1.0], ds)
lvModels = [flat(0.2, r, 0.0, 100.0), flat(0.25, r, 0.0, 100.0), flat(0.3, r, 0.0, 100.0)]

single = singleAssetBook()
basket = basketBook()
cases = [
    ("Ho-Lee, $(length(single)) one-asset products", single, holee),
    ("Heston, $(length(single)) one-asset products", single, ds -> hestonGen(heston, 100.0, ds)),
    ("Gaussian 3 assets, $(length(basket)) basket products", basket, gauss3),
    ("LV 3 assets, $(length(basket)) basket products", basket, ds -> lvGen(lvModels, [100.0, 100.0, 100.0], corr3, ds)),
]
only = get(ENV, "CASES", "")
sel = isempty(only) ? eachindex(cases) : parse.(Int, split(only, ","))

println("threads = ", Threads.nthreads(), "   paths = ", N)
for c in sel
    name, prods, mk = cases[c]
    book = Book(prods)
    src = mk(book.ds)
    println("\n", name, ": ", length(book.ds), " dates, one buffer ", round(bufBytes(src, book, 4096) / 2^20, digits=1), " MiB")
    ref, _ = priceBook(book, src, 8192; design=:static)
    times = Dict{Symbol,Float64}()
    for d in DESIGNS
        priceBook(book, src, 8192; design=d)                      # compile
        v, nbuf = priceBook(book, src, N; design=d)
        d == :static && (ref = v)
        diff = maximum(abs.(v .- ref))
        GC.gc()
        t = minimum(@elapsed(priceBook(book, src, N; design=d)) for _ in 1:REPS)
        times[d] = t
        println(rpad(string(d), 10), " ", lpad(round(t, digits=3), 7), " s   buffers ", lpad(nbuf, 4),
            "   max |price - static| = ", diff)
    end
    # separate runs: one generation per product on its own grid
    nSep = min(length(prods), 8)
    priceSeparate(prods[1:2], mk, 8192)
    tSep = @elapsed priceSeparate(prods[1:nSep], mk, N)
    println(rpad("separate", 10), " ", lpad(round(tSep * length(prods) / nSep, digits=3), 7),
        " s   (extrapolated from ", nSep, " products, each with its own paths)")
    # one thread, for the speedup
    t1 = Threads.nthreads()
    println("speedup of static over the serial estimate: see book_bench with -t 1")
end
