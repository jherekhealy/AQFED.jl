# Books of products on one generation of the paths, now in AQFED.PathLib.
include(joinpath(@__DIR__, "heston_adapter.jl"))
include(joinpath(@__DIR__, "lv_basket.jl"))
isdefined(@__MODULE__, :PathLib) || include(joinpath(@__DIR__, "path_lib.jl"))
include(joinpath(@__DIR__, "pathgen_source.jl"))
using Statistics
using AQFED.PathLib: compileAny, evalAny, Book, newBlock, evalProducts!, blockRange, priceBook, validateBook,
    priceBookStats, blockValues!, priceSeparate, bufBytes, singleAssetBook, basketBook
# the prototypes' name of PathLib.fillBook!
fill!(buf, src, ds, s, rows, n; seed, qmc) = AQFED.PathLib.fillBook!(buf, src, ds, s, rows, n; seed=seed, qmc=qmc)
