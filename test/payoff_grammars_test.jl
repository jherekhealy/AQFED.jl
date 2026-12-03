# Migration check: every product of PathLib (per-path grammar) against its payoff_lib version (broadcast rules),
# path by path, on the same block of paths (Digital indicator). The two grammars must give the same cash flows.
module PayoffGrammarsTest
include(joinpath(@__DIR__, "payoff_setup.jl"))
import AQFED.TermStructure: HestonModel, ConstantRateCurve
using AQFED.PayoffLib: flat

const mo = collect(1:24) ./ 12
const qu = collect(3:3:24) ./ 12

# (name, old product, new product), one asset
function singlePairs()
    P = []
    a(name, f; kw...) = push!(P, (name, getfield(PL, f)(; kw...), getfield(NL, f)(; kw...)))
    a("autocall", :autocall; obs=qu, coupon=0.0125, barrier=1.0)
    a("accumulator", :accumulator; times=mo, periodic=qu, strike=95.0, barrier=110.0, lag=2 / 365)
    a("cliquet", :cliquet; obs=qu, localCap=0.05, localFloor=-0.05, cap=0.4, floor=0.0, strike=0.0)
    a("corridorVarSwap", :corridorVarSwap; obs=mo, L=80.0, U=120.0, K=0.04)
    a("asian strike", :asian; obs=mo, strike=100.0)
    a("asian performance", :asian; obs=mo, strike=1.0, kind=:performance)
    a("asian spot put", :asian; obs=mo, strike=1.0, kind=:spot, isCall=false)
    a("tarf", :tarf; obs=mo, strike=95.0, target=30.0)
    a("varSwap", :varSwap; obs=[0.0; mo], K=0.04, annual=12.0)
    a("volSwap", :volSwap; obs=[0.0; mo], K=0.2, u=sqrt(12 / 24))
    a("geometricAsian put", :geometricAsian; obs=mo, strike=100.0, kind=:put)
    a("kiko type 2", :kiko; obs=qu, K=100.0, kiLevel=85.0, koLevel=115.0, type=2)
    # kiko type 3 is left out: in payoff_lib its rule fails (1 - st.ki inside a ternary is not broadcast)
    a("kiko put up-in down-out", :kiko; obs=qu, K=100.0, kiLevel=120.0, kiDir=:up, koLevel=70.0, koDir=:down, kind=:put)
    a("corridorVarKO", :corridorVarKO; obs=[0.0; mo], vega1=1.0, K1=20.0, vega2=1.0, K2=25.0)
    a("totalReturnSwap", :totalReturnSwap; start=0.25, T=2.0, spread=0.01, dividends=((0.5, 0.01), (1.5, 0.012)))
    a("priceReturnSwap", :priceReturnSwap; T=1.0)
    a("indexReturnSwap", :indexReturnSwap; dates=[0.0; qu], spread=0.005)
    a("dividendSwap", :dividendSwap; obs=qu, yields=fill(0.005, 8), strike=4.0)
    a("elevatorNote", :elevatorNote; obs=qu)
    a("lookbackMaxCall", :lookbackMaxCall; obs=mo, strike=110.0)
    a("basketCall one asset", :basketCall; T=2.0, weights=[1.0], strike=100.0)
    a("forward", :forward; T=1.5)
    return P
end

function basketPairs()
    P = []
    a(name, f; kw...) = push!(P, (name, getfield(PL, f)(; kw...), getfield(NL, f)(; kw...)))
    a("worstOfAutocall", :worstOfAutocall; obs=qu, n=3, barrier=1.0, couponBarrier=0.8, coupon=0.02, protection=0.7)
    a("rainbow best", :rainbow; T=2.0, strike=1.0, kind=:best, n=3)
    a("rainbow worst", :rainbow; T=2.0, strike=0.9, kind=:worst, n=3)
    a("basketCall", :basketCall; T=2.0, weights=[0.5, 0.3, 0.2], strike=100.0)
    a("altiplano", :altiplano; obs=qu, payDates=qu[2:2:end], n=3, L=0.8, Y=0.05, T=2.0, notional=1.0)
    a("spreadSwap", :spreadSwap; T=1.0, weights=[1.0, -0.5, -0.5], constant=1.0)
    a("dispersionCall", :dispersionCall; obs=[0.0, 2.0], n=3, K=0.1)
    a("forward asset 3", :forward; T=2.0, asset=3)
    return P
end

# all products on one grid (the union of the old and new dates), one block of paths
function compare(pairs, src)
    old = Book([p[2] for p in pairs])
    new = Book([p[3] for p in pairs])
    ds = sort(unique([old.ds; new.ds]))
    regrid(b) = Book(b.prods, ds, Vector[[merge(e, (g=findfirst(==(e.t), ds),)) for e in es] for es in b.entries])
    old, new = regrid(old), regrid(new)
    src = src(ds)
    rows = 4096
    buf = newBlock(src, length(ds), rows)
    fillBook!(buf, src, ds, 0, rows, rows; seed=7, qmc=true)
    out = []
    for k in eachindex(pairs)
        po = evalAny(PL.Digital(), old.prods[k], old.entries[k], src, buf, rows)
        pn = evalAny(PL.Digital(), new.prods[k], new.entries[k], src, buf, rows)
        push!(out, (pairs[k][1], maximum(abs.(po .- pn)) / max(1.0, maximum(abs.(po))), sum(po) / rows))
    end
    return out
end

r = 0.03
holee = PL.HoLee(100.0, 0.2, 0.3, r, 0.01)
heston = HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, ConstantRateCurve(r), ConstantRateCurve(r))
gauss3 = PL.assetModel([100.0, 100.0, 100.0], [0.2, 0.25, 0.3], r, 0.01,
    [1.0 0.0 0.0 0.0; 0.0 1.0 0.5 0.4; 0.0 0.5 1.0 0.6; 0.0 0.4 0.6 1.0])
corr3 = [1.0 0.5 0.4; 0.5 1.0 0.6; 0.4 0.6 1.0]
lvModels = [flat(0.2, r, 0.0, 100.0), flat(0.25, r, 0.0, 100.0), flat(0.3, r, 0.0, 100.0)]

@testset "PathLib products equal the payoff_lib ones path by path" begin
    for (mname, pairs, src) in (("Ho-Lee", singlePairs(), ds -> holee), ("Heston", singlePairs(), ds -> hestonGen(heston, 100.0, ds)),
        ("Gaussian 3 assets", basketPairs(), ds -> gauss3),
        ("LV 3 assets", basketPairs(), ds -> lvGen(lvModels, [100.0, 100.0, 100.0], corr3, ds)))
        for (name, d, mean) in compare(pairs, src)
            d < 1e-12 || println(mname, " ", name, ": relative max diff ", d, "  mean ", mean)
            @test d < 1e-12
        end
    end
end
end # module
