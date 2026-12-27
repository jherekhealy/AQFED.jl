# Listed option chains shared by the tests and the papers, stored in test/data/chains (see the README.md there).
# From another project: include(joinpath(pkgdir(AQFED), "test", "chain_data.jl"))
using DelimitedFiles

const CHAIN_DIR = joinpath(@__DIR__, "data", "chains")
"names of the chains, for loadOptionChain and loadChainQuotes"
const OPTION_CHAINS = ("ant20261224", "spx20261224", "ndx20261224", "qqq20261224", "ant20261223", "btc20261223")

"""
    OptionChainData

implied volatilities of the out-of-the-money options of a chain, one vector per expiry. `ys` are the log-moneynesses ln(K/F), `vols` the
Black volatilities of the mid prices, `bids` and `asks` those of the bid and ask prices, `listed` the number of listed strikes.
"""
struct OptionChainData
    name::String
    ttes::Vector{Float64}
    forwards::Vector{Float64}
    dfs::Vector{Float64}
    ys::Vector{Vector{Float64}}
    vols::Vector{Vector{Float64}}
    bids::Vector{Vector{Float64}}
    asks::Vector{Vector{Float64}}
    listed::Vector{Int}
end

"file of the implied volatilities of a chain, or of its quotes"
chainFile(name::AbstractString; quotes::Bool=false) = quotes ? joinpath(CHAIN_DIR, "quotes", name * ".csv") : joinpath(CHAIN_DIR, name * ".csv")

"implied volatilities of the chain `name`, for example \"spx20261224\""
function loadOptionChain(name::AbstractString)
    m = readdlm(chainFile(name), ',', Float64, skipstart=1)
    ttes = unique(m[:, 1]); I = [findall(==(t), m[:, 1]) for t in ttes]; f = first.(I)
    col(c) = [m[i, c] for i in I]
    return OptionChainData(name, ttes, m[f, 2], m[f, 3], col(5), col(6), col(7), col(8), Int.(m[f, 4]))
end

"bid and ask prices of the calls and puts of the chain `name`: one named tuple of vectors per expiry"
function loadChainQuotes(name::AbstractString)
    m = readdlm(chainFile(name, quotes=true), ',', header=true)[1]; days = all(isinteger, m[:, 2]) ? Int.(m[:, 2]) : Float64.(m[:, 2]) #fractional for bitcoin
    return map(sort(unique(days))) do d
        r = findall(==(d), days); r = r[sortperm(Float64.(m[r, 3]))]; c(j) = Float64.(m[r, j])
        (days=d, strikes=c(3), callBids=c(4), callAsks=c(5), putBids=c(6), putAsks=c(7))
    end
end
