# Market smiles shared by the tests and the book figures (book/ch07_*.jl), stored in test/data/smiles.
# Each file has the columns Strike, Vol, Weight, Forward, Expiry (one maturity per file).
using CSV, SpecialFunctions

struct SmileData
    name::String
    tte::Float64
    forward::Float64
    strikes::Vector{Float64}
    vols::Vector{Float64}
    weights::Vector{Float64}
end

const SMILE_DIR = joinpath(@__DIR__, "data", "smiles")

#tick size of the smiles whose far wings carry one-sided prices (SPXW: 0.05 below 3)
const SMILE_TICK = Dict("spxw170324_170316" => 0.05)

"""
    isOneSided(name, strikes, vols, forward, tte)

quotes with a one-sided price: bid zero and ask one tick, that is an out-of-the-money mid price of at most half a tick.
Such a quote only bounds the price from above, it is not a price.
"""
function isOneSided(name::AbstractString, strikes, vols, forward, tte)
    haskey(SMILE_TICK, name) || return falses(length(strikes))
    otm(k, v) = (d = v * sqrt(tte); d1 = log(forward / k) / d + d / 2; k >= forward ? forward * _ncdf(d1) - k * _ncdf(d1 - d) : k * _ncdf(d - d1) - forward * _ncdf(-d1))
    return [otm(k, v) <= 0.51 * SMILE_TICK[name] for (k, v) in zip(strikes, vols)]
end
_ncdf(x) = 0.5 * erfc(-x / sqrt(2))

"""
    loadSmile(name; dropOneSided=true)

the smile `name` of test/data/smiles, without its one-sided quotes unless `dropOneSided=false`.
"""
function loadSmile(name::AbstractString; dropOneSided::Bool=true)
    f = CSV.File(joinpath(SMILE_DIR, name * ".csv"))
    K, v = collect(Float64, f.Strike), collect(Float64, f.Vol)
    keep = dropOneSided ? .!isOneSided(name, K, v, f.Forward[1], f.Expiry[1]) : trues(length(K))
    return SmileData(name, f.Expiry[1], f.Forward[1], K[keep], v[keep], collect(Float64, f.Weight)[keep])
end

logmoneyness(d::SmileData) = log.(d.strikes ./ d.forward)

#Kahale example: implied volatility surface on a grid of expiries and strikes
function loadKahaleSurface()
    f = CSV.File(joinpath(SMILE_DIR, "kahale.csv"))
    expiries = unique(collect(f.Expiry))
    strikes = unique(collect(f.Strike))
    vols = permutedims(reshape(collect(f.Vol), length(strikes), length(expiries)))
    return (spot=f.Spot[1], r=f.Rate[1], q=f.Dividend[1], expiries=expiries, strikes=strikes, vols=vols)
end

#implied volatility surface (Expiry, Forward, Strike, Vol) on a grid of expiries and strikes
function loadSurface(name::AbstractString)
    f = CSV.File(joinpath(SMILE_DIR, name * ".csv"))
    expiries = unique(collect(f.Expiry))
    strikes = unique(collect(f.Strike))
    forwards = [f.Forward[findfirst(==(t), f.Expiry)] for t in expiries]
    vols = permutedims(reshape(collect(f.Vol), length(strikes), length(expiries)))
    return (expiries=expiries, forwards=forwards, strikes=strikes, vols=vols)
end
