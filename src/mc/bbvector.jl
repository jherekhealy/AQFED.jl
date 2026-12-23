export BBCache, transformByDim!
import AQFED.Random: AbstractSeq, skipTo!, nextn! #for vectorized way

#===========================================================================
 Vectorized Brownian Bridge algorithm

 Copyright (C) 2017 Jherek Healy "Applied Quantitative Finance for Equity Derivatives"
 All right reserved.

 Permission to use, copy, modify, and distribute this software is freely
 granted, provided that this notice is preserved.
===========================================================================#
# The increment of the Brownian path between the dates k-1 and k, for all the paths of a block at once:
# W(t_k) - W(t_{k-1}). A bridge point W(t_l) is built from its left and right neighbours of the bridge and one
# column of normal numbers, recursively, on demand. Each built point is kept until the last date that uses it.
#
# The last uses are those of the dates requested in order 1, 2, ..., m (computed once per bridge). Then no point is
# built twice and at most about log2(m) + 2 columns are alive. Requested in another order, the values are the same,
# some points are only built again.

# Points kept for the current block: W(t_l) in cols[l] (nothing when not built), arrays freed for reuse in spare.
mutable struct BBCache{K,V}
    cols::Vector{Union{Nothing,V}}
    spare::Vector{V}
    releases::Vector{Vector{Int}} # releases[k]: the points whose last use is at the date k
    # the size is not needed anymore (the points are released after their last use); kept for the callers
    BBCache{K,V}(size::Int=0) where {K,V} = new{K,V}(Union{Nothing,V}[], V[], Vector{Int}[])
end

Base.show(io::IO, ::BBCache{K,V}) where {K,V} = print(io, "BBCache{$K, $V}")

# A new block of paths must not see the points of the previous one: the arrays are kept for reuse.
function Base.empty!(cache::BBCache)
    for (l, c) in enumerate(cache.cols)
        c === nothing && continue
        push!(cache.spare, c)
        cache.cols[l] = nothing
    end
    return cache
end

# the points that point l needs: its left neighbour (0 if none) and its right neighbour (0 for the last point)
function _neighbours(bb::BrownianBridgeConstruction, l::Int)
    l == length(bb.stdDev) && return 0, 0
    i = bb.pmap[l]
    j = bb.leftIndex[i]
    return (j != 1 ? j - 1 : 0), bb.rightIndex[i]
end

# the date of the last use of each point when the dates are requested in order
function _plan!(cache::BBCache{K,V}, bb::BrownianBridgeConstruction) where {K,V}
    m = length(bb.stdDev)
    lastUse = zeros(Int, m)
    function use(l, k)
        if lastUse[l] == 0
            a, b = _neighbours(bb, l)
            a > 0 && use(a, k)
            b > 0 && use(b, k)
        end
        lastUse[l] = k
    end
    for k in 1:m
        use(k, k)
        k > 1 && use(k - 1, k)
    end
    cache.releases = [Int[] for _ in 1:m]
    for l in 1:m
        push!(cache.releases[lastUse[l]], l)
    end
    cache.cols = Vector{Union{Nothing,V}}(nothing, m)
    return cache
end

function _takeArray(cache::BBCache{K,V}, like) where {K,V}
    i = findlast(a -> size(a) == size(like), cache.spare)
    return i === nothing ? V(undef, size(like)) : popat!(cache.spare, i)
end

# the normal numbers of the bridge variate i: one dimension per column of the output
function _draw!(qrng::AbstractSeq, i::Int, start::Int, out::AbstractVector)
    skipTo!(qrng, i, start, length(out))
    nextn!(qrng, i, out)
end
function _draw!(qrng::AbstractSeq, i::Int, start::Int, out::AbstractMatrix)
    n, d = size(out)
    @inbounds for di in 1:d
        skipTo!(qrng, d * (i - 1) + di, start, n)
        nextn!(qrng, d * (i - 1) + di, @view out[:, di])
    end
end

# W(t_l), built from its neighbours if not kept
function _point!(cache::BBCache{K,V}, bb::BrownianBridgeConstruction, qrng::AbstractSeq, start::Int, l::Int, like)::V where {K,V}
    c = cache.cols[l]
    c === nothing || return c
    a, b = _neighbours(bb, l)
    if b == 0 # the last point, from the first variate
        out = _takeArray(cache, like)
        _draw!(qrng, 1, start, out)
        sd = bb.stdDev[1]
        @. out *= sd
    else
        i = bb.pmap[l]
        wl, wr, sd = bb.leftWeight[i], bb.rightWeight[i], bb.stdDev[i]
        if a == 0 # no left neighbour: the bridge starts from W(0) = 0
            wb = _point!(cache, bb, qrng, start, b, like)
            out = _takeArray(cache, like)
            _draw!(qrng, i, start, out)
            @. out = wr * wb + sd * out
        else
            wa = _point!(cache, bb, qrng, start, a, like)
            wb = _point!(cache, bb, qrng, start, b, like)
            out = _takeArray(cache, like)
            _draw!(qrng, i, start, out)
            @. out = wl * wa + wr * wb + sd * out
        end
    end
    cache.cols[l] = out
    return out
end

"""
    transformByDim!(bb, qrng, start, k, output, cache)

The increments W(t_k) - W(t_{k-1}) of the Brownian bridge `bb`, for the paths `start+1, ..., start+n` at once, in
`output` (a vector of n paths, or an n × d matrix for d independent Brownian motions). Call `empty!(cache)` before a
new block of paths. The dates are best requested in order 1, 2, ..., m: no point of the bridge is then built twice.
"""
function transformByDim!(bb::BrownianBridgeConstruction, qrng::AbstractSeq, start::Int, k::Int,
    output::AbstractArray{<:AbstractFloat}, cache::BBCache)
    length(cache.cols) == length(bb.stdDev) || _plan!(cache, bb)
    wk = _point!(cache, bb, qrng, start, k, output)
    if k == 1
        output .= wk
    else
        output .= wk .- _point!(cache, bb, qrng, start, k - 1, output)
    end
    for l in cache.releases[k]
        c = cache.cols[l]
        c === nothing && continue
        push!(cache.spare, c)
        cache.cols[l] = nothing
    end
    return
end
