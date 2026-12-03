# Per-path evaluation of the rules: the rule runs on the numbers of one path (scalars, and tuples for several
# assets), in a loop over the rows of the block. The state lives in one column per field, allocated once per block,
# so nothing is allocated per date or per path when the rule itself does not allocate.
# The same rule closures as evalBlock are used: broadcasting on scalars and tuples gives scalars and tuples.
include(joinpath(@__DIR__, "book.jl"))

# The market of one path at one date: spots as a tuple (m.Ss) and asset 1 (m.S), the initial spots (m.S0s, m.S0),
# the date and the payment date of the rule. T is the number type (Float64, or a dual number for AD).
struct PathMarket{C,N,T}
    cfg::C
    Ss::NTuple{N,T}
    S::T
    S0s::NTuple{N,T}
    S0::T
    t::Float64
    payDate::Float64
end
PL.above(m::PathMarket, a, b) = PL.indicator(m.cfg, a - b)

# initial value of a state field for one path: a number, or a tuple for a vector field
scalarInit(v::AbstractVector) = Tuple(Float64.(v))
scalarInit(v) = Float64(v)

function evalScalar(cfg, prod::PL.Product, entries, model, buf::PL.PathBlock, rows::Int, ::Val{N}) where {N}
    cols = map(v -> fill(scalarInit(v), rows), prod.state)
    pv = zeros(rows)
    for e in entries
        applyRule!(prod.rules[e.k].f, cols, pv, cfg, model, buf, e.g, e.t, e.tp, rows, Val(N))   # one dispatch per date
    end
    return pv
end

function applyRule!(f::F, cols::C, pv, cfg, model, buf, g, t, tp, rows, ::Val{N}) where {F,C,N}
    S, W, IW = buf.S, buf.W, buf.IW
    S0s = ntuple(i -> Float64(model.spots[i]), Val(N))
    @inbounds for r in 1:rows
        st = map(c -> c[r], cols)
        Ss = ntuple(i -> S[r, g, i], Val(N))
        m = PathMarket(cfg, Ss, Ss[1], S0s, S0s[1], t, tp)
        sets, pays = PL.decode(f(st, m))
        pv[r] += payValue(pays, model, t, W[r, g], IW[r, g])
        writeState!(cols, sets, r)
    end
    return pv
end

payValue(::Tuple{}, model, t, W, IW) = 0.0
payValue(pays::Tuple, model, t, W, IW) =
    first(pays).amount * PL.dfTo(model, t, W, IW, first(pays).date) + payValue(Base.tail(pays), model, t, W, IW)

writeState!(cols, ::NamedTuple{()}, r) = nothing
function writeState!(cols, sets::NamedTuple{K}, r) where {K}
    c = cols[K[1]]
    @inbounds c[r] = sets[K[1]]
    writeState!(cols, Base.tail(sets), r)
end

function evalScalarProducts!(pvs, book, src, buf, s, rows, ks)
    N = Val(length(src.spots))
    for k in ks
        pvs[k][s+1:s+rows] .= evalScalar(PL.Digital(), book.prods[k], book.entries[k], src, buf, rows, N)
    end
end
