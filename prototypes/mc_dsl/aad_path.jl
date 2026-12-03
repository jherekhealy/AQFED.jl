# Gradient cost of the two rule styles on the same model and the same normals: lognormal spot with a flat rate,
# parameters (S0, sigma, r), the 24-date autocall with a smoothed barrier.
#   broadcast: the rules of payoff_lib (PL.autocall) on columns of paths, as evalBlock
#   per path:  the rules of path_rules.jl (P2.autocall) on one path at a time, as evalScalar
# Gradients by ForwardDiff and Enzyme (reverse), checked against each other; times are minimums of a few runs.
include(joinpath(@__DIR__, "path_rules.jl"))
import ForwardDiff, Enzyme

function gbmPaths(θ::AbstractVector{T}, ds, Z) where {T}
    S0, σ, r = θ[1], θ[2], θ[3]
    n, ng = size(Z)
    S = Matrix{T}(undef, n, ng)
    for p in 1:n
        x = log(S0)
        tp = 0.0
        for g in 1:ng
            dt = ds[g] - tp
            if dt > 0
                x += (r - σ^2 / 2) * dt + σ * sqrt(dt) * Z[p, g]
            end
            S[p, g] = exp(x)
            tp = ds[g]
        end
    end
    return S
end

payDisc(::Tuple{}, r) = 0.0
payDisc(pays::Tuple, r) = first(pays).amount * exp(-r * first(pays).date) + payDisc(Base.tail(pays), r)

# per-path rules: entries outside, paths inside, the state in one column per field
function pricePath(θ::AbstractVector{T}, prod, entries, ds, Z, cfg) where {T}
    S = gbmPaths(θ, ds, Z)
    n = size(Z, 1)
    cols = map(v -> fill(T(v), n), prod.state)
    pv = zeros(T, n)
    for e in entries
        rulePath!(prod.rules[e.k].f, cols, pv, cfg, S, e.g, e.t, e.tp, θ[1], θ[3])
    end
    return sum(pv) / n
end

function rulePath!(f::F, cols::C, pv, cfg, S, g, t, tp, S0, r) where {F,C}
    @inbounds for p in eachindex(pv)
        st = map(c -> c[p], cols)
        s = S[p, g]
        m = PathMarket(cfg, (s,), s, (S0,), S0, t, tp)
        sets, pays = PL.decode(f(st, m))
        pv[p] += payDisc(pays, r)
        writeState!(cols, sets, p)
    end
end

# broadcast rules: the rule sees whole columns, as in evalBlock
function priceBroadcast(θ::AbstractVector{T}, prod, entries, ds, Z, cfg) where {T}
    S = gbmPaths(θ, ds, Z)
    n = size(Z, 1)
    r = θ[3]
    pv = zeros(T, n)
    st = NamedTuple{keys(prod.state)}(Tuple(PL.initValue(v, zero(T)) for v in values(prod.state)))
    for e in entries
        Ss = [S[:, e.g]]
        m = PL.Market(cfg, Ss, Ss[1], e.t, e.tp)
        sets, pays = PL.decode(prod.rules[e.k].f(st, m))
        for pay in pays
            pv .+= pay.amount .* exp(-r * pay.date)
        end
        st = map(PL.materialize, merge(st, sets))
    end
    return sum(pv) / n
end

obs = collect(1:24) ./ 12
pOld = PL.autocall(obs=obs, coupon=0.05 / 12, barrier=1.0)
pNew = P2.autocall(obs=obs, coupon=0.05 / 12, barrier=1.0)
ds, eOld = PL.compileProduct(pOld)
ds2, eNew = PL.compileProduct(pNew)
ds == ds2 || error("grids differ")
n = parse(Int, get(ENV, "NPATHS", "100000"))
Z = randn(PL.Xoshiro(42), n, length(ds))
cfg = PL.Logistic(0.5)
θ0 = [100.0, 0.2, 0.03]

fOld = θ -> priceBroadcast(θ, pOld, eOld, ds, Z, cfg)
fNew = θ -> pricePath(θ, pNew, eNew, ds, Z, cfg)
function enzymeGrad(f, θ)
    dθ = zeros(length(θ))
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(copy(θ), dθ))
    return dθ
end
tmin(f) = (f(); minimum(@elapsed(f()) for _ in 1:3))

println("paths ", n, "   price broadcast ", fOld(θ0), "   per path ", fNew(θ0), "   diff ", abs(fOld(θ0) - fNew(θ0)))
for (nm, f) in (("broadcast", fOld), ("per path", fNew))
    gF = ForwardDiff.gradient(f, θ0)
    gE = enzymeGrad(f, θ0)
    tp = tmin(() -> f(θ0))
    tf = tmin(() -> ForwardDiff.gradient(f, θ0))
    te = tmin(() -> enzymeGrad(f, θ0))
    ap = @allocated f(θ0)
    ae = @allocated enzymeGrad(f, θ0)
    println(rpad(nm, 10), " price ", round(tp, digits=4), " s (", round(ap / 2^20, digits=1), " MiB)   ForwardDiff ",
        round(tf, digits=4), " s (", round(tf / tp, digits=2), "x)   Enzyme ", round(te, digits=4), " s (", round(te / tp, digits=2),
        "x, ", round(ae / 2^20, digits=1), " MiB)   |Enzyme - ForwardDiff| ", maximum(abs.(gE .- gF)), "   grad ", round.(gF, sigdigits=6))
end
