#A faster and more robust calibration of the surface of green.jl (same model, same parameterization, same GreenAHSurface).
#With v± = ψ±' and W = (v₋ - v₊) e^{ψ₋+ψ₊-z}, the time value added by a step is
#    u(z) = e^z (a(z) + b(z)) / (v₋(z) - v₊(z)),   a(z) = ∫_{-∞}^z e^{ψ₋(ζ)-ψ₋(z)} p(ζ) e^ζ dζ,  b(z) = ∫_z^∞ e^{ψ₊(ζ)-ψ₊(z)} p(ζ) e^ζ dζ,
#and a, b obey one-term recursions between the edges of a mesh, with positive terms and factors below one: no logarithms, no
#global normalization of ψ±, no Wronskian. The quotes are edges of the mesh, so that no segment is split at a quote.

"cumulative integration matrix from -1 to the nodes x of the polynomial through its values at x"
function cumulativeMatrix(x)
    n = length(x)
    leg(t) = (P = zeros(n + 1); P[1] = 1.0; n >= 1 && (P[2] = t); for k in 1:n-1; P[k+2] = ((2k + 1) * t * P[k+1] - k * P[k]) / (k + 1); end; P)
    V = zeros(n, n); I1 = zeros(n, n)
    for j in 1:n
        P = leg(x[j])
        for k in 0:n-1
            V[j, k+1] = P[k+1]
            I1[j, k+1] = k == 0 ? x[j] + 1 : (P[k+2] - P[k]) / (2k + 1)
        end
    end
    I1 / V
end
const NODES_PER_SEGMENT = (4, 5, 6, 8, 10, 12)
const RATE_PER_SEGMENT = (0.35, 0.7, 1.2, 2.5, 4.5, 7.0) #largest half width × rate of a segment for each number of nodes
const SWEEP_GAUSS = [begin
    x, w = QuadGK.gauss(n); C = cumulativeMatrix(x)
    (x=collect(x), w=collect(w), L=C ./ w', R=(w' .- C) ./ w')
end for n in NODES_PER_SEGMENT]
"the Chebyshev points (ascending) of degree N, their barycentric weights and the integration matrix from -1"
function ascendingCheb(N)
    t = [-cos(π * j / N) for j in 0:N]
    bw = [(-1.0)^j * (j == 0 || j == N ? 0.5 : 1.0) for j in 0:N]
    t, bw, cumulativeMatrix(t)
end
const SWEEP_N = 12
const SWEEP_CHEB = ascendingCheb(SWEEP_N)

"the three quadratic B-splines not zero at x (flat beyond the outer knots): index of the first one and their values"
function basis3(kn, x)
    K = length(kn); x = clamp(x, kn[1], kn[K])
    s = clamp(searchsortedlast(kn, x), 1, K - 1)
    while s > 1 && kn[s+1] == kn[s]; s -= 1; end
    @inbounds begin
        k(i) = kn[clamp(i, 1, K)]
        t0, t1, t2, t3 = k(s - 1), k(s), k(s + 1), k(s + 2)
        d = t2 - t1
        l1 = (t2 - x) / d; l2 = (x - t1) / d
        b1 = l1 * (t2 - x) / (t2 - t0)
        b3 = l2 * (x - t1) / (t3 - t1)
        s, (b1, 1 - b1 - b3, b3)
    end
end

"the step in the Riccati variables: elements between the knots and the forward (some bisected), nodes ascending"
struct RiccatiStep
    dt::Float64
    knots::Vector{Float64}
    edges::Vector{Float64}
    half::Vector{Float64}
    first::Vector{Int}               # first of the three coefficients of each element
    B::Array{Float64,3}              # (3, N+1, element)
    q::Matrix{Float64}
    vm::Matrix{Float64}; vp::Matrix{Float64}   # v₋, v₊ at the nodes
    Pm::Matrix{Float64}; Pp::Matrix{Float64}   # their integrals from the left edge of the element
    A::Matrix{Float64}; r::Vector{Float64}
    r4::Vector{Float64}              # r₊, r₋ of the left tail, r₊, r₋ of the right tail
    warm::Base.RefValue{Bool}
end
function elementEdges(knots)
    b = sort(unique(vcat(log.(knots), 0.0)))
    #0 = ln 1 and a knot at the forward up to rounding are the same edge
    keep = [k == 1 || b[k] - b[k-1] > 1e-13 for k in eachindex(b)]
    b[keep]
end
function RiccatiStep(knots, dt, edges)
    ne = length(edges) - 1; n1 = SWEEP_N + 1; t = SWEEP_CHEB[1]
    B = zeros(3, n1, ne); first = zeros(Int, ne); half = [(edges[e+1] - edges[e]) / 2 for e in 1:ne]
    for e in 1:ne
        mid = (edges[e] + edges[e+1]) / 2
        first[e] = basis3(knots, exp(mid))[1]
        xl, xr = knots[first[e]], knots[first[e]+1]
        for j in 1:n1
            x = clamp(exp(mid + half[e] * t[j]), xl, xr) #within the knot interval of the element
            s, b = basis3(knots, j == n1 ? prevfloat(x) : x)
            s == first[e] || (b = basis3(knots, nextfloat(x))[2])
            B[1, j, e], B[2, j, e], B[3, j, e] = b
        end
    end
    z() = zeros(n1, ne)
    RiccatiStep(dt, knots, edges, half, first, B, z(), z(), z(), z(), z(), zeros(SWEEP_N, SWEEP_N), zeros(SWEEP_N), zeros(4), Ref(false))
end
"solve A x = r in place by Gaussian elimination with partial pivoting"
function solveSmall!(A, r)
    n = length(r)
    @inbounds for k in 1:n
        p = k; m = abs(A[k, k])
        for i in k+1:n
            abs(A[i, k]) > m && (m = abs(A[i, k]); p = i)
        end
        if p != k
            for j in k:n; A[k, j], A[p, j] = A[p, j], A[k, j]; end
            r[k], r[p] = r[p], r[k]
        end
        d = 1 / A[k, k]
        @simd ivdep for i in k+1:n; A[i, k] *= d; end
        for j in k+1:n
            f = A[k, j]
            @simd ivdep for i in k+1:n; A[i, j] -= A[i, k] * f; end
        end
        f = r[k]
        @simd ivdep for i in k+1:n; r[i] -= A[i, k] * f; end
    end
    @inbounds for k in n:-1:1
        r[k] /= A[k, k]; f = r[k]
        @simd ivdep for i in 1:k-1; r[i] -= A[i, k] * f; end
    end
    r
end
"""
v on an element from its entry value (its first node going up, the last one going down), by Newton's method on the integral
form v = v_in + ∫(q + v - v²): the iterates are kept within the bounds lo ≤ v ≤ hi of the exact solution
"""
function riccatiElement!(s::RiccatiStep, v, e, vin, up, lo, hi)
    C = SWEEP_CHEB[3]; N = SWEEP_N; h = s.half[e]; A = s.A; r = s.r
    i0 = up ? 1 : N + 1; off = up ? 1 : 0
    @inbounds begin
        v[i0, e] = vin
        for it in 1:30
            for i in 1:N
                r[i] = vin - v[i+off, e]
            end
            for j in 1:N+1
                f = h * (s.q[j, e] + v[j, e] - v[j, e]^2); g = h * (2v[j, e] - 1)
                #∫ from the entry: C from -1, C - C[end] from +1
                ce = up ? 0.0 : C[N+1, j]
                @simd ivdep for i in 1:N; r[i] += (C[i+off, j] - ce) * f; end
                j == i0 && continue
                @simd ivdep for i in 1:N; A[i, j-off] = (C[i+off, j] - ce) * g; end
                A[j-off, j-off] += 1
            end
            solveSmall!(A, r)
            m = 0.0; vmax = 0.0
            for i in 1:N
                x = clamp(v[i+off, e] + r[i], lo, hi); m = max(m, abs(x - v[i+off, e])); v[i+off, e] = x
                vmax = max(vmax, abs(x))
            end
            #quadratic convergence: the next correction is of the order of h m² (or less)
            m <= 1e-13 * vmax && break
            m * m * h <= 1e-14 * vmax && m <= 1e-5 * vmax && break
        end
    end
end
"v± and their integrals for the coefficients θ"
function riccati!(s::RiccatiStep, θ)
    ne = length(s.half); n1 = SWEEP_N + 1; C = SWEEP_CHEB[3]
    @inbounds for e in 1:ne
        f = s.first[e]; θ1, θ2, θ3 = θ[f], θ[f+1], θ[f+2]
        for j in 1:n1
            σ = s.B[1, j, e] * θ1 + s.B[2, j, e] * θ2 + s.B[3, j, e] * θ3
            s.q[j, e] = 2 / (s.dt * σ^2)
        end
    end
    s.r4[1], s.r4[2] = roots(2 / (s.dt * θ[1]^2)); s.r4[3], s.r4[4] = roots(2 / (s.dt * θ[end]^2))
    if !s.warm[]
        @inbounds for e in 1:ne, j in 1:n1
            s.vm[j, e], s.vp[j, e] = roots(s.q[j, e])
        end
        s.warm[] = true
    end
    #r₊(min q) ≤ v₋ ≤ r₊(max q) over the elements so far, with a margin for the collocation error
    lo = hi = v = s.r4[1]
    @inbounds for e in 1:ne
        for j in 1:n1; r = roots(s.q[j, e])[1]; lo = min(lo, r); hi = max(hi, r); end
        riccatiElement!(s, s.vm, e, v, true, 0.98lo, 1.02hi); v = s.vm[n1, e]
    end
    lo = hi = v = s.r4[4]
    @inbounds for e in ne:-1:1
        for j in 1:n1; r = roots(s.q[j, e])[2]; lo = min(lo, r); hi = max(hi, r); end
        riccatiElement!(s, s.vp, e, v, false, 1.02lo, 0.98hi); v = s.vp[1, e]
    end
    @inbounds for e in 1:ne
        h = s.half[e]
        for j in 1:n1; s.Pm[j, e] = 0.0; s.Pp[j, e] = 0.0; end
        for k in 1:n1
            f = h * s.vm[k, e]; g = h * s.vp[k, e]
            @simd ivdep for j in 1:n1; s.Pm[j, e] += C[j, k] * f; s.Pp[j, e] += C[j, k] * g; end
        end
    end
    s
end
"elements whose v± are not resolved: the last two Chebyshev coefficients above tol times the largest value"
function unresolved(s::RiccatiStep; tol=1e-8)
    N = SWEEP_N; t = SWEEP_CHEB[1]; bad = Int[]
    for e in eachindex(s.half)
        for v in (s.vm, s.vp)
            m = maximum(abs, view(v, :, e)); c = 0.0
            for k in (N - 1, N)
                ck = 0.0
                for j in 0:N
                    ck += (j == 0 || j == N ? 0.5 : 1.0) * v[j+1, e] * cos(k * acos(clamp(t[j+1], -1.0, 1.0)))
                end
                c = max(c, abs(ck) * (k == N ? 1 : 2) / N)
            end
            c > tol * m && (push!(bad, e); break)
        end
    end
    bad
end
"W of φ± normalized at the forward: v₋(0) - v₊(0), 0 being the edge e0 of the elements"
wronskian(s::RiccatiStep, e0) = e0 <= length(s.half) ? s.vm[1, e0] - s.vp[1, e0] : s.vm[end, end] - s.vp[end, end]
"the step in the form of green.jl"
function toGreenStep(s::RiccatiStep, θ)
    ne = length(s.half); n1 = SWEEP_N + 1; e0 = argmin(abs.(s.edges))
    offm = zeros(ne + 1); offp = zeros(ne + 1)
    for e in 1:ne; offm[e+1] = offm[e] + s.Pm[n1, e]; offp[e+1] = offp[e] + s.Pp[n1, e]; end
    f(P, off) = [[P[j, e] + off[e] - off[e0] for j in n1:-1:1] for e in 1:ne]
    g(v) = [[v[j, e] for j in n1:-1:1] for e in 1:ne]
    nodes = [[(s.edges[e] + s.edges[e+1]) / 2 - s.half[e] * SWEEP_CHEB[1][n1+1-j] * -1 for j in 1:n1] for e in 1:ne]
    GreenStep{Float64}(s.dt, s.knots, collect(θ), s.edges, nodes, (f(s.Pm, offm), f(s.Pp, offp)), (g(s.vm), g(s.vp)),
        2 / (s.dt * θ[1]^2), 2 / (s.dt * θ[end]^2), wronskian(s, e0))
end

"""
the mesh of a calibration: segments between the quotes, the element edges and the breaks of the previous density, each with
the number of Gauss nodes its width × rate needs; beyond the outer knots, over the range where the previous density counts
"""
struct SweepMesh
    edges::Vector{Float64}
    elem::Vector{Int}       # element of each segment, 0 and ne + 1 for the tails
    rule::Vector{Int}
    ptr::Vector{Int}
    ζ::Vector{Float64}
    g0::Vector{Float64}     # weight × p_prev e^ζ (zero on the first step)
    wt::Vector{Float64}     # weight
    Pn::Matrix{Float64}     # interpolation from the Chebyshev nodes to the Gauss nodes (N+1, node)
    Pl::Matrix{Float64}; Pr::Matrix{Float64} # to the left and right edges of the segments
    Bn::Matrix{Float64}     # the three B-splines at the nodes
    fn::Vector{Int}         # index of the first one per segment
    iq::Vector{Int}         # edge of each quote
    i0::Int                 # edge of the forward
end
function baryRow!(row, t)
    x, bw, _ = SWEEP_CHEB; den = 0.0
    for j in eachindex(x)
        d = t - x[j]
        abs(d) < 1e-15 && (row .= 0.0; row[j] = 1.0; return row)
        row[j] = bw[j] / d; den += row[j]
    end
    row ./= den
end
function sweepMesh(s::RiccatiStep, breaks, yq, zl, zr, rate, prev)
    zL, zR = s.edges[1], s.edges[end]
    b = sort(vcat(zl, zr, s.edges, yq, filter(z -> zl < z < zr, breaks)))
    out = [b[1]]; for z in b; z - out[end] > 1e-12 && push!(out, z); end
    #the element edges and the quotes exactly
    edges = [out[1]]; rule = Int[]
    for k in 1:length(out)-1
        l, r = out[k], out[k+1]; h = (r - l) / 2
        a = h * max(50.0 * (l >= zL - 1e-12 && r <= zR + 1e-12 ? 1.0 : 0.2), rate(l), rate((l + r) / 2), rate(r))
        m = max(1, ceil(Int, a / RATE_PER_SEGMENT[end]))
        ru = something(findfirst(>=(a / m), RATE_PER_SEGMENT), length(RATE_PER_SEGMENT))
        for j in 1:m; push!(edges, j == m ? r : l + (r - l) * j / m); push!(rule, ru); end
    end
    ns = length(rule); ne = length(s.half)
    ptr = cumsum(vcat(1, [NODES_PER_SEGMENT[ru] for ru in rule])); nn = ptr[end] - 1
    ζ = zeros(nn); wt = zeros(nn); g0 = zeros(nn); elem = zeros(Int, ns); fn = zeros(Int, ns)
    n1 = SWEEP_N + 1; Pn = zeros(n1, nn); Pl = zeros(n1, ns); Pr = zeros(n1, ns); Bn = zeros(3, nn)
    for k in 1:ns
        l, r = edges[k], edges[k+1]; h = (r - l) / 2; mid = (l + r) / 2; G = SWEEP_GAUSS[rule[k]]
        e = mid < zL ? 0 : mid > zR ? ne + 1 : searchsortedlast(s.edges, mid); elem[k] = e
        fn[k] = basis3(s.knots, exp(mid))[1]
        inner = 1 <= e <= ne
        if inner
            c = (s.edges[e] + s.edges[e+1]) / 2
            baryRow!(view(Pl, :, k), clamp((l - c) / s.half[e], -1.0, 1.0)); baryRow!(view(Pr, :, k), clamp((r - c) / s.half[e], -1.0, 1.0))
        end
        for j in eachindex(G.x)
            i = ptr[k] + j - 1; ζ[i] = mid + h * G.x[j]; wt[i] = h * G.w[j]
            Bn[1, i], Bn[2, i], Bn[3, i] = basis3(s.knots, exp(ζ[i]))[2]
            inner && baryRow!(view(Pn, :, i), (ζ[i] - (s.edges[e] + s.edges[e+1]) / 2) / s.half[e])
            prev === nothing || (g0[i] = wt[i] * exp(extendedLogDensity(prev, ζ[i]) + ζ[i]))
        end
    end
    at(z) = argmin(abs.(edges .- z))
    SweepMesh(edges, elem, rule, ptr, ζ, g0, wt, Pn, Pl, Pr, Bn, fn, [at(y) for y in yq], at(0.0))
end
"ln p, log-linear beyond the outer nodes"
function extendedLogDensity(d::Density, z)
    zl, ll = d.nodes[1], d.lp[1]; zr, lr = d.nodes[end], d.lp[end]
    z < zl[1] ? ll[1] + (ll[2] - ll[1]) / (zl[2] - zl[1]) * (z - zl[1]) :
    z > zr[end] ? lr[end] + (lr[end] - lr[end-1]) / (zr[end] - zr[end-1]) * (z - zr[end]) : logDensity(d, z)
end
"out-of-the-money prices of the previous density at the quotes, by positive sums from the outer edges to the forward"
function previousPrices(m::SweepMesh, yq, prev)
    ns = length(m.elem); out = zeros(length(yq)); at = zeros(ns + 1)
    #calls: C(K_l) = C(K_r) + (K_r - K_l) M(K_r) + ∫_l^r (e^ζ - K_l) p, M the mass above; puts likewise
    C = meanTail(prev, m.edges[end]); M = 0.0
    for k in ns:-1:m.i0
        Kl, Kr = exp(m.edges[k]), exp(m.edges[k+1]); C += (Kr - Kl) * M
        for i in m.ptr[k]:m.ptr[k+1]-1; C += (exp(m.ζ[i]) - Kl) * m.g0[i]; M += m.g0[i]; end
        at[k] = C
    end
    P = 0.0; M = 0.0
    for k in 1:m.i0-1
        Kl, Kr = exp(m.edges[k]), exp(m.edges[k+1]); P += (Kr - Kl) * M
        for i in m.ptr[k]:m.ptr[k+1]-1; P += (Kr - exp(m.ζ[i])) * m.g0[i]; M += m.g0[i]; end
        k + 1 < m.i0 && (at[k+1] = P)
    end
    for j in eachindex(yq); out[j] = at[m.iq[j]]; end
    out
end

"working arrays of the sweeps"
struct SweepWork
    em::Vector{Float64}; ep::Vector{Float64}  # e^{ψ₋(ζ)-ψ₋(right edge)}, e^{ψ₊(ζ)-ψ₊(left edge)}
    dm::Vector{Float64}; dp::Vector{Float64}  # the decay of the two solutions across each segment
    V::Vector{Float64}                        # v₋ - v₊ at the edges
    a::Vector{Float64}; b::Vector{Float64}
    h::Vector{Float64}
    Ja::Matrix{Float64}; Jb::Matrix{Float64}
end
SweepWork(m::SweepMesh, nb) = (nn = length(m.ζ); ns = length(m.elem);
    SweepWork(zeros(nn), zeros(nn), zeros(ns), zeros(ns), zeros(ns + 1), zeros(ns + 1), zeros(ns + 1), zeros(nn), zeros(nb, ns + 1), zeros(nb, ns + 1)))
"ψ and v at the distance d beyond an outer knot of the solution of value 0 and slope v0 there, with the roots rp > 0 > rm"
function tailSolution(d, v0, rp, rm)
    A = (v0 - rm) / (rp - rm); B = (rp - v0) / (rp - rm)
    if d > 0
        E = B * exp((rm - rp) * d); return rp * d + log(A + E), (A * rp + E * rm) / (A + E)
    end
    E = A * exp((rp - rm) * d); rm * d + log(B + E), (B * rm + E * rp) / (B + E)
end
"the exponentials of ψ± on the mesh, and the sweeps a and b at its edges"
function sweep!(w::SweepWork, s::RiccatiStep, m::SweepMesh, first::Bool)
    ns = length(m.elem); ne = length(s.half); n1 = SWEEP_N + 1; zL, zR = s.edges[1], s.edges[end]
    rLp, rLm, rRp, rRm = s.r4; vpL = s.vp[1, 1]; vmR = s.vm[n1, ne]
    @inbounds for k in 1:ns
        e = m.elem[k]; r = m.ptr[k]:m.ptr[k+1]-1; l_, r_ = m.edges[k], m.edges[k+1]
        if 1 <= e <= ne
            ml = mr = pl = pr = vl = vr = 0.0
            @simd for j in 1:n1
                ml += m.Pl[j, k] * s.Pm[j, e]; mr += m.Pr[j, k] * s.Pm[j, e]
                pl += m.Pl[j, k] * s.Pp[j, e]; pr += m.Pr[j, k] * s.Pp[j, e]
                dv = s.vm[j, e] - s.vp[j, e]; vl += m.Pl[j, k] * dv; vr += m.Pr[j, k] * dv
            end
            w.dm[k] = exp(ml - mr); w.dp[k] = exp(pr - pl); w.V[k] = vl; w.V[k+1] = vr
            for i in r
                x = 0.0; y = 0.0
                @simd for j in 1:n1; x += m.Pn[j, i] * s.Pm[j, e]; y += m.Pn[j, i] * s.Pp[j, e]; end
                w.em[i] = exp(x - mr); w.ep[i] = exp(y - pl)
            end
        elseif e == 0
            pl, vl = tailSolution(l_ - zL, vpL, rLp, rLm); pr, vr = tailSolution(r_ - zL, vpL, rLp, rLm)
            w.dm[k] = exp(rLp * (l_ - r_)); w.dp[k] = exp(pr - pl); w.V[k] = rLp - vl; w.V[k+1] = rLp - vr
            for i in r
                w.em[i] = exp(rLp * (m.ζ[i] - r_)); w.ep[i] = exp(tailSolution(m.ζ[i] - zL, vpL, rLp, rLm)[1] - pl)
            end
        else
            ml, vl = tailSolution(l_ - zR, vmR, rRp, rRm); mr, vr = tailSolution(r_ - zR, vmR, rRp, rRm)
            w.dp[k] = exp(rRm * (r_ - l_)); w.dm[k] = exp(ml - mr); w.V[k] = vl - rRm; w.V[k+1] = vr - rRm
            for i in r
                w.ep[i] = exp(rRm * (m.ζ[i] - l_)); w.em[i] = exp(tailSolution(m.ζ[i] - zR, vmR, rRp, rRm)[1] - mr)
            end
        end
    end
    #the Dirac mass at the forward of the first step enters both sweeps at its edge
    w.a[1] = 0.0; w.b[ns+1] = 0.0
    @inbounds for k in 1:ns
        x = (first && k == m.i0 ? 1.0 : w.a[k]) * w.dm[k]
        first || (@simd for i in m.ptr[k]:m.ptr[k+1]-1; x += w.em[i] * m.g0[i]; end)
        w.a[k+1] = x
    end
    @inbounds for k in ns:-1:1
        x = (first && k + 1 == m.i0 ? 1.0 : w.b[k+1]) * w.dp[k]
        first || (@simd for i in m.ptr[k]:m.ptr[k+1]-1; x += w.ep[i] * m.g0[i]; end)
        w.b[k] = x
    end
    first && (w.a[m.i0] = 0.5; w.b[m.i0] = 0.5)
    w
end
"the time value added by the step at the edge k"
addedValue(w::SweepWork, m::SweepMesh, k) = exp(m.edges[k]) * (w.a[k] + w.b[k]) / w.V[k]
"""
∂c/∂θ at the edges of the quotes (J: quotes × coefficients): the same sweeps with the source 2 B p/σ, the density of the step at
the nodes from the cumulative integration of the polynomial through the integrands, and v₋ - v₊ there from that of the
left edge by the constancy of the Wronskian
"""
function sweepJacobian!(J, w::SweepWork, s::RiccatiStep, m::SweepMesh, θ, first::Bool)
    ns = length(m.elem); nb = length(θ)
    @inbounds for k in 1:ns
        G = SWEEP_GAUSS[m.rule[k]]; p0 = m.ptr[k] - 1; n = m.ptr[k+1] - m.ptr[k]; f = m.fn[k]
        a0 = (first && k == m.i0 ? 1.0 : w.a[k]) * w.dm[k]; b0 = (first && k + 1 == m.i0 ? 1.0 : w.b[k+1]) * w.dp[k]
        for j in 1:n
            i = p0 + j; a = a0; b = b0
            if !first
                for l in 1:n; a += G.L[j, l] * m.g0[p0+l] * w.em[p0+l]; b += G.R[j, l] * m.g0[p0+l] * w.ep[p0+l]; end
            end
            σ = m.Bn[1, i] * θ[f] + m.Bn[2, i] * θ[f+1] + m.Bn[3, i] * θ[f+2]
            #(a/em + b/ep)/(v₋ - v₊), with v₋ - v₊ = V_l dm e^{ζ-l}/(em ep)
            y = (max(a, 0.0) * w.ep[i] + max(b, 0.0) * w.em[i]) / (w.V[k] * w.dm[k] * exp(m.ζ[i] - m.edges[k]))
            w.h[i] = m.wt[i] * 4 * y / (s.dt * σ^3)
        end
    end
    Ja, Jb = w.Ja, w.Jb
    @inbounds begin
        for q in 1:nb; Ja[q, 1] = 0.0; Jb[q, ns+1] = 0.0; end
        for k in 1:ns
            d = w.dm[k]; @simd ivdep for q in 1:nb; Ja[q, k+1] = Ja[q, k] * d; end
            f = m.fn[k]; x1 = x2 = x3 = 0.0
            for i in m.ptr[k]:m.ptr[k+1]-1; g = w.em[i] * w.h[i]; x1 += g * m.Bn[1, i]; x2 += g * m.Bn[2, i]; x3 += g * m.Bn[3, i]; end
            Ja[f, k+1] += x1; Ja[f+1, k+1] += x2; Ja[f+2, k+1] += x3
        end
        for k in ns:-1:1
            d = w.dp[k]; @simd ivdep for q in 1:nb; Jb[q, k] = Jb[q, k+1] * d; end
            f = m.fn[k]; x1 = x2 = x3 = 0.0
            for i in m.ptr[k]:m.ptr[k+1]-1; g = w.ep[i] * w.h[i]; x1 += g * m.Bn[1, i]; x2 += g * m.Bn[2, i]; x3 += g * m.Bn[3, i]; end
            Jb[f, k] += x1; Jb[f+1, k] += x2; Jb[f+2, k] += x3
        end
        for (j, k) in enumerate(m.iq)
            c = exp(m.edges[k]) / w.V[k]
            for q in 1:nb; J[j, q] = c * (Ja[q, k] + Jb[q, k]); end
        end
    end
    J
end

"""
the points between the nodes of a segment: q Gauss points between consecutive nodes (and the edges), their weights on [-1, 1], and
the interpolation from the n nodes to them (points × nodes)
"""
const SUBPOINTS = Dict{Tuple{Int,Int},Tuple{Matrix{Float64},Matrix{Float64}}}()
function subPoints(n, q)
    get!(SUBPOINTS, (n, q)) do
        x, _, bw = gauss(n); xq, wq = QuadGK.gauss(q); t = vcat(-1.0, x, 1.0)
        M = zeros(q * (n + 1), n); W = zeros(q, n + 1)
        for j in 1:n+1, l in 1:q
            h = (t[j+1] - t[j]) / 2; z = (t[j] + t[j+1]) / 2 + h * xq[l]; W[l, j] = h * wq[l]
            r = bw ./ (z .- x); M[(j-1)*q+l, :] .= r ./ sum(r)
        end
        M, W
    end
end
const SUBQ = 6
"a segment of the density of a step: ψ± and v₋ - v₊ at its nodes, ψ± at its edges, ln p_prev + ζ, and ln p once computed"
mutable struct DensityCell
    l::Float64; r::Float64
    z::Vector{Float64}
    ψm::Vector{Float64}; ψp::Vector{Float64}; V::Vector{Float64}; src::Vector{Float64}
    ml::Float64; mr::Float64; pl::Float64; pr::Float64
    ia::Float64; ib::Float64   # ln of the integrals of the segment in a at its right edge and in b at its left edge
    lp::Vector{Float64}
end
function DensityCell(st::GreenStep, prev, l, r, n)
    x, w, _ = gauss(n); h = (r - l) / 2; z = (l + r) / 2 .+ h .* x
    ψm = zeros(n); ψp = zeros(n); V = zeros(n)
    for j in 1:n; ψm[j], a = psiAt(st, z[j], 1); ψp[j], b = psiAt(st, z[j], 2); V[j] = a - b; end
    src = prev === nothing ? Float64[] : [extendedLogDensity(prev, y) + y for y in z]
    c = DensityCell(l, r, z, ψm, ψp, V, src, psi(st, l, 1), psi(st, r, 1), psi(st, l, 2), psi(st, r, 2), -Inf, -Inf, Float64[])
    if prev !== nothing
        for (ψ, ref, f) in ((ψm, c.mr, :ia), (ψp, c.pl, :ib))
            m = maximum(j -> ψ[j] + src[j], 1:n); s = 0.0
            for j in 1:n; s += w[j] * exp(ψ[j] + src[j] - m); end
            setfield!(c, f, log(h * s) + m - ref)
        end
    end
    c
end
stepVol(st, z) = (t = basis3(st.knots, exp(z)); b = t[2]; b[1] * st.coeffs[t[1]] + b[2] * st.coeffs[t[1]+1] + b[3] * st.coeffs[t[1]+2])
"""
ln p at the nodes of the cell, from ln a at its left edge and ln b at its right edge: a runs up and b down from node to node, by
the positive rule of subPoints on each interval between them
"""
function cellDensity!(c::DensityCell, st, la, lb, n, T1, T2)
    M, W = subPoints(n, SUBQ); h = (c.r - c.l) / 2; q = SUBQ; lp = zeros(n)
    mul!(T1, M, c.ψm .+ c.src); mul!(T2, M, c.ψp .+ c.src)
    if max(abs(c.mr - c.ml), abs(c.pr - c.pl), abs(maximum(c.src) - minimum(c.src)), max(la, lb) - maximum(c.src)) < 200
        s0 = maximum(c.src); a = exp(la - s0); b = exp(lb - s0); A = lp
        ψ = c.ml
        @inbounds for j in 1:n
            f = c.ψm[j]; a *= exp(ψ - f); s = 0.0
            for i in 1:q; s += W[i, j] * exp(T1[(j-1)*q+i] - f - s0); end
            a += h * s; A[j] = a; ψ = f
        end
        ψ = c.pr
        @inbounds for j in n:-1:1
            f = c.ψp[j]; b *= exp(ψ - f); s = 0.0
            for i in 1:q; s += W[i, j+1] * exp(T2[j*q+i] - f - s0); end
            b += h * s; ψ = f
            lp[j] = log((A[j] + b) / (c.V[j] * st.dt / 2 * stepVol(st, c.z[j])^2)) + s0 - c.z[j]
        end
    else #a wide segment of the tails: in logarithms
        A = zeros(n); a = la; ψ = c.ml
        part(T, j, f) = (r = (j-1)*q+1:j*q; m = maximum(view(T, r)); s = 0.0; for i in 1:q; s += W[i, j] * exp(T[r[i]] - m); end; log(h * s) + m - f)
        for j in 1:n; f = c.ψm[j]; a = logaddexp(a + ψ - f, part(T1, j, f)); A[j] = a; ψ = f; end
        b = lb; ψ = c.pr
        for j in n:-1:1
            f = c.ψp[j]; b = logaddexp(b + ψ - f, part(T2, j + 1, f)); ψ = f
            lp[j] = logaddexp(A[j], b) - log(c.V[j] * st.dt / 2 * stepVol(st, c.z[j])^2) - c.z[j]
        end
    end
    c.lp = lp
end
"ln p in the cells where it is not computed yet: ln a and ln b at the edges, then cell by cell"
function fillCells!(cells, st, prev, n)
    if prev === nothing
        for c in cells
            isempty(c.lp) && (c.lp = [(c.z[j] <= 0 ? c.ψm[j] : c.ψp[j]) - log(st.W * st.dt / 2 * stepVol(st, c.z[j])^2) - 2c.z[j] for j in 1:n])
        end
        return cells
    end
    ns = length(cells); la = fill(-Inf, ns + 1); lb = fill(-Inf, ns + 1); T1 = zeros(SUBQ * (n + 1)); T2 = similar(T1)
    #beyond the outer edges the previous density is a power, and so are φ±: a and b there in closed form
    f(z) = extendedLogDensity(prev, z) + z
    zl, zr = cells[1].l, cells[end].r; sl = f(zl) - f(zl - 1) + roots(st.qL)[1]; sr = f(zr + 1) - f(zr) + roots(st.qR)[2]
    sl > 0 && (la[1] = f(zl) - log(sl)); sr < 0 && (lb[ns+1] = f(zr) - log(-sr))
    for k in 1:ns; c = cells[k]; la[k+1] = logaddexp(la[k] + c.ml - c.mr, c.ia); end
    for k in ns:-1:1; c = cells[k]; lb[k] = logaddexp(lb[k+1] + c.pr - c.pl, c.ib); end
    for k in 1:ns; isempty(cells[k].lp) && cellDensity!(cells[k], st, la[k], lb[k+1], n, T1, T2); end
    cells
end

"""
the first segments of the density: between the breaks, of width at most τ/rate and hmax, and in the tails geometrically
graded from the outer breaks, from τ/rate, where ln p is nearly linear but p decays at the rate
"""
function gradedSegments(breaks, zl, zr, rate; τ=16.0, hmax=0.25, growth=1.6)
    b = breaks; edges = [b[1]]
    for k in 1:length(b)-1
        l, r = b[k], b[k+1]; R = max(rate(l), rate((l + r) / 2), rate(r)); m = max(1, ceil(Int, (r - l) / hmax), ceil(Int, (r - l) * R / τ))
        for j in 1:m; push!(edges, j == m ? r : l + (r - l) * j / m); end
    end
    left = Float64[]; h = min(hmax, τ / 2 / rate(b[1])); z = b[1]
    while z > zl; z = z - 1.5h < zl ? zl : z - h; push!(left, z); h *= growth; end
    h = min(hmax, τ / 2 / rate(b[end])); z = b[end]
    while z < zr; z = z + 1.5h > zr ? zr : z + h; push!(edges, z); h *= growth; end
    vcat(reverse(left), edges)
end
"""
the density after the step on segments bisected where the polynomial of ln p is not resolved: its last two Legendre
coefficients, times the mass (and the first moment) of the segment, above tol, or above tailTol whatever the mass
"""
function adaptiveDensity(st, prev, edges, n; tol=1e-11, tailTol=1e-5, maxPass=8)
    x, w, _ = gauss(n)
    #P_{n-2}, P_{n-1} at the nodes, times the weights: the last Legendre coefficients
    leg = map((n - 2, n - 1)) do k
        map(eachindex(x)) do j
            a, b = 1.0, x[j]; for q in 1:k-1; a, b = b, ((2q + 1) * x[j] * b - q * a) / (q + 1); end
            w[j] * b * (2k + 1) / 2
        end
    end
    cells = [DensityCell(st, prev, edges[k], edges[k+1], n) for k in 1:length(edges)-1]
    fillCells!(cells, st, prev, n)
    for _ in 1:maxPass
        new = DensityCell[]
        for c in cells
            h = (c.r - c.l) / 2; e = max(abs(dot(leg[1], c.lp)), abs(dot(leg[2], c.lp))); m = 0.0
            #the source p_prev, interpolated within the segment, is tested as p
            prev === nothing || (e = max(e, abs(dot(leg[1], c.src)), abs(dot(leg[2], c.src)))); lo = Inf; hi = -Inf
            for j in 1:n
                f = c.lp[j] + c.z[j]; lo = min(lo, f); hi = max(hi, f); m += h * w[j] * exp(f) * max(1.0, exp(c.z[j]))
            end
            #the Gauss rule on p e^ζ: its exponent varies by hi - lo over the segment
            if (e * m > tol || e > tailTol || ((hi - lo) / 2 > RATE_PER_SEGMENT[end] && exp(hi) * h > tol)) && h > 1e-7
                mid = (c.l + c.r) / 2; push!(new, DensityCell(st, prev, c.l, mid, n), DensityCell(st, prev, mid, c.r, n))
            else
                push!(new, c)
            end
        end
        length(new) == length(cells) && break
        cells = new; fillCells!(cells, st, prev, n)
    end
    Density(vcat([c.l for c in cells], cells[end].r), n, [c.z for c in cells], [c.lp for c in cells])
end

"""
min ½ sᵀ(H + μD)s + gᵀs with lo ≤ s ≤ hi by the primal-dual active set method: the bounds hold exactly
"""
function boxStep(H, μ, D, g, lo, hi)
    n = length(g); s = zeros(n); act = zeros(Int, n)
    M = H + μ * Diagonal(D)
    for it in 1:3n
        F = findall(==(0), act)
        for i in 1:n; act[i] != 0 && (s[i] = act[i] < 0 ? lo[i] : hi[i]); end
        if !isempty(F)
            A = findall(!=(0), act)
            c = cholesky(Symmetric(M[F, F]); check=false)
            issuccess(c) || return nothing
            s[F] = -(c \ (g[F] + M[F, A] * s[A]))
        end
        λ = M * s + g; changed = false
        for i in 1:n
            if act[i] == 0
                s[i] < lo[i] ? (act[i] = -1; changed = true) : s[i] > hi[i] && (act[i] = 1; changed = true)
            elseif (act[i] < 0 && λ[i] < 0) || (act[i] > 0 && λ[i] > 0)
                #after n iterations, only additions: no cycling
                it <= n && (act[i] = 0; changed = true)
            end
        end
        changed || break
    end
    s .= clamp.(s, lo, hi)
end
"""
Levenberg-Marquardt with exact bounds. eval!(r, p) → the residuals, jac!(J, p) at the last accepted p (called just after
eval! there); stops at a relative decrease below ftol or a root mean square below rtol. Returns p, iterations, evaluations
"""
function boxLM(eval!, jac!, nr, p0, lb, ub; ftol=1e-7, rtol=1e-8, maxIter=200, μ0=1e-3, radius=Inf)
    p = clamp.(p0, lb, ub); n = length(p); r = zeros(nr); rt = zeros(nr); J = zeros(nr, n)
    eval!(r, p); f = sum(abs2, r); jac!(J, p); H = J' * J; g = J' * r; μ = μ0; ν = 2.0; ne = 1; small = 0; it = 0
    while it < maxIter && f > rtol^2 * nr
        it += 1
        dmax = maximum(diag(H)); D = [max(H[i, i], 1e-6dmax) for i in 1:n]
        s = boxStep(H, μ, D, g, max.(lb .- p, -radius), min.(ub .- p, radius))
        if s === nothing || !all(isfinite, s); μ *= ν; ν *= 2; μ > 1e14 && break; continue; end
        pt = clamp.(p .+ s, lb, ub); eval!(rt, pt); ne += 1; ft = sum(abs2, rt)
        pred = -(2 * dot(g, s) + dot(s, H * s))
        if isfinite(ft) && ft < f
            ρ = (f - ft) / max(pred, 1e-300); dec = f - ft
            p = pt; f = ft; r, rt = rt, r; jac!(J, p); H = J' * J; g = J' * r
            μ = max(μ * max(1 / 10, 1 - (2ρ - 1)^3), 1e-13); ν = 2.0
            small = dec <= ftol * f ? small + 1 : 0
            small >= 2 && break
        else
            #the model predicts no further decrease: converged
            (pred <= ftol * f || norm(s) <= 1e-12 * norm(p)) && break
            μ *= ν; ν *= 2
            μ > 1e14 && break
        end
    end
    p, it, ne, f
end

"""
the surface of calibrateGreenVols, same settings and same model, by the sweeps. window: the density of an expiry breaks at the
knots of its last `window` steps; tolV, tolP: the resolution of v± and of ln p.
knotSpacing: knots every that many at-the-money standard deviations over the quotes, at most the number of quotes plus two, instead
of `size` knots; penalty: weight of the second differences of the coefficients (1e-3 with knotSpacing=0.4 is a good choice, and
is needed above about 14 knots); lookAhead: penalize prices above the quotes of the next expiry beyond those of this one
"""
function calibrateGreenSweep(ttes, ys, vols; size=12, knotExtension=0.1, minVol=0.01, maxVol=5.0, wingFloor=0.5, c3=true, nRefine=1,
    n=12, τ=16.0, hmax=0.25, L=nothing, U=nothing, location="Uniform", tailLeft=10.0, tailRight=6.0, tolV=1e-7, tolP=1e-11, massTol=1e-9, maxRefine=4,
    window=3, weights=nothing, ftol=1e-7, rtol=1e-8, maxIter=200, μ0=0.1, radius=log(2.0), logVar=true,
    penalty=0.0, knotSpacing=nothing, lookAhead=false)
    nT = length(ttes); steps = GreenStep{Float64}[]; dens = Density[]; subs = Any[]; coeffsL = Vector{Float64}[]; knotsL = Vector{Float64}[]
    Lb, Ub = gridBounds(ttes, ys, vols; L=L, U=U); zmin, zmax = log(Lb) - tailLeft, log(Ub) + tailRight
    #at-the-money volatility: linear in the strike between the quotes around the forward, flat beyond the quotes
    function atm(i)
        y, v = ys[i], vols[i]; k = searchsortedfirst(y, 0.0)
        k == 1 ? v[1] : k > length(y) ? v[end] : v[k-1] + (v[k] - v[k-1]) * (1 - exp(y[k-1])) / (exp(y[k]) - exp(y[k-1]))
    end
    stepBreaks = Vector{Float64}[]; wPrev = 0.0; GREEN = GREEN_STATS[]
    for i in 1:nT
        first = i == 1; prev = first ? nothing : dens[i-1]
        dt = ttes[i] - (first ? 0.0 : ttes[i-1]); y = collect(Float64, ys[i]); k = exp.(y); T = ttes[i]
        wq = weights === nothing ? ones(length(y)) : weights[i]
        kn = location == "Mid-XX" ? sort(unique(vcat(PD.makeKnots(0.0, 1.0, k, 0; location="Mid-XX", L=k[1] / 2, U=2k[end])[2:end-1], 1.0))) :
             (yl = min(y[1], 0.0); yr = max(y[end], 0.0); e = knotExtension * (yr - yl); 
              #a number of knots per expiry from their spacing in at-the-money standard deviations, limited by the number of quotes
              nk = knotSpacing === nothing ? size : clamp(round(Int, (yr - yl) / (knotSpacing * atm(i) * sqrt(T))) + 1, 5, max(5, length(y) + 2));
              exp.(range(yl - e, stop=yr + e, length=nk))) #the forward within the knots
        cAtm = blackScholesFormula(true, 1.0, 1.0, atm(1)^2 * ttes[1], 1.0, 1.0)
        isC3 = first && c3; if isC3
            k0 = kn; kn = collect(Float64, PD.ahFirstKnots(k0, cAtm))
            #one-sided quotes: the double knot at the forward may replace an outer knot, which is put back
            kn[1] < 1 - 1e-12 || pushfirst!(kn, min(k0[1], 1 / k0[2], 0.999)); kn[end] > 1 + 1e-12 || push!(kn, max(k0[end], 1 / k0[end-1], 1.001))
        end
        kc, Dc3 = isC3 ? PD.ahC3Data(kn) : (0, Float64[])
        nb = length(kn) + 1
        σ0 = first ? atm(1) : sqrt(max((atm(i)^2 * T - wPrev) / dt, (2minVol)^2))
        lb = fill(minVol, nb)
        if wingFloor > 0
            wCur = max(atm(i)^2 * T, wPrev + (2minVol)^2 * dt)
            for (kk, xk) in (((1, 2), kn[1]), ((nb - 1, nb), kn[end])), q in kk
                lb[q] = max(lb[q], min(wingFloor * σ0, PD.ahFlatStepVol(xk, wPrev, wCur, dt)))
            end
        end
        free = [q for q in 2:nb-1 if q != kc]
        tr = logVar ? log : identity; itr = logVar ? exp : identity
        p = [tr(min(max(σ0, 2lb[q]), maxVol / 2)) for q in free]
        #segment widths for the rate of a local volatility down to a third of the forward volatility, then of the calibrated one
        meshRate = StepRate(0.0, 1.0, [sqrt(2 / dt) / max(minVol, σ0 / 3)])
        elEdges = elementEdges(kn)
        θ = zeros(nb); D = zeros(nb, length(free))
        #second differences of the coefficients, without the tied ones and those of the kink at the forward (first step)
        pen = penalty > 0 ? [q for q in 3:nb-2 if !(isC3 && abs(q - kc) <= 1)] : Int[]
        #quotes of the next expiry beyond those of this one: a price above theirs could not be fitted by the next step
        y2, c2, ve2 = Float64[], Float64[], Float64[]
        if lookAhead && i < nT
            for (yy, v) in zip(ys[i+1], vols[i+1])
                y[1] <= yy <= y[end] && continue
                ve = blackVega(yy, v, ttes[i+1]); ve > 1e-10 || continue
                push!(y2, yy); push!(c2, blackScholesFormula(yy >= 0, exp(yy), 1.0, v^2 * ttes[i+1], 1.0, 1.0)); push!(ve2, ve)
            end
        end
        ya = vcat(y, 0.0, y2); n0 = length(y) + 1; np = length(y) + length(pen)
        local s
        for level in 0:maxRefine
            s = RiccatiStep(kn, dt, elEdges); e0 = argmin(abs.(elEdges))
            br = reduce(vcat, stepBreaks[max(1, i - window):i-1]; init=Float64[])
            rate = first ? (z -> rateAt(meshRate, z)) : (ρ = slopeRate(prev); z -> max(rateAt(meshRate, z), ρ(z)))
            zl, zr = first ? (elEdges[1] - 30 / roots(2 / (dt * 4σ0^2))[1], elEdges[end] + 30 / -roots(2 / (dt * 4σ0^2))[2]) : stepRange(prev, elEdges[1], elEdges[end], dt, σ0)
            m = sweepMesh(s, br, ya, zl, zr, rate, prev); w = SweepWork(m, nb)
            otm0 = first ? zeros(length(ya)) : previousPrices(m, ya, prev)
            J0 = zeros(length(ya), nb); iv = zeros(length(y)); Jfull = zeros(length(y), nb)
            function coefficients!(p)
                for (r, q) in enumerate(free); θ[q] = itr(p[r]); end
                θ[1] = θ[2]; θ[nb] = θ[nb-1]
                if isC3
                    cA = cAtm
                    for _ in 0:nRefine
                        PD.ahApplyC3!(θ, kc, Dc3, cA); riccati!(s, θ); cA = 1 / wronskian(s, e0)
                    end
                else
                    riccati!(s, θ)
                end
            end
            function eval!(r, p)
                coefficients!(p); sweep!(w, s, m, first)
                for j in eachindex(y)
                    iv[j] = otmVol(otm0[j] + addedValue(w, m, m.iq[j]), y[j], T); r[j] = wq[j] * (iv[j] - vols[i][j])
                end
                for (l, q) in enumerate(pen); r[length(y)+l] = penalty * (θ[q+1] - 2θ[q] + θ[q-1]); end
                for l in eachindex(y2)
                    e = otm0[n0+l] + addedValue(w, m, m.iq[n0+l]) - c2[l]; r[np+l] = max(e, 0.0) / ve2[l]
                end
            end
            function jac!(J, p)
                sweepJacobian!(J0, w, s, m, θ, first)
                fill!(D, 0.0); for (r, q) in enumerate(free); D[q, r] = logVar ? θ[q] : 1.0; end
                D[1, :] .= D[2, :]; D[nb, :] .= D[nb-1, :]
                if isC3
                    cA = 1 / wronskian(s, e0); den = Dc3[kc] + 1 / (2cA); sC = sum(θ[q] * Dc3[q] for q in 1:nb if q != kc)
                    b = -sC / (2cA^2 * den^2); Ja = view(J0, length(y) + 1, :)
                    c = [q == kc ? 0.0 : (-Dc3[q] / den + b * Ja[q]) / (1 - b * Ja[kc]) for q in 1:nb]
                    D[kc, :] .= vec(c' * D)
                end
                mul!(view(J, 1:length(y), :), view(J0, 1:length(y), :), D)
                for (l, q) in enumerate(pen); J[length(y)+l, :] .= penalty .* (view(D, q + 1, :) .- 2 .* view(D, q, :) .+ view(D, q - 1, :)); end
                for l in eachindex(y2)
                    J[np+l, :] .= otm0[n0+l] + addedValue(w, m, m.iq[n0+l]) > c2[l] ? vec(view(J0, n0 + l, :)' * D) ./ ve2[l] : 0.0
                end
                for j in eachindex(y); J[j, :] .*= wq[j] / blackVega(y[j], iv[j], T); end
            end
            p, it, nev, f = boxLM(eval!, jac!, np + length(y2), p, tr.(lb[free]), fill(tr(maxVol), length(free)); ftol=ftol, rtol=rtol, maxIter=maxIter, μ0=μ0, radius=radius)
            GREEN !== nothing && push!(GREEN, (i, it, nev, level))
            coefficients!(p)
            #the resolution of v± and of the mesh at the calibrated local volatility: refined where needed, and polished
            bad = unresolved(s; tol=tolV); own = sweepRate(kn, θ, dt)
            coarse = any(k -> 1 <= m.elem[k] <= length(s.half) && (m.edges[k+1] - m.edges[k]) / 2 * max(rateAt(own, m.edges[k]), rateAt(own, m.edges[k+1])) >
                              1.5RATE_PER_SEGMENT[m.rule[k]], eachindex(m.elem))
            (level == maxRefine || (isempty(bad) && !coarse)) && break
            elEdges = sort(vcat(elEdges, [(elEdges[e] + elEdges[e+1]) / 2 for e in bad]))
            coarse && (meshRate = StepRate(own.z0, own.h, max.(own.R, meshRate.R[1])))
        end
        st = toGreenStep(s, θ)
        zl, zr = decayRange(st, first ? zmin : min(zmin, prev.edges[1]), first ? zmax : max(zmax, prev.edges[end]))
        br = reduce(vcat, stepBreaks[max(1, i - window):i-1]; init=Float64[])
        edges = gradedSegments(mergeBreaks(br, elementEdges(kn)), zl, zr, rateOf([sweepRate(kn, θ, dt)]); τ=τ, hmax=hmax)
        d = adaptiveDensity(st, prev, edges, n; tol=tolP)
        #the step keeps the mass and the mean: a defect refines the segments, whatever the local tests missed
        m0, m1 = first ? (1.0, 1.0) : moments(prev)
        for level in 1:3
            a0, a1 = moments(d); max(abs(a0 - m0), abs(a1 - m1)) <= massTol && break
            e = d.edges; d = adaptiveDensity(st, prev, sort(vcat(e, (e[1:end-1] .+ e[2:end]) ./ 2)), n; tol=tolP / 10^level)
        end
        #the elements per knot interval, for the partial steps of the interpolation in time
        push!(subs, (nothing, ceil(Int, maximum(diff(elementEdges(kn))) / minimum(diff(elEdges)) - 1e-6)))
        length(elEdges) == length(elementEdges(kn)) && (subs[end] = (nothing, 1))
        push!(steps, st); push!(dens, d); push!(coeffsL, copy(θ)); push!(knotsL, kn)
        push!(stepBreaks, elementEdges(kn))
        wPrev = otmVol(otmPrice(d, 0.0), 0.0, T)^2 * T
    end
    GreenAHSurface(collect(Float64, ttes), steps, dens, knotsL, coeffsL, (zmin, zmax), n, subs, 1, [Density[] for _ in 1:nT])
end
"the rate of stepRate on a grid of a sixth of the smallest useful spacing of the knots"
function sweepRate(kn, θ, dt)
    a, b = log(kn[1]), log(kn[end]); m = 8length(kn); h = (b - a) / m
    σ(z) = (t = basis3(kn, exp(z)); c = t[2]; c[1] * θ[t[1]] + c[2] * θ[t[1]+1] + c[3] * θ[t[1]+2])
    StepRate(a, h, [sqrt(2 / dt) / σ(a + j * h) for j in 0:m])
end
"the slope of ln p e^ζ of a density as a rate, constant over each of its segments"
function slopeRate(d::Density)
    R = [(q = d.lp[k] .+ d.nodes[k]; (maximum(q) - minimum(q)) / (d.nodes[k][end] - d.nodes[k][1])) for k in eachindex(d.nodes)]
    z -> R[clamp(searchsortedlast(d.edges, z), 1, length(R))]
end
mergeBreaks(a, b) = (c = sort(vcat(a, b)); c[[k == 1 || c[k] - c[k-1] > 1e-12 for k in eachindex(c)]])
"""
the range of the density of a step: until its mass on the left, of rate r₊ - 1, and its mean on the right, of rate -r₋, have
decayed by e⁻³⁰; the graded segments make a long range cheap (right end at most 600, e^{600} being a finite number)
"""
function decayRange(st::GreenStep, zl, zr)
    min(zl, log(st.knots[1]) - 30 / (roots(st.qL)[1] - 1)), max(zr, min(log(st.knots[end]) + 30 / -roots(st.qR)[2], 600.0))
end
"the range of the mesh: that of the previous density, and for the Jacobian that of φ± times the density of the step"
function stepRange(prev, zL, zR, dt, σ0)
    l, r = massRange(prev, zL, zR); rp, rm = roots(2 / (dt * 4σ0^2))
    min(l, zL - 30 / (2rp - 1)), max(r, zR + 30 / (1 - 2rm))
end
"the range beyond the outer knots where the previous density counts: until p e^ζ (left) and p e^{2ζ} (right) have decayed by e^{-38}"
function massRange(d::Density, zL, zR)
    l = extendedLogDensity(d, zL) + zL; r = extendedLogDensity(d, zR) + 2zR; hl = hr = 0.05
    while hl < 100 && extendedLogDensity(d, zL - hl) + zL - hl > l - 38; hl *= 1.3; end
    while hr < 100 && extendedLogDensity(d, zR + hr) + 2(zR + hr) > r - 38; hr *= 1.3; end
    zL - hl, zR + hr
end
