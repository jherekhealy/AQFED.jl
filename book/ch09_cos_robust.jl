# Chapter 11 (section sec:cos_adaptive): a more robust adaptive rule for the Cos method, slower.
# Truncation interval from Chernoff bounds on the tails of X = ln(F(T)/F(0)), with the moments E[e^{pX}] = ϕ(-ip),
# and number of terms from the decay of the computed terms of the put series, not from the asymptotic decay of ϕ.
# The computation writes data/cos_robust.csv: the four examples of sec:heston_challenging and the simple delta
# Andersen-Lake set of Table tbl:heston_al_delta, against the Lambert-W rule (Cos-Adaptive).

cosMgf(cf, s, τ) = real(evaluateCharFunc(cf, -1im * s, τ)) #E[e^{sX}]

#min over p of (ln f(p) - ln ε)/p, on a geometric grid of p, stopping before the moment explosion (ln f finite and convex)
function chernoffBound(f, ε; n=48)
    best, prev, prevSlope, lp = Inf, 0.0, -Inf, 0.0
    for p in exp.(range(log(1e-2), log(64.0), length=n))
        m = f(p)
        (isfinite(m) && m > 0) || break
        l = log(m)
        slope = (l - prev) / (p - lp)
        slope < prevSlope - 1e-8 * abs(prevSlope) && break
        best = min(best, (l - log(ε)) / p)
        prev, prevSlope, lp = l, slope, p
    end
    return best
end

#number of terms: stop when 8 consecutive terms 2/(b-a) |ϕ(u_k)|/u_k², times k as an estimate of the remaining sum, are below ε
function cosRobustTerms(cf, τ, a, b, ε; maxM=2^21)
    h = π / (b - a)
    k, run = 1, 0
    while k < maxM
        u = k * h
        t = abs(evaluateCharFunc(cf, u, τ)) / u^2 * 2 / (b - a) * k
        run = t < ε ? run + 1 : 0
        run >= 8 && return k
        k += max(1, k ÷ 32)
    end
    return maxM
end

#the Cos pricer of CharFuncPricing on [a,b] from the values ϕ(u_k), k = 0..N: only a, b and N differ between the rules
function cosPricerFrom(cf, τ, a, b, phiz)
    z = (0:length(phiz)-1) .* π ./ (b - a)
    phi = @. real(phiz) * cos(-z * a) - imag(phiz) * sin(-z * a)
    return CharFuncPricing.CosCharFuncPricer(τ, a, b, Vector{Float64}(undef, length(phiz) - 1), phi, Float64(π))
end

function RobustCosPricer(cf, τ; ε=1e-10)
    a = -chernoffBound(p -> cosMgf(cf, -p, τ), ε)
    b = chernoffBound(p -> cosMgf(cf, p, τ), ε)
    M = cosRobustTerms(cf, τ, a, b, ε)
    cosPricerFrom(cf, τ, a, b, [evaluateCharFunc(cf, k * π / (b - a), τ) for k in 0:M])
end

#hybrid: Chernoff interval, Lambert-W number of terms as a start (as Cos-Adaptive), extended while the last 8 terms are not below ε
function HybridCosPricer(cf, τ; ε=1e-8, maxM=2^21)
    a = -chernoffBound(p -> cosMgf(cf, -p, τ), ε)
    b = chernoffBound(p -> cosMgf(cf, p, τ), ε)
    c0 = CharFuncPricing.cinf(CharFuncPricing.model(cf), τ)
    m = max(32, ceil(Int, CharFuncPricing.lambertW(2c0 / (ε * (b - a))) / c0 / π * (b - a)))
    h = π / (b - a)
    phi = [evaluateCharFunc(cf, k * h, τ) for k in 0:m]
    term(k) = abs(phi[k+1]) / (k * h)^2 * 2 / (b - a) * k
    run = count(k -> term(k) < ε, max(1, m - 7):m) == min(8, m) ? 8 : 0
    k = m
    while run < 8 && k < maxM
        k += 1
        push!(phi, evaluateCharFunc(cf, k * h, τ))
        run = term(k) < ε ? run + 1 : 0
    end
    cosPricerFrom(cf, τ, a, b, phi)
end

cosTerms(p) = length(p.phi) - 1

const COS_ROBUST_METHODS = [("Cos-Adaptive", (c, τ) -> makeCosCharFuncPricer(c, τ, 8)), ("Cos-Hybrid", (c, τ) -> HybridCosPricer(c, τ)),
    ("Cos-Robust", (c, τ) -> RobustCosPricer(c, τ))]

@compute "cos_robust" begin
    methods = COS_ROBUST_METHODS
    rows = NamedTuple[]
    #the four examples of sec:heston_challenging, put options, absolute error relative to the forward
    for (ex, p, τ, F, Ks) in ((1, HestonParams(1.0, 2.0, 0.0025, 0.5, 0.1), 10.0, 10000.0, (100.0, 200.0, 10000.0)),
        (2, HestonParams(0.0001, 0.1, 0.25, 0.95, 3.0), 10.0, 100.0, (100.0001, 200.0, 10000.0)),
        (3, HestonParams(0.0001, 2.0, 0.04, -0.5, 3.0), 0.1, 100.0, (100.0001, 110.0, 200.0)),
        (4, HestonParams(0.0001, 0.01, 0.0001, -0.95, 3.0), 0.0025, 100.0, (100.0001, 101.0, 110.0)))
        cf = DefaultCharFunc(p)
        ref = ALCharFuncPricer(cf, n=4000)
        for (method, make) in methods
            make(cf, τ)
            t = @elapsed q = make(cf, τ)
            r = [CharFuncPricing.priceEuropean(ref, false, K, F, τ, 1.0) for K in Ks]
            v = [CharFuncPricing.priceEuropean(q, false, K, F, τ, 1.0) for K in Ks]
            push!(rows, (Set="Example $ex", Method=method, Terms=cosTerms(q), TermsP99=cosTerms(q), MaxAbsErrorOverF=maximum(abs.(v .- r)) / F,
                MaxRelError=maximum(abs.(v .- r) ./ r), MaxVolErrorBp=NaN, Above1bp=0, Count=length(Ks), OptionsPerSec=length(Ks) / t))
        end
    end
    #mild parameters of Table tbl:heston_formulae_accuracy: 100 puts of strikes 0.4 to 1.6, F=1, build and price time (best of 20)
    strikes = collect(range(0.4, 1.6, length=100))
    for (set, p) in enumerate([HestonParams(0.1, 1.0, 0.1, -0.9, 1.0), HestonParams(0.073, 1.417, 0.082, -0.384, 0.591)]), τ in (2 / 52, 2 / 12, 2.0)
        cf = DefaultCharFunc(p)
        refp = ALCharFuncPricer(cf, n=4000)
        ref = [CharFuncPricing.priceEuropean(refp, false, k, 1.0, τ, 1.0) for k in strikes]
        for (method, make) in methods
            q = make(cf, τ)
            prices = zeros(length(strikes))
            best = Inf
            for _ in 1:20
                t = @elapsed begin
                    q = make(cf, τ)
                    for (i, k) in enumerate(strikes)
                        prices[i] = CharFuncPricing.priceEuropean(q, false, k, 1.0, τ, 1.0)
                    end
                end
                best = min(best, t)
            end
            err = abs.(prices .- ref)
            push!(rows, (Set="Mild $set T=$(round(τ, digits=3))", Method=method, Terms=cosTerms(q), TermsP99=cosTerms(q), MaxAbsErrorOverF=maximum(err),
                MaxRelError=NaN, MaxVolErrorBp=NaN, Above1bp=0, Count=length(strikes), OptionsPerSec=length(strikes) / best))
        end
    end
    #simple delta Andersen-Lake set
    sets = alBenchmarkSets()
    options, reference = alDeltaOptions(sets)
    refVols = [safeVol(options[i, j]..., reference[i, j], sets[i][1]) for i in eachindex(sets), j in eachindex(AL_DELTAS)]
    for (method, make) in methods
        prices = similar(reference)
        terms = zeros(Int, length(sets))
        t = @elapsed for i in eachindex(sets)
            τ = sets[i][1]
            q = make(alCharFunc(sets[i]), τ)
            terms[i] = cosTerms(q)
            for j in eachindex(AL_DELTAS)
                prices[i, j] = CharFuncPricing.priceEuropean(q, options[i, j][1], options[i, j][2], 100.0, τ, 1.0)
            end
        end
        vols = [safeVol(options[i, j]..., prices[i, j], sets[i][1]) for i in eachindex(sets), j in eachindex(AL_DELTAS)]
        valid = isfinite.(refVols) .& (reference .> 1e-6)
        dv = abs.(vols[valid] .- refVols[valid])
        failed = count(isnan, dv)
        dvf = filter(isfinite, dv)
        push!(rows, (Set="AL delta 1-99", Method=method, Terms=round(Int, median(terms)), TermsP99=round(Int, quantile(terms, 0.99)),
            MaxAbsErrorOverF=maximum(abs.(prices .- reference)) / 100, MaxRelError=NaN, MaxVolErrorBp=1e4maximum(dvf),
            Above1bp=count(>(1e-4), dvf) + failed, Count=length(dv), OptionsPerSec=length(prices) / t))
        @info method rows[end]
    end
    writetable("cos_robust.csv", DataFrame(rows))
end
