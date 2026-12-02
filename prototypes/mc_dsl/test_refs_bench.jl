using Random
# Path-by-path reference for the products, with the same normals as the engine.
# For each chunk the normals are drawn exactly as in `simulate`, and each path is then evaluated
# with scalar code. Any difference from the vectorized engine is a bug in the event semantics.
function blockwise(payoffPath, script, model, nPaths; seed=1234)
    ds = groupDates(script)
    ng = length(ds)
    Z = zeros(MCDSL.CHUNK, ng, 3)
    sc = MCDSL.allocScenarios(model, MCDSL.CHUNK, ng)
    out = Float64[]
    for c in 1:cld(nPaths, MCDSL.CHUNK)
        n = min(c * MCDSL.CHUNK, nPaths) - (c - 1) * MCDSL.CHUNK
        rng = Xoshiro(seed + 1_000_003 * c)
        randn!(rng, Z)
        MCDSL.generate!(model, sc, Z, ds)
        for p in 1:n
            push!(out, payoffPath(ds, sc.aux.W[p, :], sc.aux.IW[p, :], sc.logS[p, :]))
        end
    end
    return out
end

function refAutocall(model, obsTimes, coupon, barrier)
    T = obsTimes[end]
    return (ds, W, IW, logS) -> begin
        S0 = model.spot
        ko = false
        pv = -1.0
        for (g, t) in enumerate(ds)
            S = exp(logS[g])
            if t == 0.0
                S0 = S
            elseif t < T
                if !ko && S >= barrier * S0
                    pv += coupon * MCDSL.discountFactor(model, t, W[g], IW[g], t)
                    ko = true
                end
            else
                if !ko
                    pv += MCDSL.discountFactor(model, t, W[g], IW[g], t)
                end
            end
        end
        pv
    end
end

function refAccumulator(model, times, strike, barrier, lag, payEvery)
    return (ds, W, IW, logS) -> begin
        Q = 0.0
        ko = false
        pv = 0.0
        for (i, t) in enumerate(times)
            g = i
            S = exp(logS[g])
            if !ko
                Q += S > strike ? 1200.0 : 600.0
            end
            if !ko && S >= barrier
                pv += Q * (S - strike) * MCDSL.discountFactor(model, t, W[g], IW[g], t + lag)
                ko = true
            end
            if i % payEvery == 0
                if !ko
                    pv += Q * (S - strike) * MCDSL.discountFactor(model, t, W[g], IW[g], t)
                    Q = 0.0
                end
            end
        end
        pv
    end
end

