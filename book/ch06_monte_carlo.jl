# Chapter 6: Monte-Carlo, theta of a vanilla and of a one-touch option.

# Ratio of the standard errors of the theta of a forward contract (mu = 0), incremental over Brownian bridge, daily
# steps over one year: the exact formula of the Wilmott article, and simulated ratios. Only W(T) matters for the forward:
# incremental W(T) = sqrt(t1) Z1 + sqrt(T - t1) Y, shifted by delta sqrt(t1 - delta) Z1 + sqrt(T - t1) Y; bridge
# W(T) = sqrt(T) Z1, shifted sqrt(T - delta) Z1. Pseudo-random numbers, 2^20 paths per delta, threads.
import Random
using Statistics: std
function thetaRatioMC(vol, T, t1, deltas; n=2^20, seed=2018)
    ratios = zeros(length(deltas))
    Threads.@threads for k in eachindex(deltas)
        rng = Random.Xoshiro(seed + k)
        d = deltas[k]
        di, db = zeros(n), zeros(n)
        for j in 1:n
            z, y = randn(rng), randn(rng)
            s(w, t) = exp(-vol^2 * t / 2 + vol * w)
            di[j] = s(sqrt(t1 - d) * z + sqrt(T - t1) * y, T - d) - s(sqrt(t1) * z + sqrt(T - t1) * y, T)
            db[j] = s(sqrt(T - d) * z, T - d) - s(sqrt(T) * z, T)
        end
        ratios[k] = std(di) / std(db)
    end
    return ratios
end

@figure "theta_vanilla_variance" begin
    vol, T, t1 = 0.2, 1.0, 1.0 / 365
    dt = range(0, stop=t1, length=101)
    incremental = @. exp(vol^2 * T) * (1 + exp(-vol^2 * dt) - 2 * exp(vol^2 * (sqrt(t1 - dt) * sqrt(t1) - t1)))
    bb = @. exp(vol^2 * T) * (1 + exp(-vol^2 * dt) - 2 * exp(vol^2 * (sqrt(T - dt) * sqrt(T) - T)))
    deltas = collect(0.05:0.05:0.95) ./ 365
    mc = thetaRatioMC(vol, T, t1, deltas)
    fig = bookFigure(size=(400, 220))
    ax = bookAxis(fig[1, 1], xlabel="δ in days", ylabel="Ratio of standard errors")
    lines!(ax, dt[2:end] .* 365, sqrt.(incremental[2:end] ./ bb[2:end]), label="Exact")
    scatter!(ax, deltas .* 365, mc, label="Monte-Carlo", color=PALETTE[2], markersize=9)
    bookLegend!(ax, position=:lt)
    fig
end

function onetouchThetaFigure(series)
    fig = bookFigure()
    ax = bookAxis(fig[1, 1], xlabel="Number of paths", ylabel="Theta", xscale=log10)
    for (i, (label, df)) in enumerate(series)
        idx = sortperm(df.N)
        lines!(ax, df.N[idx], df.Value[idx], label=label, color=PALETTE[i])
    end
    limits!(ax, 1024, 1_000_000, -1500, 500)
    bookLegend!(ax, position=:rb)
    return fig
end

@figure "theta_lr_onetouch" begin
    lr = readtable("onetouch_theta_mrg_lr.txt")
    onetouchThetaFigure(["Likelihood ratio" => lr[lr.Estimate.=="Theta", :], "Naive" => readtable("onetouch_theta_mrg_naive.txt")])
end

@figure "theta_smooth_onetouch" begin
    onetouchThetaFigure(["Brownian-bridge" => readtable("onetouch_theta_mrg_bb_smooth.txt"), "Incremental" => readtable("onetouch_theta_mrg_inc_smooth.txt")])
end
