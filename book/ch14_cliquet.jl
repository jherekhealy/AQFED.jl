# Chapter 14: cliquets under the Heston model. Quasi Monte-Carlo convergence against the time-step, accuracy of the
# discretization schemes over the (ρ, σ) plane, calibration of κ. Former study in test/cliquet_mc_tests.jl
# (book/legacy/cliquet_mc_study.jl).
# The grid of the time-steps (gridpoints_uniform_vs_ramp, chapter 6) is also generated here.
# The cliquets are written in the payoff DSL (Listing forward_code_cliquet) and evaluated on the paths of the scheme
# generator (MC.schemePathGen): on the same paths, the prices are those of the library CliquetOption.

using AQFED.MonteCarlo, AQFED.Random, AQFED.TermStructure, CharFuncPricing, Random123, Statistics, StatsBase, Printf
import AQFED.TermStructure: HestonModel, InterpolatedLogDiscountFactorCurve
import AQFED.PathLib as PL
import AQFED.PathLib: Book
include(joinpath(@__DIR__, "..", "test", "market_data.jl"))

#drift and discount curves from the forwards and the discount factors of the market data
function marketCurves(ts, dfs, forwards)
    logdf = PPInterpolation.CubicSplineNatural(vcat(0.0, ts), vcat(0.0, log.(dfs)))
    logForward = PPInterpolation.CubicSplineNatural(vcat(0.0, ts), vcat(0.0, -log.(forwards)))
    return InterpolatedLogDiscountFactorCurve(logForward), InterpolatedLogDiscountFactorCurve(logdf)
end

# The arithmetic cliquet of Listing forward_code_cliquet: the returns between consecutive dates, the first period
# starting at dates[1], locally floored and capped, summed, globally capped and floored, paid at the last date.
function cliquetProduct(dates; localCap, localFloor, cap=Inf, floor=0.0, strike=0.0, notional=1.0)
    PL.Product(state=(S_prev=0.0, total=0.0), rules=[
        PL.on(dates[1]) do st, m
            PL.set(S_prev=m.S)
        end,
        PL.on(dates[2:end]) do st, m
            r = m.S / st.S_prev - 1
            local_return = clamp(r, localFloor, localCap)
            PL.set(S_prev=m.S, total=st.total + local_return)
        end,
        PL.on(dates[end]) do st, m
            total = min(st.total, cap)
            PL.pay(m.payDate, notional * max(total - strike, floor))
        end])
end

# The paths of the scheme on the dates of the book, the products evaluated block by block. mkSeq() makes the
# (scrambled Sobol) sequence of a task: the paths do not depend on the number of tasks.
function dslPrices(book::Book, g, mkSeq, n; block=4096, nT=1)
    K, nb = length(book.prods), cld(n, block)
    s1, s2 = zeros(K, nb), zeros(K, nb)
    counter = Threads.Atomic{Int}(0)
    @sync for _ in 1:min(nT, nb)
        Threads.@spawn begin
            seq = mkSeq()
            buf, ws = MonteCarlo.pathBuffer(g, block), MonteCarlo.pathWorkspace(g)
            pv = Vector{Float64}(undef, block)
            while (b = Threads.atomic_add!(counter, 1) + 1) <= nb
                s, rows = (b - 1) * block, min(block, n - (b - 1) * block)
                MonteCarlo.fillPaths!(buf, g, ws, seq, s, rows)
                p = view(pv, 1:rows)
                for k in 1:K
                    PL.evalPaths!(p, PL.Digital(), book.prods[k], book.entries[k], g, buf.S, buf.X, buf.IX, (g.spots[1],), buf.LW)
                    s1[k, b], s2[k, b] = sum(p), sum(abs2, p)
                end
            end
        end
    end
    m = vec(sum(s1, dims=2)) ./ n
    return m, sqrt.(max.(vec(sum(s2, dims=2)) ./ n .- m .^ 2, 0) ./ (n - 1))
end

# the scheme generator of a GridConfig on the dates of the book
schemeGen(model, spot, book::Book, config) = MonteCarlo.schemePathGen(model, spot, book.ds; dt=config.maxdt, method=config.method,
    withBB=config.method.withBB, mindt=config.mindt, tstop=config.tstop, maxdt=config.maxdt)

#5 years cliquet with yearly observations after a 3 months lag, Heston parameters with a strongly violated Feller condition
function cliquet5y()
    spot, ts, dfs, forwards, _, _ = makeMarketData20260512()
    driftCurve, discountCurve = marketCurves(ts, dfs, forwards)
    model = HestonModel(HestonParams(0.0550, 5.0, 0.0527, -0.688, 3.237), driftCurve, discountCurve)
    lag = 3.0 / 12
    dates = [lag, 1.0 + lag, 2.0 + lag, 3.0 + lag, 4.0 + lag, 5.0 + lag]
    book = Book([cliquetProduct(dates, localCap=0.098, localFloor=0.0, strike=0.0547 * 5)])
    return (spot=spot, model=model, book=book, specTimes=dates)
end

## randomized quasi Monte-Carlo

#price and path standard error with a Sobol sequence Owen-scrambled by a Philox generator of the given seed
function rqmcRun(g, book, n, seed::UInt64)
    mkSeq = () -> ScrambledSobolSeq(MonteCarlo.pathDims(g), n, Owen(31, ScramblingRngAdapter(Philox4x((UInt32(seed % UInt32), UInt32(seed >> 32))))))
    m, se = dslPrices(book, g, mkSeq, n)
    return only(m), only(se)
end

"""
    rqmcConvergence(timesteps; configFactory, mrep, n, ...)

Mean and standard error of `mrep` independent RQMC estimates with `n` paths, for each number of time-steps per year,
and the time of one estimate on one thread.
"""
function rqmcConvergence(timesteps; model, spot, book, n, configFactory, mrep=128, refPrice, masterSeed)
    master = Philox4x((UInt32(masterSeed % UInt32), UInt32(masterSeed >> 32)))
    out = DataFrame(timestep=Int[], nsteps=Int[], price=Float64[], error=Float64[], stderr=Float64[], pathstderr=Float64[], time=Float64[])
    for timestep in timesteps
        config = configFactory(1.0 / timestep)
        g = schemeGen(model, spot, book, config)
        seeds = rand(master, UInt64, mrep)
        results = Vector{Tuple{Float64,Float64}}(undef, mrep)
        Threads.@threads for j in 1:mrep
            results[j] = rqmcRun(g, book, n, seeds[j])
        end
        time = minimum(@elapsed(rqmcRun(g, book, n, seeds[1])) for _ in 1:3)
        prices = first.(results)
        price = mean(prices)
        push!(out, (timestep, length(config.genTimes) - 1, price, abs(price - refPrice), std(prices) / sqrt(mrep), mean(last.(results)), time))
    end
    return out
end

@compute "cliquet_5y_rqmc" begin
    c = cliquet5y()
    #reference with DVSS2X, 1M paths and daily steps
    config = MonteCarlo.GridConfig(c.model, c.specTimes, 1.0 / 365, MonteCarlo.DVSS2X(withBB=false), mindt=0.5 / 365, tstop=0.0)
    g = schemeGen(c.model, c.spot, c.book, config)
    nRef = 1024 * 1024
    refPrice = only(first(dslPrices(c.book, g, () -> ScrambledSobolSeq(MonteCarlo.pathDims(g), nRef,
            OwenFaureTezuka(31, ScramblingRngAdapter(AQFED.Random.Well1024a()))), nRef, nT=Threads.nthreads())))
    timesteps = [4, 8, 12, 16, 24, 32, 52, 64, 96, 128]
    schemes = [("DVSS2X", MonteCarlo.DVSS2X(withBB=false), 0x1111111111111111),
        ("QE", MonteCarlo.QE(withBB=false, withMartingale=true), 0x2222222222222222)]
    grids = [("almost uniform", 0.0), ("ramp to 1Y", 1.0)]
    results = DataFrame()
    for (scheme, method, seed) in schemes, (grid, tstop) in grids
        df = rqmcConvergence(timesteps; model=c.model, spot=c.spot, book=c.book, n=16 * 1024, refPrice=refPrice, masterSeed=seed,
            configFactory=dt -> MonteCarlo.GridConfig(c.model, c.specTimes, dt, method, mindt=0.5 / 365, tstop=tstop))
        df[!, :scheme] .= scheme
        df[!, :grid] .= grid
        append!(results, df)
    end
    results[!, :refPrice] .= refPrice
    writetable("cliquet_5y_rqmc.csv", results)
end

@figure "cliquet_5y_error_vs_nsteps_dvss_qe" begin
    df = readcsv("cliquet_5y_rqmc.csv")
    fig = bookFigure(size=(800, 300))
    xs = Int[]                                     # ticks at least 0.2 apart in log10, so that their labels do not overlap
    for x in sort(unique(df.nsteps))
        (isempty(xs) || log10(x / xs[end]) >= 0.2) && push!(xs, x)
    end
    ax = bookAxis(fig[1, 1], xlabel="number of steps", ylabel="absolute error", xscale=log10, yscale=log10, xticks=(xs, string.(xs)))
    markers = Dict("almost uniform" => :circle, "ramp to 1Y" => :utriangle)
    for (i, scheme) in enumerate(unique(df.scheme)), grid in unique(df.grid)
        d = sort(df[(df.scheme.==scheme).&(df.grid.==grid), :], :nsteps)
        scatterlines!(ax, d.nsteps, d.error, color=PALETTE[i], marker=markers[grid], label="$scheme, $grid")
    end
    Legend(fig[1, 2], ax, framevisible=false)
    fig
end

#grid points of the DVSS2X scheme with 6 steps per year, almost uniform or ramping up to one year (chapter 6)
@figure "gridpoints_uniform_vs_ramp" begin
    c = cliquet5y()
    method = MonteCarlo.DVSS2X(withBB=false)
    uniform = MonteCarlo.GridConfig(c.model, c.specTimes, 1.0 / 6, method, mindt=0.5 / 365, tstop=0.0).genTimes
    ramp = MonteCarlo.GridConfig(c.model, c.specTimes, 1.0 / 6, method, mindt=0.5 / 365, tstop=1.0).genTimes
    fig = bookFigure(size=(800, 200))
    ax = bookAxis(fig[1, 1], xlabel="time", title="Sampling points: uniform vs linear ramp", yticks=([1.0, 0.0], ["uniform", "linear ramp"]), ygridvisible=false)
    scatter!(ax, uniform, ones(length(uniform)), markersize=6)
    scatter!(ax, ramp, zeros(length(ramp)), markersize=6)
    ylims!(ax, -0.5, 1.5)
    fig
end

## accuracy of the schemes on a monthly cliquet over the (ρ, σ) plane

#1 year monthly cliquets for 10 local caps, against counterparty prices (market data of June 2, 2026)
function monthlyCliquets()
    spot, ts, dfs, _, forwards, strikes, vols = makeMarketData20260602()
    refValues = [0.89, 1.30, 1.77, 2.28, 2.80, 3.32, 3.83, 4.77, 5.58, 6.26] ./ 100
    driftCurve, discountCurve = marketCurves(ts, dfs, forwards)
    caps = [1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 3.00, 3.50, 4.0] ./ 100
    obsTimes = collect(range(0.0, 1.0, length=13))
    book = Book([cliquetProduct(obsTimes, localCap=cap, localFloor=-1.0) for cap in caps])
    reduction = VolatilityModels.makeVarianceSwapReductionExplicit(ts, forwards, strikes, vols, isLinearExtrapolation=false, tte=1.0)
    return (spot=spot, refValues=refValues, driftCurve=driftCurve, discountCurve=discountCurve, book=book,
        specTimes=obsTimes, v0=reduction.v0, θ=reduction.θ)
end

const CLIQUET_SCHEMES = Dict(
    "qe" => (dt=1 / 64, method=() -> MonteCarlo.QE(withBB=true, withMartingale=true), title="QE"),
    "dvss2x" => (dt=1 / 64, method=() -> MonteCarlo.DVSS2X(withBB=true), title="DVSS2X"),
    "alfonsi2" => (dt=1 / 64, method=() -> MonteCarlo.Alfonsi2(withBB=true), title="Alfonsi2"),
    "fulltrunc" => (dt=1 / 256, method=() -> MonteCarlo.FullTruncation(true), title="Full Truncation"))

#RMSE of the cliquet prices against the reference values with κ=7, for each (ρ, σ) of the grid
function cliquetRMSESurface(c, scheme, n; rhos, sigmas, κ=7.0)
    s = CLIQUET_SCHEMES[scheme]
    grid = vec([(ρ, σ) for ρ in rhos, σ in sigmas])
    rmse = Vector{Float64}(undef, length(grid))
    Threads.@threads for i in eachindex(grid)
        ρ, σ = grid[i]
        model = HestonModel(HestonParams(c.v0, κ, c.θ, ρ, σ), c.driftCurve, c.discountCurve)
        config = MonteCarlo.GridConfig(model, c.specTimes, s.dt, s.method(), mindt=0.5 / 365, tstop=0.0, maxdt=s.dt)
        g = schemeGen(model, c.spot, c.book, config)
        values, _ = dslPrices(c.book, g, () -> ScrambledSobolSeq(MonteCarlo.pathDims(g), n,
                Owen(31, ScramblingRngAdapter(AQFED.Random.Chacha8SIMD(UInt32)))), n)
        rmse[i] = StatsBase.rmsd(values, c.refValues)
    end
    return DataFrame(scheme=scheme, n=n, rho=first.(grid), sigma=last.(grid), rmse=rmse)
end

@compute "cliquet_rmse_surfaces" begin
    c = monthlyCliquets()
    rhos, sigmas = range(-1.0, -0.8, length=101), range(1.0, 1.5, length=101)
    df = vcat([cliquetRMSESurface(c, scheme, n, rhos=rhos, sigmas=sigmas) for (scheme, n) in
               (("qe", 256), ("qe", 1024), ("dvss2x", 256), ("dvss2x", 1024), ("alfonsi2", 256), ("fulltrunc", 256))]...)
    writetable("cliquet_rmse_surfaces.csv", df)
end

# Noise of the prices along σ over the (ρ, σ) grid of the RMSE surfaces: the root mean square of the second differences
# divided by √6 (the standard deviation of the prices if their errors were independent from one point to the next), in bp.
# Along σ, the largest jump between consecutive points (Alfonsi2: at the branch cutoff σ² = 4κθ).
function cliquetPriceNoise(c, scheme, n; rhos, sigmas, κ=7.0)
    s = CLIQUET_SCHEMES[scheme]
    P = Array{Float64}(undef, length(rhos), length(sigmas), length(c.refValues))
    Threads.@threads for ij in CartesianIndices((length(rhos), length(sigmas)))
        model = HestonModel(HestonParams(c.v0, κ, c.θ, rhos[ij[1]], sigmas[ij[2]]), c.driftCurve, c.discountCurve)
        config = MonteCarlo.GridConfig(model, c.specTimes, s.dt, s.method(), mindt=0.5 / 365, tstop=0.0, maxdt=s.dt)
        g = schemeGen(model, c.spot, c.book, config)
        P[ij, :] .= first(dslPrices(c.book, g, () -> ScrambledSobolSeq(MonteCarlo.pathDims(g), n,
                Owen(31, ScramblingRngAdapter(AQFED.Random.Chacha8SIMD(UInt32)))), n))
    end
    rms(x) = sqrt(mean(abs2, x))
    noise(d) = 1e4 * rms(d) / sqrt(6)
    jumps = abs.(diff(P, dims=2))
    j = argmax(vec(maximum(jumps, dims=(1, 3))))
    return (scheme=scheme, n=n, steps=round(Int, 1 / s.dt), noiseSigma=noise(P[:, 3:end, :] .- 2P[:, 2:end-1, :] .+ P[:, 1:end-2, :]),
        noiseRho=noise(P[3:end, :, :] .- 2P[2:end-1, :, :] .+ P[1:end-2, :, :]), maxJump=1e4 * maximum(jumps[:, j, :]), jumpSigma=sigmas[j])
end

@compute "cliquet_price_noise" begin
    c = monthlyCliquets()
    rhos, sigmas = range(-1.0, -0.8, length=101), range(1.0, 1.5, length=101)
    df = DataFrame([cliquetPriceNoise(c, scheme, n, rhos=rhos, sigmas=sigmas) for scheme in ("qe", "dvss2x", "alfonsi2", "fulltrunc") for n in (256, 1024, 4096)])
    writetable("cliquet_price_noise.csv", df)
end

#log10 of the RMSE as a 3D surface and as a heatmap
function rmseSurfaceFigure(scheme, n)
    df = readcsv("cliquet_rmse_surfaces.csv")
    df = df[(df.scheme.==scheme).&(df.n.==n), :]
    rhos, sigmas = sort(unique(df.rho)), sort(unique(df.sigma))
    z = [log10(df[(df.rho.==ρ).&(df.sigma.==σ), :rmse][1]) for ρ in rhos, σ in sigmas]
    fig = bookFigure(size=(1200, 500))
    surface3D!(fig[1, 1], rhos, sigmas, z, xlabel="ρ", ylabel="σ", zlabel="log10(RMSE)", title="$(CLIQUET_SCHEMES[scheme].title), n = $n")
    ax2 = bookAxis(fig[1, 2], xlabel="ρ", ylabel="σ")
    hm = heatmap!(ax2, rhos, sigmas, z, colormap=SURFMAP)
    hm.rasterize = 3
    Colorbar(fig[1, 3], hm)
    colgap!(fig.layout, 1, 50)                     # the z label of the 3D panel does not run into the heatmap
    return fig
end
@figure "qe_256_surface_heatmap" rmseSurfaceFigure("qe", 256)
@figure "qe_1024_surface_heatmap" rmseSurfaceFigure("qe", 1024)
@figure "dvss2x_256_surface_heatmap" rmseSurfaceFigure("dvss2x", 256)
@figure "alfonsi2_256_surface_heatmap" rmseSurfaceFigure("alfonsi2", 256)
@figure "fulltrunc_256_surface_heatmap" rmseSurfaceFigure("fulltrunc", 256)

## calibration of κ: profile of the RMSE (the profiles were computed by the κ grid study of book/legacy/cliquet_mc_study.jl)

@figure "qe_kappa_profile_compare" begin
    nRef = 10
    series = [("qe_profile_1024.csv", "NM, n = 1024", :solid, :circle), ("qe_profile_4096.csv", "NM, n = 4096", :solid, :rect),
        ("qe_profile_512_4096.csv", "NM warm-start (512 → 4096)", :solid, :utriangle), ("qe_profile_1024_de.csv", "DE, n = 1024", :dash, :diamond),
        ("qe_profile_4096_de.csv", "DE, n = 4096", :dash, :rtriangle)]
    fig = bookFigure(size=(850, 360))
    ax = bookAxis(fig[1, 1], xlabel="κ", ylabel="RMSE", yscale=log10, xgridvisible=false, xminorticksvisible=true, yminorticksvisible=true)
    for (i, (file, label, style, marker)) in enumerate(series)
        df = readcsv(file)
        rmse = sqrt.(df.rmse ./ nRef)
        lines!(ax, df.kappa, rmse, color=PALETTE[i], linewidth=2.0, linestyle=style)
        idx = 1:max(1, length(df.kappa) ÷ 22):length(df.kappa)
        scatter!(ax, df.kappa[idx], rmse[idx], color=PALETTE[i], marker=marker, markersize=11, strokecolor=:white, strokewidth=0.8, label=label)
    end
    Legend(fig[1, 2], ax, framevisible=false)
    fig
end
