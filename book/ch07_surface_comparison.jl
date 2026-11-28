# Chapter 7: arbitrage-free surfaces from the B-spline Andreasen-Huge model (src/pdde/ah_bspline.jl): on the Kahale surface
# against independent quadratic LVG slices, on two SPX500 surfaces of 2025 against CVI (src/vol/cvi.jl), and the size of
# its grid.
# The SPX500 quotes of 2025 come from a market data provider (preprocessed by it), cut at 3.5 at-the-money standard
# deviations; they are read from the data of the comparison note (SPX2025_QUOTES) and the computations write the quotes
# they plot, with the model curves, to book/data.

using AQFED, AQFED.PDDE, AQFED.Collocation, AQFED.Black, AQFED.VolatilityModels, Printf

const SPX2025_QUOTES = expanduser("~/mypapers/sanos_practice/compare/data/quotes_proj.csv")
const SPX2025_DATES = ["20250123", "20250409"]
const SPX2025_TITLES = Dict("20250123" => "23 January 2025", "20250409" => "9 April 2025")
#the recommended setting: 12 points per step over the quotes extended by 10% on each side, the two outer coefficients
#tied (zero slope at the outer knots, no kink of the density at the last quotes)
const AHS_KNOTS = (size=12, smoothWings=true, knotExtension=0.1)
const AHS_UNIFORM = (useVol=true, grid=:uniform, gridSize=1601, priceMap=:kernel, AHS_KNOTS...)

"expiries, log-moneyness and implied vols of one SPX500 surface of 2025 (forward 1 at each expiry)"
function loadSPX2025(case; variant="raw")
    rows = [split(l, ',') for l in readlines(SPX2025_QUOTES)[2:end]]
    r = [x for x in rows if x[1] == case && x[2] == variant]
    js = sort(unique(parse.(Int, getindex.(r, 3))))
    ttes = [parse(Float64, first(x for x in r if parse(Int, x[3]) == j)[4]) for j in js]
    ys = [[parse(Float64, x[5]) for x in r if parse(Int, x[3]) == j] for j in js]
    vols = [[parse(Float64, x[6]) for x in r if parse(Int, x[3]) == j] for j in js]
    return ttes, ys, vols
end
normalizedCalls(ks, vols, ttes) = [[Black.blackScholesFormula(true, k, 1.0, v^2 * T, 1.0, 1.0) for (k, v) in zip(ks[i], vols[i])] for (i, T) in enumerate(ttes)]
calibrateAHS(ttes, ks, vols; kwargs...) = PDDE.calibrateBSplineAHSurface(ttes, ones(length(ttes)), ks, normalizedCalls(ks, vols, ttes), [ones(length(k)) for k in ks]; kwargs...)

gatheralG(k, w, wp, wpp) = (1 - k * wp / (2w))^2 - wp^2 / 4 * (1 / w + 0.25) + wpp / 2
"density of log-moneyness from a total variance function of log-moneyness"
function densityFromTotalVariance(w, k)
    h = 1e-4 * max(abs(k), 0.05)
    w0, wp, wm = w(k), w(k + h), w(k - h)
    d2 = -k / sqrt(w0) - sqrt(w0) / 2
    return gatheralG(k, w0, (wp - wm) / 2h, (wp - 2w0 + wm) / h^2) * exp(-d2^2 / 2) / sqrt(2π * w0)
end
"Dupire local volatility from a total variance function w(k, t)"
function dupireLocalVol(w, k, t)
    h, dt = 1e-4 * max(abs(k), 0.05), 1e-5 * t
    w0, wp, wm = w(k, t), w(k + h, t), w(k - h, t)
    g = gatheralG(k, w0, (wp - wm) / 2h, (wp - 2w0 + wm) / h^2)
    return sqrt(max((w(k, t + dt) - w(k, t - dt)) / 2dt / g, 0.0))
end
"total variance of slices interpolated linearly in time"
function interpolatedTotalVariance(sliceW, ttes, k, t)
    j = clamp(searchsortedlast(ttes, t), 1, length(ttes) - 1)
    a = (t - ttes[j]) / (ttes[j+1] - ttes[j])
    return (1 - a) * sliceW(j, k) + a * sliceW(j + 1, k)
end
rmseBp(errors) = (e = filter(isfinite, errors); sqrt(sum(abs2, e) / length(e)))

## Kahale surface: B-spline Andreasen-Huge against independent quadratic LVG slices

@compute "kahale_bspline_ah" begin
    s = loadKahaleSurface()
    forwards = s.spot .* exp.((s.r - s.q) .* s.expiries)
    n, m = length(s.expiries), length(s.strikes)
    prices, weights = zeros(n, m), zeros(n, m)
    for (i, t) in enumerate(s.expiries)
        prices[i, :], weights[i, :] = Collocation.weightedPrices(true, s.strikes, s.vols[i, :], ones(m), forwards[i], 1.0, t)
    end
    slices = [PDDE.calibrateQuadraticLVG(t, 1.0, s.strikes ./ forwards[i], prices[i, :] ./ forwards[i], weights[i, :],
        model=PDDE.Quadratic(), location="Mid-XX", optimizer="LM-ALG") for (i, t) in enumerate(s.expiries)]
    ks = [s.strikes ./ forwards[i] for i in 1:n]
    pv = [prices[i, :] ./ forwards[i] for i in 1:n]
    wv = [weights[i, :] for i in 1:n]
    ah = PDDE.calibrateBSplineAHSurface(s.expiries, ones(n), ks, pv, wv; AHS_UNIFORM..., location="Mid-XX")
    ahNoC3 = PDDE.calibrateBSplineAHSurface(s.expiries, ones(n), ks, pv, wv; AHS_UNIFORM..., location="Mid-XX", c3=false)
    rmse = rmseBp([1e4 * (sqrt(PDDE.varianceByLogmoneyness(ah, log(ks[i][j]), t)) - s.vols[i, j]) for (i, t) in enumerate(s.expiries) for j in 1:m])
    minCal = minimum(PDDE.priceNormalized(ah, x, s.expiries[i+1]) - PDDE.priceNormalized(ah, x, s.expiries[i]) for i in 1:n-1 for x in exp.(range(-1.0, 1.0, length=2001)))
    println("Kahale B-spline AH: RMSE ", rmse, " bp, min calendar spread on prices ", minCal)
    writetable("kahale_ahs_checks.csv", DataFrame(RMSE_bp=rmse, MinCalendarPrice=minCal))
    #implied and local volatility on the grid of the LVG figures (strikes of the quotes, expiries from half the first one)
    k = range(s.strikes[1], stop=s.strikes[end], length=101)
    grid = DataFrame(Expiry=Float64[], Strike=Float64[], ImpliedVol=Float64[], LocalVol=Float64[])
    for t in range(s.expiries[1] / 2, stop=s.expiries[end], length=25)
        f = s.spot * exp((s.r - s.q) * t)
        append!(grid, DataFrame(Expiry=t, Strike=collect(k), ImpliedVol=[sqrt(PDDE.varianceByLogmoneyness(ah, log(ki / f), t)) for ki in k],
            LocalVol=[PDDE.localVolatility(ah, ki / f, t) for ki in k]))
    end
    writetable("kahale_ahs_grid.csv", grid)
    #density of the forward moneyness around the forward at the first two expiries
    dens = DataFrame(Expiry=Float64[], Moneyness=Float64[], Curve=String[], Density=Float64[])
    h = 1e-4
    for i in 1:2, x in range(0.85, 1.15, length=601)
        lvgDensity = (PDDE.priceEuropean(slices[i], true, x + h) - 2PDDE.priceEuropean(slices[i], true, x) + PDDE.priceEuropean(slices[i], true, x - h)) / h^2
        append!(dens, DataFrame(Expiry=s.expiries[i], Moneyness=x, Curve=["LVG slice", "B-spline AH, no C3 condition", "B-spline AH, C3 condition"],
            Density=[lvgDensity, PDDE.densityNormalized(ahNoC3, x, i), PDDE.densityNormalized(ah, x, i)]))
    end
    writetable("kahale_ahs_density.csv", dens)
end

@figure "kahale_ahs_lv3d" (g = gridMatrix(readcsv("kahale_ahs_grid.csv"), :LocalVol); kahaleSurfaceFigure(g[1], g[2], g[3] .* 100, "Local volatility in %", zrange=(0, 45), azimuth=1.25π))

@figure "kahale_ahs_density" begin
    df = readcsv("kahale_ahs_density.csv")
    fig = bookFigure(size=(760, 330))
    order = ["LVG slice", "B-spline AH, no C3 condition", "B-spline AH, C3 condition"]
    styles = Dict("LVG slice" => :solid, "B-spline AH, no C3 condition" => :dash, "B-spline AH, C3 condition" => :dot)
    for (c, t) in enumerate(sort(unique(df.Expiry)))
        d = df[df.Expiry.==t, :]
        ax = bookAxis(fig[1, c], xlabel="Forward moneyness", ylabel=c == 1 ? "Probability density" : "", title=@sprintf("T = %.3f", t))
        for (i, name) in enumerate(order)
            e = d[d.Curve.==name, :]
            lines!(ax, e.Moneyness, e.Density, label=name, color=PALETTE[i], linestyle=styles[name])
        end
        c == 1 && axislegend(ax, position=:lt)
    end
    fig
end

## SPX500 surfaces of 2025: B-spline Andreasen-Huge against CVI

const SPX2025_TARGETS = (0.1, 1.0, 5.0) #expiries of the smile panels

@compute "spx2025_surfaces" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    summary = DataFrame(Case=String[], Method=String[], RMSE_bp=Float64[], MaxError_bp=Float64[], Time_s=Float64[], Quotes=Int[], Expiries=Int[])
    let (ttes, ys, vols) = loadSPX2025(SPX2025_DATES[1]) #compilation
        calibrateAHS(ttes, [exp.(y) for y in ys], vols; AHS_UNIFORM...)
        VolatilityModels.calibrateConvexVolatilitySurface(ttes, ones(length(ttes)), ys, vols, [fill(0.005, length(v)) for v in vols]; basis=:cvi, n=15, λ=0.01)
    end
    for case in SPX2025_DATES
        ttes, ys, vols = loadSPX2025(case)
        ks = [exp.(y) for y in ys]
        tAH = @elapsed ah = calibrateAHS(ttes, ks, vols; AHS_UNIFORM...)
        tCVI = @elapsed cvi = VolatilityModels.calibrateConvexVolatilitySurface(ttes, ones(length(ttes)), ys, vols,
            [fill(0.005, length(v)) for v in vols]; basis=:cvi, n=15, λ=0.01)[1]
        cviW = (j, k) -> cvi.slices[j](k) * ttes[j]
        ahW = (j, k) -> PDDE.varianceByLogmoneyness(ah, k, ttes[j]) * ttes[j]
        lvAH = (k, t) -> 100 * PDDE.localVolatility(ah, exp(k), t)
        lvCVI = (k, t) -> 100 * dupireLocalVol((kk, tt) -> interpolatedTotalVariance(cviW, ttes, kk, tt), k, t)
        for (method, sw, lv, t) in (("B-spline AH", ahW, lvAH, tAH), ("CVI", cviW, lvCVI, tCVI))
            e = [1e4 * (sqrt(max(sw(j, y), 0.0) / T) - v) for (j, T) in enumerate(ttes) for (y, v) in zip(ys[j], vols[j])]
            push!(summary, (case, method, rmseBp(e), maximum(abs, filter(isfinite, e)), t, sum(length, ys), length(ttes)))
            @printf("%s %-12s RMSE %.2f bp, max %.1f bp, %.2f s\n", case, method, rmseBp(e), maximum(abs, filter(isfinite, e)), t)
            for target in SPX2025_TARGETS
                j = argmin(abs.(ttes .- target))
                y1, y2 = ys[j][1], ys[j][end]
                span = y2 - y1
                for y in range(y1 - 0.25span, y2 + 0.25span, length=301)
                    push!(curves, (case, method, "vol", ttes[j], y, 100sqrt(max(sw(j, y), 0.0) / ttes[j])))
                    #density of log-moneyness; for the B-spline AH model, the density of its cells
                    d = method == "CVI" ? densityFromTotalVariance(k -> sw(j, k), y) : exp(y) * PDDE.densityNormalized(ah, exp(y), j)
                    push!(curves, (case, method, "density", ttes[j], y, d))
                end
            end
            for t in range(ttes[2], 5.0, length=1000)
                push!(curves, (case, method, "lvcut", t, -0.15, lv(-0.15, t)))
            end
            for k in range(-0.5, 0.2, length=61), t in range(ttes[1], 5.0, length=61)
                push!(curves, (case, method, "lv3d", t, k, lv(k, t)))
            end
        end
        for target in SPX2025_TARGETS
            j = argmin(abs.(ttes .- target))
            append!(curves, DataFrame(Case=case, Method="Market", Kind="vol", Expiry=ttes[j], X=ys[j], Value=100 .* vols[j]))
        end
    end
    writetable("spx2025_surfaces.csv", curves)
    writetable("spx2025_summary.csv", summary)
end

## SANOS (Section sec:sanos) on the same surfaces, computed by its own solver in sanos_julia (examples/book_sanos_p0.jl ->
## compare/data/book_sanos_curves.csv and book_sanos_summary.csv), on the same quotes: the published model with the grid of
## the quoted strikes filled in units of the kernel ("P0": eta = 0.25, no penalty), and the enhanced version for the local
## volatility (S2+P: eta per expiry, kernel grid, roughness penalty)

const SANOS_BOOK_CURVES = expanduser("~/mypapers/sanos_practice/compare/data/book_sanos_curves.csv")
const SANOS_BOOK_SUMMARY = expanduser("~/mypapers/sanos_practice/compare/data/book_sanos_summary.csv")
const SANOS_BOOK_CONFIG = "P0"

@compute "spx2025_sanos" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    rows = [split(l, ',') for l in readlines(SANOS_BOOK_CURVES)[2:end]]
    for case in SPX2025_DATES
        ttes, _, _ = loadSPX2025(case)
        for target in SPX2025_TARGETS
            j = argmin(abs.(ttes .- target))
            for r in rows
                r[1] == case && r[2] == SANOS_BOOK_CONFIG && r[3] in ("iv", "dens") && parse(Int, r[4]) == j || continue
                v = parse(Float64, r[6])
                push!(curves, (case, "SANOS", r[3] == "iv" ? "vol" : "density", ttes[j], parse(Float64, r[5]), r[3] == "iv" ? 100v : v))
            end
        end
    end
    writetable("spx2025_sanos.csv", curves)
    summary = CSV.read(SANOS_BOOK_SUMMARY, DataFrame, types=Dict(:case => String))
    for r in eachrow(summary)
        @printf("%s SANOS %s RMSE %.2f bp, max %.1f bp, %.2f s, %d quotes\n", r.case, r.config, r.rmse_bp, r.max_bp, r.time_s, r.quotes)
    end
    writetable("spx2025_sanos_summary.csv", summary)
end

const SPX2025_METHODS = ["B-spline AH", "CVI", "SANOS", "Exponential spline"]
const SPX2025_LV3D_METHODS = ["B-spline AH", "CVI"]
"curves of the SPX500 surfaces of 2025: B-spline AH and CVI, SANOS, and the exponential spline (if computed)"
spx2025Curves() = vcat(readcsv("spx2025_surfaces.csv"), readcsv("spx2025_sanos.csv"),
    [readcsv(f) for f in ("spx_collocation_surfaces.csv", "spx2025_ahs_dupire.csv") if isfile(joinpath(DATA_DIR, f))]...; cols=:union)

function spx2025SmileFigure(case)
    df = spx2025Curves()
    df = df[string.(df.Case).==case, :]
    fig = bookFigure(size=(900, 480))
    expiries = sort(unique(df[df.Kind.=="vol", :Expiry]))
    for (c, t) in enumerate(expiries)
        ax = bookAxis(fig[1, c], ylabel=c == 1 ? "Implied vol. in %" : "", title=@sprintf("T = %.2f", t))
        q = df[(df.Method.=="Market").&(df.Expiry.==t), :]
        referenceScatter!(ax, q.X, q.Value, label="Market")
        for (i, mth) in enumerate(SPX2025_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="vol").&(df.Expiry.==t), :]
            lines!(ax, d.X, d.Value, label=mth, color=PALETTE[i])
        end
        c == 1 && axislegend(ax, position=:rt)
        axd = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Density" : "")
        for (i, mth) in enumerate(SPX2025_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="density").&(df.Expiry.==t), :]
            lines!(axd, d.X, d.Value, label=mth, color=PALETTE[i])
        end
        linkxaxes!(ax, axd)
    end
    return fig
end
## Dupire local volatility of the B-spline Andreasen-Huge prices interpolated in time (Equation eqn:ah_time_interp, a single
## implicit step from the previous expiry): it differs from the local volatility of the step, which is the model parameter,
## piecewise constant in time

"Dupire local volatility of the normalized AH prices at the forward moneyness x, by central differences"
function dupireAHS(ah, x, t; ht=1e-5, hx=1e-3)
    c(x, t) = PDDE.priceNormalized(ah, x, t)
    ct = (c(x, t + ht) - c(x, t - ht)) / 2ht
    cxx = (c(x * (1 + hx), t) - 2c(x, t) + c(x * (1 - hx), t)) / (x * hx)^2
    return sqrt(max(2ct / (x^2 * cxx), 0.0))
end

@compute "spx2025_ahs_dupire" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    for case in SPX2025_DATES
        ttes, ys, vols = loadSPX2025(case)
        ah = calibrateAHS(ttes, [exp.(y) for y in ys], vols; AHS_UNIFORM...)
        for t in range(ttes[2], 5.0, length=1000)
            push!(curves, (case, "B-spline AH", "lvcut_dupire", t, -0.15, 100dupireAHS(ah, exp(-0.15), t)))
        end
        for k in range(-0.5, 0.2, length=61), t in range(ttes[1], 5.0, length=61)
            push!(curves, (case, "B-spline AH", "lv3d_dupire", t, k, 100dupireAHS(ah, exp(k), t)))
        end
    end
    writetable("spx2025_ahs_dupire.csv", curves)
end

@figure "spx_20250123_ahs_smiles" spx2025SmileFigure("20250123")
@figure "spx_20250409_ahs_smiles" spx2025SmileFigure("20250409")

@figure "spx2025_ahs_lvcut" begin
    df = spx2025Curves()
    fig = bookFigure(size=(760, 330))
    for (c, case) in enumerate(SPX2025_DATES)
        ax = bookAxis(fig[1, c], xlabel="Time to maturity", ylabel=c == 1 ? "Local volatility in %" : "", title=SPX2025_TITLES[case])
        for (i, mth) in enumerate(SPX2025_METHODS)
            #B-spline AH: Dupire local volatility of its prices, and the local volatility of its steps (dotted)
            kind = mth == "B-spline AH" ? "lvcut_dupire" : "lvcut"
            d = df[(string.(df.Case).==case).&(df.Method.==mth).&(df.Kind.==kind), :]
            isempty(d) && continue
            lines!(ax, d.Expiry, d.Value, label=mth, color=PALETTE[i])
            if mth == "B-spline AH"
                d = df[(string.(df.Case).==case).&(df.Method.==mth).&(df.Kind.=="lvcut"), :]
                lines!(ax, d.Expiry, d.Value, label="B-spline AH, steps", color=PALETTE[i], linestyle=:dot, linewidth=1.2)
            end
        end
        c == 1 && axislegend(ax, position=:rt)
    end
    fig
end

@figure "spx_20250409_ahs_lv3d" begin
    df = spx2025Curves()
    fig = bookFigure(size=(900, 390))
    for (c, mth) in enumerate(SPX2025_LV3D_METHODS)
        d = df[(string.(df.Case).=="20250409").&(df.Method.==mth).&(df.Kind.==(mth == "B-spline AH" ? "lv3d_dupire" : "lv3d")), :]
        ks, ts = sort(unique(d.X)), sort(unique(d.Expiry))
        Z = [d[(d.X.==k).&(d.Expiry.==t), :Value][1] for k in ks, t in ts]
        surface3D!(fig[1, c], ks, ts, Z, title=mth, xlabel="Log-moneyness", ylabel="Expiry", zlabel="Local vol. in %", zrange=(0, 70))
    end
    fig
end

## Size of the grid of the B-spline Andreasen-Huge model: 13 February 2025, first expiry of 8 days at 9.9% (at-the-money
## standard deviation s1 = 0.0146), kernel density on uniform grids of 201 to 1601 points. One grid serves all the expiries
## and its range is set by the longest one: the step h must resolve s1. Coarse grids stay free of arbitrage, but the kernel
## (variance h^2/4) lifts the smile of the first expiry and smears its density.

const AHS_GRID_SIZES = (201, 401, 801, 1601)

@compute "ahs_grid_size" begin
    ttes, ys, vols = loadSPX2025("20250213")
    ks = [exp.(y) for y in ys]
    s1 = vols[1][argmin(abs.(ys[1]))] * sqrt(ttes[1])
    xs = exp.(range(-0.08, 0.08, length=801))
    fd(f, x) = (h = 1e-4 * x; (f(x + h) - 2f(x) + f(x - h)) / h^2)
    df = DataFrame(Points=Int[], Kind=String[], Y=Float64[], Value=Float64[])
    append!(df, DataFrame(Points=0, Kind="quote", Y=ys[1], Value=vols[1]))
    for n in AHS_GRID_SIZES
        ah = calibrateAHS(ttes, ks, vols; AHS_UNIFORM..., gridSize=n)
        h = log(ah.z[2]) - log(ah.z[1])
        e = [1e4 * (sqrt(PDDE.varianceByLogmoneyness(ah, y, ttes[1])) - v) for (y, v) in zip(ys[1], vols[1])]
        es = reduce(vcat, [[1e4 * (sqrt(PDDE.varianceByLogmoneyness(ah, y, T)) - v) for (y, v) in zip(ys[i], vols[i])] for (i, T) in enumerate(ttes)])
        @printf("%5d points h=%.4f h/s1=%.2f RMSE first expiry %.2f bp, surface %.2f bp\n", n, h, h / s1, rmseBp(e), rmseBp(es))
        append!(df, DataFrame(Points=n, Kind="iv", Y=log.(xs), Value=[sqrt(PDDE.varianceByLogmoneyness(ah, log(x), ttes[1])) for x in xs]))
        append!(df, DataFrame(Points=n, Kind="density", Y=log.(xs), Value=[x * fd(x -> PDDE.priceNormalized(ah, x, ttes[1]), x) for x in xs]))
    end
    writetable("ahs_grid_size.csv", df)
end

@figure "ahs_grid_size" begin
    df = readcsv("ahs_grid_size.csv")
    fig = bookFigure(size=(760, 330))
    ax1 = bookAxis(fig[1, 1], xlabel="Forward log-moneyness", ylabel="Implied volatility in %")
    ax2 = bookAxis(fig[1, 2], xlabel="Forward log-moneyness", ylabel="Probability density")
    for (i, n) in enumerate(AHS_GRID_SIZES)
        d = df[(df.Points.==n).&(df.Kind.=="iv"), :]
        lines!(ax1, d.Y, 100 .* d.Value, color=PALETTE[i], linewidth=1.3, label="$n points")
        d = df[(df.Points.==n).&(df.Kind.=="density"), :]
        lines!(ax2, d.Y, d.Value, color=PALETTE[i], linewidth=1.3, label="$n points")
    end
    q = df[df.Kind.=="quote", :]
    referenceScatter!(ax1, q.Y, 100 .* q.Value)
    ylims!(ax1, 5, 25)
    axislegend(ax2, position=:rt)
    fig
end

## AAPL options of 2 years (January 19, 2018 as of February 12, 2016, Table tbl:aapl_vols_2y): natural cubic spline of the
## variance in log-moneyness on the raw quotes and on the closest arbitrage-free prices, and CVI on the raw quotes

const AAPL2Y_TTE = 707 / 365
const AAPL2Y_FORWARD = 47.5 / exp(-0.7015) #from the log-moneyness of the table

@compute "aapl_2y_filter_cvi" begin
    df = readtable("aapl_180119_160212_am_prop_vol.txt")
    strikes, vols = Float64.(df.Strike), Float64.(df.Vol)
    f, tte = AAPL2Y_FORWARD, AAPL2Y_TTE
    ys = log.(strikes ./ f)
    prices, wv = Collocation.weightedPrices(true, strikes, vols, ones(length(strikes)), f, 1.0, tte, vegaFloor=1e-8)
    println("AAPL 2y arbitrage-free: ", Collocation.isArbitrageFree(strikes, prices, f))
    _, pricesF, _ = Collocation.filterConvexPrices(strikes, prices, wv, f, forceConvexity=true)
    volsF = [Black.impliedVolatility(true, p, f, k, tte, 1.0) for (k, p) in zip(strikes, pricesF)]
    @printf("largest move of the filter: %.2f vol points\n", 100maximum(abs.(volsF .- vols)))
    splineRaw = CubicSplineNatural(ys, vols .^ 2)
    splineF = CubicSplineNatural(ys, volsF .^ 2)
    #smoothing penalty eqn:call_qp_penalty, λ = SMOOTH_LAMBDA (Noise and arbitrage paragraph)
    volsS = [Black.impliedVolatility(true, p, f, k, tte, 1.0) for (k, p) in zip(strikes, projectSmooth(strikes, prices, wv, f, SMOOTH_LAMBDA))]
    splineS = CubicSplineNatural(ys, volsS .^ 2)
    cvi = VolatilityModels.calibrateConvexVolatilitySurface([tte], [1.0], [ys], [vols], [fill(0.005, length(vols))]; basis=:cvi, n=15, λ=0.01)[1].slices[1]
    #the knots and the constraint grid of the slice, as built by the calibration (40 points uniform in asinh(z/2), 3 per knot interval)
    b = cvi.basis
    knots = b.scale .* b.knots
    kL, kR = min(knots[1], ys[1]), max(knots[end], ys[end])
    grid = vcat([2b.scale * sinh(u) for u in range(asinh(kL / (2b.scale)), asinh(kR / (2b.scale)), length=40)],
        [b.scale * (b.knots[i] + (b.knots[i+1] - b.knots[i]) * l / 4) for i in 1:length(b.knots)-1 for l in 0:3])
    sliceVar(y) = VolatilityModels.varianceByLogmoneyness(VolatilityModels.CVISurface([cvi]), y, tte)
    rmse(v) = 1e4 * sqrt(sum(abs2, sqrt.(v.(ys)) .- vols) / length(ys))
    @printf("RMSE (bp): CVI %.1f, filtered quotes vs raw %.1f\n", rmse(sliceVar), 1e4 * sqrt(sum(abs2, volsF .- vols) / length(vols)))
    out = DataFrame(Method=String[], Kind=String[], Y=Float64[], Value=Float64[])
    yy = range(ys[1] - 0.05, ys[end] + 0.05, length=1601)
    for (name, v) in (("Spline", y -> splineRaw(y)), ("Spline, filtered", y -> splineF(y)), ("Spline, smoothed", y -> splineS(y)), ("CVI", sliceVar))
        append!(out, DataFrame(Method=name, Kind="vol", Y=collect(yy), Value=[100sqrt(max(v(y), 0.0)) for y in yy]))
        append!(out, DataFrame(Method=name, Kind="density", Y=collect(yy), Value=[densityFromTotalVariance(z -> v(z) * tte, y) for y in yy]))
        append!(out, DataFrame(Method=name, Kind="g", Y=collect(yy), Value=[(w = z -> v(z) * tte; h = 1e-4; w0 = w(y);
            gatheralG(y, w0, (w(y + h) - w(y - h)) / 2h, (w(y + h) - 2w0 + w(y - h)) / h^2)) for y in yy]))
    end
    append!(out, DataFrame(Method="Market", Kind="vol", Y=ys, Value=100 .* vols))
    append!(out, DataFrame(Method="Filtered", Kind="vol", Y=ys, Value=100 .* volsF))
    append!(out, DataFrame(Method="CVI", Kind="knot", Y=knots, Value=zeros(length(knots))))
    append!(out, DataFrame(Method="CVI", Kind="grid", Y=sort(unique(grid)), Value=zeros(length(unique(grid)))))
    writetable("aapl_2y_filter_cvi.csv", out)
end

@figure "aapl_2y_spline_filtered" begin
    df = readcsv("aapl_2y_filter_cvi.csv")
    fig = bookFigure(size=(760, 330))
    ax = bookAxis(fig[1, 1], xlabel="Forward log-moneyness", ylabel="Implied volatility in %")
    q = df[(df.Method.=="Market").&(df.Kind.=="vol"), :]
    referenceScatter!(ax, q.Y, q.Value, label="Market", dense=false)
    q = df[(df.Method.=="Filtered").&(df.Kind.=="vol"), :]
    scatter!(ax, q.Y, q.Value, label="Filtered", marker=:xcross, color=C_QUOTE, markersize=7)
    axd = bookAxis(fig[1, 2], xlabel="Forward log-moneyness", ylabel="Probability density")
    hlines!(axd, [0.0], color=C_GRID, linewidth=1)
    for (i, m) in enumerate(["Spline", "Spline, filtered", "Spline, smoothed"])
        d = df[(df.Method.==m).&(df.Kind.=="vol"), :]
        lines!(ax, d.Y, d.Value, label=m, color=PALETTE[i], linestyle=i == 3 ? :dash : :solid)
        d = df[(df.Method.==m).&(df.Kind.=="density"), :]
        lines!(axd, d.Y, d.Value, label=m, color=PALETTE[i], linestyle=i == 3 ? :dash : :solid)
    end
    axislegend(ax, position=:ct)
    axislegend(axd, position=:rt)
    fig
end

@figure "aapl_2y_cvi" begin
    df = readcsv("aapl_2y_filter_cvi.csv")
    fig = bookFigure(size=(760, 330))
    ax = bookAxis(fig[1, 1], xlabel="Forward log-moneyness", ylabel="Implied volatility in %")
    knots = df[(df.Method.=="CVI").&(df.Kind.=="knot"), :Y]
    vlines!(ax, knots, color=(C_GRID, 1.0), linestyle=:dash, linewidth=1)
    q = df[(df.Method.=="Market").&(df.Kind.=="vol"), :]
    referenceScatter!(ax, q.Y, q.Value, label="Market", dense=false)
    for (i, m) in enumerate(["Spline, filtered", "CVI"])
        d = df[(df.Method.==m).&(df.Kind.=="vol"), :]
        lines!(ax, d.Y, d.Value, label=m, color=PALETTE[i+1])
    end
    xlims!(ax, extrema(df[df.Kind.=="vol", :Y])...)
    axislegend(ax, position=:ct)
    axd = bookAxis(fig[1, 2], xlabel="Forward log-moneyness", ylabel="Probability density")
    vlines!(axd, knots, color=(C_GRID, 1.0), linestyle=:dash, linewidth=1)
    for (i, m) in enumerate(["Spline, filtered", "CVI"])
        d = df[(df.Method.==m).&(df.Kind.=="density"), :]
        lines!(axd, d.Y, d.Value, label=m, color=PALETTE[i+1])
    end
    g = df[(df.Method.=="CVI").&(df.Kind.=="grid"), :Y]
    d = df[(df.Method.=="CVI").&(df.Kind.=="density"), :]
    keep = (g .>= minimum(d.Y)) .& (g .<= maximum(d.Y))
    scatter!(axd, g[keep], fill(minimum(df[df.Kind.=="density", :Value]), count(keep)), marker=:vline, markersize=9, color=C_QUOTE, label="Constraint grid")
    xlims!(axd, extrema(d.Y)...)
    axislegend(axd, position=:rt)
    fig
end

## SPX500 surfaces of 2025: arbitrage-free cubic spline (Fengler) on top of a least-squares two-dimensional multiquadric

"""total variance of the prior at expiry j, continued beyond each edge y_e of its quotes (outward distance d ≥ 0) by
f(d) = w_e + βd + (s-β)h(1-e^{-d/h}): value w_e and outward slope s of the prior at y_e, asymptotic slope β. The natural β is
√(w_e κ + s²) (κ the curvature at y_e: the square root of the parabola of the same value, slope and curvature), clamped to
[0, 1.9] (s if w_e κ + s² < 0), with h = min(1/2, w_e/(2|s-β|)). The continuations are ordered from the longest expiry to the
shortest: if the continuation of expiry j rises above that of expiry j+1 (beyond the gap already at the edge) or has Gatheral's
g below min(0, g at the edge), up to the last knot, β is lowered on the grid β(1-i/40), i = 0..40, and for each β the width
h on the grid h_max, h_max/2, ..., h_max/16 (h_max = 1/2, or w_e/(2(β-s)) if β > s, so that f ≥ w_e/2): the first feasible
pair is kept, the natural continuation if none is. ∂f/∂β = d - h(1-e^{-d/h}) ≥ 0: lowering β lowers the whole tail.
Returns the vector of the continued total variances y -> w_j(y)."""
function priorContinuations(prior, ttes, ys; nβ=40, m=200, npts=150)
    n = length(ttes)
    tv(j, y) = VolatilityModels.totalVarianceDerivatives(prior, y, ttes[j])[1]
    function edge(j, ye, sg)
        he = 1e-4
        we, wp, wm = tv(j, ye), tv(j, ye + he), tv(j, ye - he)
        s, κ = sg * (wp - wm) / (2he), (wp - 2we + wm) / he^2
        c = we * κ + s^2
        return (ye=ye, sg=sg, we=we, s=s, β0=clamp(c >= 0 ? sqrt(c) : s, 0.0, 1.9), g0=VolatilityModels.gatheralG(ye, we, (wp - wm) / (2he), κ))
    end
    hNat(e, β) = abs(e.s - β) < 1e-12 ? 0.5 : min(0.5, e.we / (2abs(e.s - β)))
    hMax(e, β) = e.s < β - 1e-12 ? min(0.5, e.we / (2(β - e.s))) : 0.5
    tail(e, β, h) = d -> e.we + β * d + (e.s - β) * h * (1 - exp(-d / h))
    E = [(edge(j, ys[j][1], -1), edge(j, ys[j][end], 1)) for j in 1:n]
    P = [[(e.β0, hNat(e, e.β0)) for e in E[j]] for j in 1:n]
    make(j) = (cs = [tail(E[j][i], P[j][i]...) for i in 1:2]; yL = ys[j][1]; yR = ys[j][end];
        y -> (yL <= y <= yR ? tv(j, y) : y < yL ? cs[1](yL - y) : cs[2](y - yR)))
    wx = Any[make(j) for j in 1:n]
    #distance from each edge to the outermost knot (knots uniform in local standard deviation of the natural continuation)
    D = [(kn = fenglerKnots(wx[j], ys[j][1], ys[j][end], npts=npts, nfine=401, continued=true); (ys[j][1] - kn[1], kn[end] - ys[j][end])) for j in 1:n]
    function feasible(e, β, h, D, hi)
        gap = max(0.0, e.we - hi(e.ye))
        for d in range(D / m, D, length=m)
            y = e.ye + e.sg * d; x = exp(-d / h)
            f = e.we + β * d + (e.s - β) * h * (1 - x)
            f - hi(y) > gap && return false
            VolatilityModels.gatheralG(y, f, e.sg * (β + (e.s - β) * x), -(e.s - β) / h * x) < min(0.0, e.g0) - 1e-12 && return false
        end
        return true
    end
    for j in n-1:-1:1, i in 1:2
        e = E[j][i]
        feasible(e, P[j][i]..., D[j][i], wx[j+1]) && continue
        found = false
        for k in 0:nβ
            β = e.β0 * (1 - k / nβ); hm = hMax(e, β)
            for h in (k == 0 ? (hNat(e, β), hm, hm / 2, hm / 4, hm / 8) : (hm, hm / 2, hm / 4, hm / 8, hm / 16))
                feasible(e, β, h, D[j][i], wx[j+1]) && (P[j][i] = (β, h); found = true; break)
            end
            found && break
        end
        found && (wx[j] = make(j))
    end
    return wx
end

"""Fengler surface on the prices of the prior with its ordered continuations, on 150 knots per expiry uniform in local
standard deviation (fenglerKnots of ch07_fengler.jl), weights min(100, vega at the money / vega) at each knot, ten times smaller
beyond the quotes (the continuation is not data; with equal weights the prices of the far wings are below the tolerance of
the interior point solver, and the local volatility oscillates there), no penalty, density bounded below by 10⁻³ times the
lognormal density of the at-the-money total variance, calendar spread at least min(10⁻⁷, 1% of the next time value), at the
knots, the middle of the intervals and three times at the most violated of 32 points per interval (Clarabel). On a solver
failure, retried with the cap divided by ten."""
function fenglerOnPrior(prior, ttes, ys; npts=150, vegaCap=100.0, outerWeight=0.1, floor=1e-3)
    n = length(ttes)
    wx = priorContinuations(prior, ttes, ys, npts=npts)
    K = zeros(n, npts); C = zeros(n, npts); W = zeros(n, npts); eps = Vector{Vector{Float64}}(undef, n)
    for j in 1:n
        K[j, :] = exp.(fenglerKnots(wx[j], ys[j][1], ys[j][end], npts=npts, nfine=401, continued=true))
        C[j, :] = [Black.blackScholesFormula(true, k, 1.0, wx[j](log(k)), 1.0, 1.0) for k in K[j, :]]
        w0 = wx[j](0.0)
        vegaRatio(y) = (v = wx[j](y); sqrt(v / w0) * exp(-((-y + v / 2)^2 / v - (w0 / 2)^2 / w0) / 2))
        W[j, :] = [(ys[j][1] <= log(k) <= ys[j][end] ? 1.0 : outerWeight) * min(vegaCap, 1 / vegaRatio(log(k))) for k in K[j, :]]
        eps[j] = [floor * exp(-((-log(k) - w0 / 2) / sqrt(w0))^2 / 2) / (sqrt(2π) * k * sqrt(w0)) for k in K[j, 2:end-1]]
    end
    try
        return VolatilityModels.calibrateFenglerSurface(ttes, ones(n), K, C, W, λ=0.0, solver="Clarabel", eps=eps,
            calendarMargin=1e-7, calendarRefine=3, calendarPoints=32)
    catch
        vegaCap > 10 || rethrow()
        return fenglerOnPrior(prior, ttes, ys; npts=npts, vegaCap=vegaCap / 10, outerWeight=outerWeight, floor=floor)
    end
end

@compute "spx2025_fengler" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    summary = DataFrame(Case=String[], Method=String[], RMSE_bp=Float64[], MaxError_bp=Float64[], Time_s=Float64[], MinCalendar=Float64[])
    for case in SPX2025_DATES
        ttes, ys, vols = loadSPX2025(case); n = length(ttes)
        fit() = (p = VolatilityModels.fitMultiquadricSurface2D(ttes, ones(n), ys, vols; m=8); (p, fenglerOnPrior(p, ttes, ys)))
        fit()
        tPrior = minimum(@elapsed(VolatilityModels.fitMultiquadricSurface2D(ttes, ones(n), ys, vols; m=8)) for _ in 1:3)
        tAll = minimum(@elapsed(fit()) for _ in 1:3)
        prior, fs = fit()
        wx = priorContinuations(prior, ttes, ys); wPrior = (j, y) -> wx[j](y)
        wF = (j, y) -> VolatilityModels.varianceByLogmoneyness(fs.sections[j], y, 1.0, ttes[j]) * ttes[j]
        #local volatility: Dupire on the total variance interpolated linearly in time (the prior: its own time dependence)
        lvPrior = (k, t) -> 100 * dupireLocalVol((kk, tt) -> VolatilityModels.totalVarianceDerivatives(prior, kk, tt)[1], k, t)
        lvF = (k, t) -> 100 * dupireLocalVol((kk, tt) -> interpolatedTotalVariance(wF, ttes, kk, tt), k, t)
        for (method, sw, lv, t) in (("2D multiquadric", wPrior, lvPrior, tPrior), ("Fengler on the 2D multiquadric", wF, lvF, tAll))
            e = filter(isfinite, [1e4 * (sqrt(max(sw(j, y), 0.0) / T) - v) for (j, T) in enumerate(ttes) for (y, v) in zip(ys[j], vols[j])])
            #smallest calendar spread on normalized prices between consecutive expiries, on 2001 strikes inside both grids
            cal = NaN
            if method != "2D multiquadric"
                xs = exp.(range(-1.5, 1.0, length=2001))
                inside(j, x) = fs.sections[j].x[1] <= x <= fs.sections[j].x[end]
                cal = minimum(fs.sections[j+1](x) - fs.sections[j](x) for j in 1:n-1 for x in xs if inside(j, x) && inside(j + 1, x))
            end
            push!(summary, (case, method, rmseBp(e), maximum(abs, e), t, cal))
            @printf("%s %-31s RMSE %.2f bp, max %.1f bp, %.3f s, calendar %.1e\n", case, method, rmseBp(e), maximum(abs, e), t, cal)
            for target in SPX2025_TARGETS
                j = argmin(abs.(ttes .- target))
                y1, y2 = ys[j][1], ys[j][end]; span = y2 - y1
                for y in range(y1 - 0.25span, y2 + 0.25span, length=301)
                    push!(curves, (case, method, "vol", ttes[j], y, 100sqrt(max(sw(j, y), 0.0) / ttes[j])))
                    d = method == "2D multiquadric" ? densityFromTotalVariance(k -> sw(j, k), y) :
                        exp(y) * VolatilityModels.evaluateSecondDerivative(fs.sections[j], exp(y))
                    push!(curves, (case, method, "density", ttes[j], y, d))
                end
            end
            for t in range(ttes[2], 5.0, length=1000)
                push!(curves, (case, method, "lvcut", t, -0.15, lv(-0.15, t)))
            end
            for k in range(-0.5, 0.2, length=41), t in range(ttes[1], 5.0, length=41)
                push!(curves, (case, method, "lv3d", t, k, lv(k, t)))
            end
        end
        for target in SPX2025_TARGETS
            j = argmin(abs.(ttes .- target))
            append!(curves, DataFrame(Case=case, Method="Market", Kind="vol", Expiry=ttes[j], X=ys[j], Value=100 .* vols[j]))
        end
    end
    writetable("spx2025_fengler.csv", curves)
    writetable("spx2025_fengler_summary.csv", summary)
end

const FENGLER_METHODS = ["2D multiquadric", "Fengler on the 2D multiquadric"]
function spx2025FenglerFigure(case)
    df = readcsv("spx2025_fengler.csv")
    df = df[string.(df.Case).==case, :]
    fig = bookFigure(size=(900, 560))
    expiries = sort(unique(df[df.Kind.=="vol", :Expiry]))
    for (c, t) in enumerate(expiries)
        ax = bookAxis(fig[1, c], ylabel=c == 1 ? "Implied volatility in %" : "", title=@sprintf("T = %.2f", t))
        q = df[(df.Method.=="Market").&(df.Expiry.==t), :]
        referenceScatter!(ax, q.X, q.Value, label="Market")
        for (i, mth) in enumerate(FENGLER_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="vol").&(df.Expiry.==t), :]
            lines!(ax, d.X, d.Value, label=mth, color=PALETTE[i], linestyle=i == 1 ? :dash : :solid)
        end
        c == 1 && axislegend(ax, position=:rt)
        axd = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Probability density" : "")
        for (i, mth) in enumerate(FENGLER_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="density").&(df.Expiry.==t), :]
            lines!(axd, d.X, d.Value, label=mth, color=PALETTE[i], linestyle=i == 1 ? :dash : :solid)
        end
        hlines!(axd, [0.0], color=C_GRID)
        linkxaxes!(ax, axd)
    end
    return fig
end
@figure "spx_20250123_fengler_smiles" spx2025FenglerFigure("20250123")
@figure "spx_20250409_fengler_smiles" spx2025FenglerFigure("20250409")

@figure "spx2025_fengler_lvcut" begin
    df = readcsv("spx2025_fengler.csv")
    ah = readcsv("spx2025_surfaces.csv")
    fig = bookFigure(size=(760, 330))
    for (c, case) in enumerate(SPX2025_DATES)
        ax = bookAxis(fig[1, c], xlabel="Time to maturity", ylabel=c == 1 ? "Local volatility in %" : "", title=SPX2025_TITLES[case])
        d = df[(string.(df.Case).==case).&(df.Method.=="Fengler on the 2D multiquadric").&(df.Kind.=="lvcut"), :]
        lines!(ax, d.Expiry, d.Value, label="Fengler on the 2D multiquadric", color=PALETTE[2])
        d = ah[(string.(ah.Case).==case).&(ah.Method.=="B-spline AH").&(ah.Kind.=="lvcut"), :]
        lines!(ax, d.Expiry, d.Value, label="B-spline AH", color=PALETTE[1])
        c == 1 && axislegend(ax, position=:rt)
    end
    fig
end

@figure "spx_20250409_fengler_lv3d" begin
    df = readcsv("spx2025_fengler.csv")
    fig = bookFigure(size=(900, 450))
    for (c, mth) in enumerate(FENGLER_METHODS)
        d = df[(string.(df.Case).=="20250409").&(df.Method.==mth).&(df.Kind.==(mth == "B-spline AH" ? "lv3d_dupire" : "lv3d")), :]
        ks, ts = sort(unique(d.X)), sort(unique(d.Expiry))
        Z = [d[(d.X.==k).&(d.Expiry.==t), :Value][1] for k in ks, t in ts]
        surface3D!(fig[1, c], ks, ts, Z, title=mth, xlabel="Log-moneyness", ylabel="Expiry", zlabel="Local vol. in %", zrange=(0, 70))
    end
    fig
end

## local volatility across the strikes on 9 April 2025, at t = 0.1 and 0.5: Fengler on the 2D multiquadric (beyond the
## quotes, the continuation of the prior) against the B-spline Andreasen-Huge model and the polynomial collocation surface

const FENGLER_LV_CASE = "20250409"
const FENGLER_LV_TIMES = (0.1, 0.5)
@compute "fengler_lv_strike" begin
    ttes, ys, vols = loadSPX2025(FENGLER_LV_CASE); n = length(ttes)
    prior = VolatilityModels.fitMultiquadricSurface2D(ttes, ones(n), ys, vols; m=8)
    fs = fenglerOnPrior(prior, ttes, ys)
    wF = (j, y) -> VolatilityModels.varianceByLogmoneyness(fs.sections[j], y, 1.0, ttes[j]) * ttes[j]
    ah = calibrateAHS(ttes, [exp.(y) for y in ys], vols; AHS_UNIFORM...)
    poly = polySurfaceFit(ttes, ys, vols)
    lvs = ("Fengler on the 2D multiquadric" => (y, t) -> 100 * dupireLocalVol((kk, tt) -> interpolatedTotalVariance(wF, ttes, kk, tt), y, t),
        "B-spline AH" => (y, t) -> 100 * PDDE.localVolatility(ah, exp(y), t),
        "Polynomial collocation" => (y, t) -> 100 * Collocation.localVolatility(poly, exp(y), t))
    df = DataFrame(Method=String[], Time=Float64[], Y=Float64[], Value=Float64[])
    for t in FENGLER_LV_TIMES
        j = clamp(searchsortedlast(ttes, t), 1, n - 1)
        #quoted at both bracketing expiries, and the range shown: half the quoted width on each side
        qlo, qhi = max(ys[j][1], ys[j+1][1]), min(ys[j][end], ys[j+1][end])
        push!(df, ("quotes", t, qlo, qhi))
        for (m, lv) in lvs, y in range(qlo - 0.5(qhi - qlo), qhi + 0.5(qhi - qlo), length=801)
            push!(df, (m, t, y, lv(y, t)))
        end
    end
    writetable("fengler_lv_strike.csv", df)
end

@figure "fengler_lv_strike" begin
    df = readcsv("fengler_lv_strike.csv")
    fig = bookFigure(size=(760, 330))
    for (c, t) in enumerate(FENGLER_LV_TIMES)
        ax = bookAxis(fig[1, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Local volatility in %" : "", title=@sprintf("t = %.1f", t))
        q = df[(df.Method.=="quotes").&(df.Time.≈t), :]
        vspan!(ax, q.Y[1], q.Value[1], color=(:gray, 0.15))
        top = 0.0
        for (i, m) in enumerate(("Fengler on the 2D multiquadric", "B-spline AH", "Polynomial collocation"))
            d = df[(df.Method.==m).&(df.Time.≈t), :]
            v = [isfinite(x) && x > 0 ? x : NaN for x in d.Value]
            m == "B-spline AH" && (top = maximum(filter(isfinite, v)))
            lines!(ax, d.Y, v, color=PALETTE[i], linewidth=i == 1 ? 1.6 : 1.1, label=m)
        end
        ylims!(ax, 0, 1.5top)
        c == 1 && axislegend(ax, position=:ct)
    end
    fig
end

## thin plate spline against multiquadric prior: along an expiry, the second derivative 2 ln r + 3 of the kernel r² ln r is
## singular at each center (each quote of the expiry), so that the density of the prior has a logarithmic spike at every
## quote. The projection (vega weights) smooths them into a hump at the money; the multiquadric is smooth from the start.
## First expiry of 23 January 2025.

const TPS_DENSITY_RANGE = (-0.025, 0.045)

@compute "tps_prior_density" begin
    ttes, ys, vols = loadSPX2025("20250123"); n = length(ttes)
    wts = [1 ./ (2 .* v) for v in vols]
    priors = ("Thin plate spline" => VolatilityModels.fitThinPlateSpline2D(ttes, ys, vols; λ=1e-3, timeScale=16.0, weights=wts),
        "Multiquadric" => VolatilityModels.fitMultiquadricSurface2D(ttes, ones(n), ys, vols; m=8))
    yy = range(TPS_DENSITY_RANGE..., length=2001)
    curves = DataFrame(Prior=String[], Kind=String[], X=Float64[], Value=Float64[])
    summary = DataFrame(Prior=String[], PriorRMSE_bp=Float64[], FenglerRMSE_bp=Float64[])
    rmse(w) = (e = [1e4 * (sqrt(max(w(j, y), 0.0) / T) - v) for (j, T) in enumerate(ttes) for (y, v) in zip(ys[j], vols[j])]; sqrt(sum(abs2, e) / length(e)))
    for (name, p) in priors
        fs = fenglerOnPrior(p, ttes, ys)
        wP = (j, y) -> VolatilityModels.totalVarianceDerivatives(p, y, ttes[j])[1]
        wF = (j, y) -> VolatilityModels.varianceByLogmoneyness(fs.sections[j], y, 1.0, ttes[j]) * ttes[j]
        push!(summary, (name, rmse(wP), rmse(wF)))
        append!(curves, DataFrame(Prior=name, Kind="prior", X=collect(yy), Value=[densityFromTotalVariance(y -> wP(1, y), y) for y in yy]))
        append!(curves, DataFrame(Prior=name, Kind="fengler", X=collect(yy), Value=[fenglerDensity(fs.sections[1], y) for y in yy]))
    end
    q = filter(y -> TPS_DENSITY_RANGE[1] <= y <= TPS_DENSITY_RANGE[2], ys[1])
    append!(curves, DataFrame(Prior="Market", Kind="quote", X=q, Value=zeros(length(q))))
    println(summary, "\nfirst expiry T = ", ttes[1])
    writetable("tps_prior_density.csv", curves)
    writetable("tps_prior_density_summary.csv", summary)
end

@figure "tps_prior_density" begin
    df = readcsv("tps_prior_density.csv")
    q = df[df.Kind.=="quote", :X]
    fig = bookFigure(size=(760, 300))
    for (c, name) in enumerate(("Thin plate spline", "Multiquadric"))
        ax = bookAxis(fig[1, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Probability density" : "", title=name * " prior")
        d = df[(df.Prior.==name).&(df.Kind.=="fengler"), :]
        lines!(ax, d.X, d.Value, color=(PALETTE[2], 0.6), linewidth=4, label="Fengler on the prior")
        d = df[(df.Prior.==name).&(df.Kind.=="prior"), :]
        lines!(ax, d.X, d.Value, color=PALETTE[1], linewidth=1, label="Prior")
        scatter!(ax, q, fill(8.3, length(q)), marker=:vline, markersize=9, color=:black, label="Quotes")
        xlims!(ax, -0.02, 0.04); ylims!(ax, 8, 20)
    end
    Legend(fig[0, 1:2], [LineElement(color=(PALETTE[2], 0.6), linewidth=4), LineElement(color=PALETTE[1], linewidth=1.5),
            MarkerElement(marker=:vline, color=:black, markersize=9)], ["Fengler on the prior", "Prior", "Quotes"],
        orientation=:horizontal, tellwidth=false, tellheight=true)
    fig
end

## SPX500 surface of 31 March 2026, with calendar arbitrage at the long end: B-spline AH, CVI, the quadratic LVG with
## increasing local variance (Falck, calibrated from the last expiry to the first) and Fengler's spline on a 2D multiquadric
## (MQ+F, from the last expiry to the first). The MQ+F curves are those of the comparison note (scripts/mqf_common.jl,
## data/mqf_curves.csv), on the same quotes and expiries.

const SPX2026_CASE = "20260331"
const MQF_CURVES = expanduser("~/mypapers/sanos_practice/compare/data/mqf_curves.csv")
const SPX2026_METHODS = ["B-spline AH", "CVI", "LVG, increasing local variance", "MQ+F"]
const SPX2026_LABELS = Dict("B-spline AH" => "B-spline AH", "CVI" => "CVI", "LVG, increasing local variance" => "LVG, increasing loc. var.", "MQ+F" => "Fengler on 2D multiquadric")

"quadratic LVG with increasing local variance from the last expiry to the first (the setting of the comparison note):
10 nested knots per expiry, flat local variance beyond the quotes, boundaries those of the B-spline AH grid"
function calibrateFalckLVG(ttes, ys, vols)
    keep = [j for j in eachindex(ttes) if count(>(0.0), ys[j]) >= 2 && count(<(0.0), ys[j]) >= 2]
    tl = ttes[keep]; ks = [exp.(ys[j]) for j in keep]
    h = max(log(6.0), 6 * vols[keep][end][argmin(abs.(ys[keep][end]))] * sqrt(tl[end]))
    lvg = PDDE.calibrateLVGSurface(collect(tl), ones(length(tl)), ks, normalizedCalls(ks, vols[keep], tl), [ones(length(k)) for k in ks];
        size=10, location="Log-Uniform", useVol=true, order=:backward, L=min(exp(-h), minimum(first.(ks)) / 2), U=max(exp(h), 2maximum(last.(ks))), flatWings=true)
    return lvg, keep
end

@compute "spx_20260331_surfaces" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    summary = DataFrame(Method=String[], Expiry=Float64[], RMSE_bp=Float64[], Time_s=Float64[])
    ttes, ys, vols = loadSPX2025(SPX2026_CASE)
    ks = [exp.(y) for y in ys]
    calibrateAHS(ttes, ks, vols; AHS_UNIFORM...) #compilation
    tAH = @elapsed ah = calibrateAHS(ttes, ks, vols; AHS_UNIFORM...)
    tCVI = @elapsed cvi = VolatilityModels.calibrateConvexVolatilitySurface(ttes, ones(length(ttes)), ys, vols,
        [fill(0.005, length(v)) for v in vols]; basis=:cvi, n=15, λ=0.01)[1]
    tLVG = @elapsed (lvg, keep) = calibrateFalckLVG(ttes, ys, vols)
    ahW = (j, k) -> PDDE.varianceByLogmoneyness(ah, k, ttes[j]) * ttes[j]
    cviW = (j, k) -> cvi.slices[j](k) * ttes[j]
    lvgW = (j, k) -> (i = findfirst(==(j), keep); i === nothing ? NaN : PDDE.varianceByLogmoneyness(lvg.sections[i], k, 1.0, ttes[j]) * ttes[j])
    targets = [argmin(abs.(ttes .- t)) for t in SPX2025_TARGETS]
    for (method, sw, t) in (("B-spline AH", ahW, tAH), ("CVI", cviW, tCVI), ("LVG, increasing local variance", lvgW, tLVG))
        for (j, T) in enumerate(ttes)
            isnan(sw(j, 0.0)) && continue
            e = [1e4 * (sqrt(max(sw(j, y), 0.0) / T) - v) for (y, v) in zip(ys[j], vols[j])]
            push!(summary, (method, T, rmseBp(e), t))
        end
        e = [1e4 * (sqrt(max(sw(j, y), 0.0) / T) - v) for (j, T) in enumerate(ttes) if !isnan(sw(j, 0.0)) for (y, v) in zip(ys[j], vols[j])]
        push!(summary, (method, 0.0, rmseBp(e), t))
        @printf("%s %-31s RMSE %.2f bp, %.2f s\n", SPX2026_CASE, method, rmseBp(e), t)
        for j in targets
            y1, y2 = ys[j][1], ys[j][end]; span = y2 - y1
            for y in range(y1 - 0.25span, y2 + 0.25span, length=301)
                push!(curves, (SPX2026_CASE, method, "vol", ttes[j], y, 100sqrt(max(sw(j, y), 0.0) / ttes[j])))
                d = method == "B-spline AH" ? exp(y) * PDDE.densityNormalized(ah, exp(y), j) : densityFromTotalVariance(k -> sw(j, k), y)
                push!(curves, (SPX2026_CASE, method, "density", ttes[j], y, d))
            end
        end
    end
    #MQ+F: the curves of the comparison note at the same expiries (index of the expiry in column a)
    for l in readlines(MQF_CURVES)[2:end]
        r = split(l, ',')
        (r[1] == SPX2026_CASE && r[2] == "MQ+F" && r[3] in ("iv", "dens")) || continue
        j = parse(Int, r[4]); j in targets || continue
        v = parse(Float64, r[6])
        push!(curves, (SPX2026_CASE, "MQ+F", r[3] == "iv" ? "vol" : "density", ttes[j], parse(Float64, r[5]), r[3] == "iv" ? 100v : v))
    end
    for j in targets
        append!(curves, DataFrame(Case=SPX2026_CASE, Method="Market", Kind="vol", Expiry=ttes[j], X=ys[j], Value=100 .* vols[j]))
    end
    writetable("spx_20260331_surfaces.csv", curves)
    writetable("spx_20260331_summary.csv", summary)
end

## Collocation surfaces (Sections sec:exp_quad_spline_collo and sec:poly_collo_surface) on the three SPX500 surfaces of
## the chapter: the exponential spline surface (10, 17, 31 common knots, floor 0.2σ√T, log-slope penalty 1e-6, monotone
## tails, fitted to the quotes) and the polynomial collocation surface of degree 7 (minimum slope 0.2σ√T, joint fit by
## semidefinite programming). Smiles and densities of the exponential spline at the expiries of the smile panels, and its
## Dupire local volatility along time at y=-0.15 (slopes linear in time between the expiries).

const COLLO_SURFACE_DATES = ["20250123", "20250409", SPX2026_CASE]
const COLLO_KAPPA = 0.2

function polySurfaceFit(ttes, ys, vols; deg=7)
    ks = [exp.(y) for y in ys]
    pw = [Collocation.weightedPrices(true, ks[j], vols[j], ones(length(ks[j])), 1.0, 1.0, ttes[j]) for j in eachindex(ttes)]
    ms = [COLLO_KAPPA * vols[j][argmin(abs.(ys[j]))] * sqrt(ttes[j]) for j in eachindex(ttes)]
    s, _ = Collocation.calibratePolynomialCollocationSurfaceSDP(ttes, ones(length(ttes)), ks, first.(pw), last.(pw); deg=deg, minSlope=ms)
    return s
end
"Dupire local volatility (in %) of the exponential spline surface at the log-moneyness y and the time t (forward 1)"
function logSplineLocalVol(surf, y, t; h=1e-5)
    k = exp(y)
    dt = (VolatilityModels.priceEuropean(surf, k >= 1, k, 1.0, t + h) - VolatilityModels.priceEuropean(surf, k >= 1, k, 1.0, t - h)) / 2h
    dens = Collocation.LogSplineModel.density(VolatilityModels.sliceAt(surf, t), k)
    return 100 * sqrt(max(2dt / (k^2 * dens), 0.0))
end

@compute "spx_collocation_surfaces" begin
    curves = DataFrame(Case=String[], Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    summary = DataFrame(Case=String[], Method=String[], RMSE_bp=Float64[], MaxError_bp=Float64[], Time_s=Float64[], Quotes=Int[], Expiries=Int[])
    let (ttes, ys, vols) = loadSPX2025(COLLO_SURFACE_DATES[1]) #compilation
        VolatilityModels.calibrateLogSplineSurface(ttes, ones(length(ttes)), [exp.(y) for y in ys], vols)
        polySurfaceFit(ttes, ys, vols)
    end
    for case in COLLO_SURFACE_DATES
        ttes, ys, vols = loadSPX2025(case)
        ks = [exp.(y) for y in ys]
        tES = @elapsed (es, _, _) = VolatilityModels.calibrateLogSplineSurface(ttes, ones(length(ttes)), ks, vols)
        tPoly = @elapsed poly = polySurfaceFit(ttes, ys, vols)
        esVol = (j, y) -> (k = exp(y); smileVol(VolatilityModels.priceEuropean(es, k >= 1, k, j), k, ttes[j]))
        polyVol = (j, y) -> (k = exp(y); smileVol(Collocation.priceEuropean(poly, k >= 1, k, j), k, ttes[j]))
        for (method, vol, t) in (("Exponential spline", esVol, tES), ("Polynomial collocation", polyVol, tPoly))
            e = [1e4 * (vol(j, y) - v) for (j, T) in enumerate(ttes) for (y, v) in zip(ys[j], vols[j])]
            push!(summary, (case, method, rmseBp(e), maximum(abs, filter(isfinite, e)), t, sum(length, ys), length(ttes)))
            @printf("%s %-22s RMSE %.2f bp, max %.1f bp, %.2f s\n", case, method, rmseBp(e), maximum(abs, filter(isfinite, e)), t)
        end
        for target in SPX2025_TARGETS
            j = argmin(abs.(ttes .- target))
            y1, y2 = ys[j][1], ys[j][end]
            span = y2 - y1
            for y in range(y1 - 0.25span, y2 + 0.25span, length=301)
                push!(curves, (case, "Exponential spline", "vol", ttes[j], y, 100esVol(j, y)))
                push!(curves, (case, "Exponential spline", "density", ttes[j], y, exp(y) * Collocation.LogSplineModel.density(es.slices[j], exp(y))))
            end
        end
        if case != SPX2026_CASE
            for t in range(ttes[2], 5.0, length=1000)
                push!(curves, (case, "Exponential spline", "lvcut", t, -0.15, logSplineLocalVol(es, -0.15, t)))
            end
        end
    end
    writetable("spx_collocation_surfaces.csv", curves)
    writetable("spx_collocation_summary.csv", summary)
end
## Illustrations of the collocation surfaces on 23 January 2025: calendar polynomials and closed-form local volatility of the
## polynomial surface of degree seven; slopes per expiry and densities of the exponential spline surface

@compute "collocation_surface_examples" begin
    ttes, ys, vols = loadSPX2025("20250123")
    ks = [exp.(y) for y in ys]
    es, _, _ = VolatilityModels.calibrateLogSplineSurface(ttes, ones(length(ttes)), ks, vols)
    poly = polySurfaceFit(ttes, ys, vols)
    rows = DataFrame(Method=String[], Kind=String[], Expiry=Float64[], X=Float64[], Value=Float64[])
    for j in 2:length(ttes), x in range(-4.0, 4.0, length=161)
        r = Collocation.calendarPolynomial(poly.coeffs[j-1], poly.coeffs[j])
        push!(rows, ("Polynomial", "calendar", ttes[j], x, evalpoly(x, r)))
    end
    for y in (-0.15, 0.0, 0.05), t in range(0.002, 3.0, length=1500)
        push!(rows, ("Polynomial", @sprintf("lv%.2f", y), t, y, 100Collocation.localVolatility(poly, exp(y), t)))
    end
    for (j, T) in enumerate(ttes), (z, sl) in zip(es.slices[j].z, es.slices[j].s)
        push!(rows, ("Exponential spline", "slope", T, z, sl))
    end
    for target in SPX2025_TARGETS
        j = argmin(abs.(ttes .- target))
        span = ys[j][end] - ys[j][1]
        for y in range(ys[j][1] - 0.25span, ys[j][end] + 0.25span, length=301)
            push!(rows, ("Exponential spline", "density", ttes[j], y, exp(y) * Collocation.LogSplineModel.density(es.slices[j], exp(y))))
        end
    end
    writetable("collocation_surface_examples.csv", rows)
end

@figure "poly_surface_20250123" begin
    df = readcsv("collocation_surface_examples.csv")
    fig = bookFigure(size=(760, 300))
    ax = bookAxis(fig[1, 1], xlabel="Gaussian x", ylabel=L"r_j(x)", yscale=log10)
    d = df[(df.Method.=="Polynomial").&(df.Kind.=="calendar"), :]
    ts = sort(unique(d.Expiry))
    cmap = cgrad(:viridis)
    for (i, t) in enumerate(ts)
        e = d[d.Expiry.==t, :]
        lines!(ax, e.X, max.(e.Value, 1e-12), color=get(cmap, (i - 1) / max(length(ts) - 1, 1)), linewidth=1.2)
    end
    ax2 = bookAxis(fig[1, 2], xlabel="Time to maturity", ylabel="Local volatility in %")
    for (i, y) in enumerate((-0.15, 0.0, 0.05))
        e = df[(df.Method.=="Polynomial").&(df.Kind.==@sprintf("lv%.2f", y)), :]
        lines!(ax2, e.Expiry, e.Value, color=PALETTE[i], label=@sprintf("y = %.2f", y))
    end
    ylims!(ax2, 0, 60)
    axislegend(ax2, position=:rt)
    fig
end

@figure "expspline_20250123" begin
    df = readcsv("collocation_surface_examples.csv")
    fig = bookFigure(size=(760, 300))
    ax = bookAxis(fig[1, 1], xlabel="Knot z", ylabel="Slope", yscale=log10)
    d = df[(df.Method.=="Exponential spline").&(df.Kind.=="slope"), :]
    ts = sort(unique(d.Expiry))
    cmap = cgrad(:viridis)
    for (i, t) in enumerate(ts)
        e = d[d.Expiry.==t, :]
        scatterlines!(ax, e.X, e.Value, color=get(cmap, (i - 1) / max(length(ts) - 1, 1)), linewidth=1.2, markersize=4)
    end
    ax2 = bookAxis(fig[1, 2], xlabel="Forward log-moneyness", ylabel="Probability density")
    d = df[(df.Method.=="Exponential spline").&(df.Kind.=="density"), :]
    for (i, t) in enumerate(sort(unique(d.Expiry)))
        e = d[d.Expiry.==t, :]
        lines!(ax2, e.X, e.Value, color=PALETTE[i], label=@sprintf("T = %.2f", t))
    end
    axislegend(ax2, position=:rt)
    fig
end

"implied volatility of an undiscounted out-of-the-money price (forward 1), NaN if none"
smileVol(p, k, T) = try
    Black.impliedVolatility(k >= 1, max(p, 1e-300), 1.0, k, T, 1.0)
catch
    NaN
end

@figure "spx_20260331_smiles" begin
    df = readcsv("spx_20260331_surfaces.csv")
    fig = bookFigure(size=(900, 520))
    Legend(fig[0, 1:3], vcat([LineElement(color=(C_RIBBON, 0.5), linewidth=6)], [LineElement(color=PALETTE[i], linewidth=3) for i in eachindex(SPX2026_METHODS)]),
        vcat(["Market"], [SPX2026_LABELS[m] for m in SPX2026_METHODS]), orientation=:horizontal, nbanks=2, tellwidth=false, tellheight=true)
    expiries = sort(unique(df[df.Kind.=="vol", :Expiry]))
    for (c, t) in enumerate(expiries)
        ax = bookAxis(fig[1, c], ylabel=c == 1 ? "Implied vol. in %" : "", title=@sprintf("T = %.2f", t))
        q = df[(df.Method.=="Market").&(df.Expiry.≈t), :]
        referenceScatter!(ax, q.X, q.Value, label="Market", dense=true)
        for (i, mth) in enumerate(SPX2026_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="vol").&(df.Expiry.≈t), :]
            lines!(ax, d.X, d.Value, label=mth, color=PALETTE[i])
        end
        axd = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Density" : "")
        for (i, mth) in enumerate(SPX2026_METHODS)
            d = df[(df.Method.==mth).&(df.Kind.=="density").&(df.Expiry.≈t), :]
            lines!(axd, d.X, d.Value, label=mth, color=PALETTE[i])
        end
        linkxaxes!(ax, axd)
    end
    fig
end

## SANOS: Dupire local volatility at the first expiry, beyond the quotes, on 13 February and 10 March 2025: the model of
## the book (P0, book_sanos_curves.csv of sanos_julia examples/book_sanos_p0.jl), the enhanced version (S2+P: eta per
## expiry, kernel grid, roughness penalty), and the enhanced slices with the total implied variance linear in time at fixed
## log-moneyness (S2+P lin, sanos_linear_variance.jl, quadratic mean of the two sides of the expiry, as a central difference)

const SANOS_LV_LINEAR = expanduser("~/mypapers/sanos_practice/data/sanos_linear_variance.csv")
const SANOS_LV_CONFIGS = ["P0" => "SANOS", "S2+P" => "enhanced", "S2+P lin" => "enhanced, linear total variance"]

@compute "sanos_lv_first_expiry" begin
    df = DataFrame(Case=String[], Config=String[], Expiry=Float64[], QuoteMin=Float64[], QuoteMax=Float64[], X=Float64[], Value=Float64[])
    rows = [split(l, ',') for l in readlines(SANOS_BOOK_CURVES)[2:end]]
    linear = CSV.read(SANOS_LV_LINEAR, DataFrame, types=Dict(:case => String))
    for case in ("20250213", "20250310")
        rc = filter(r -> r[1] == case && r[4] == "1", rows)
        tau = parse(Float64, only(r for r in rc if r[2] == "P0" && r[3] == "tau")[6])
        qr = only(r for r in rc if r[2] == "P0" && r[3] == "qrange")
        qmin, qmax = parse(Float64, qr[5]), parse(Float64, qr[6])
        for r in rc
            if r[3] == "lvfirst" && r[2] in ("P0", "S2+P")
                push!(df, (case, r[2], tau, qmin, qmax, parse(Float64, r[5]), parse(Float64, r[6])))
            elseif r[3] == "node" && r[2] == "P0"
                y = parse(Float64, r[5])
                -0.5 <= y <= 0.2 && push!(df, (case, "node", tau, qmin, qmax, y, 1.0))
            end
        end
        before, after = (linear[(linear.case.==case).&(linear.kind.==k), :] for k in ("T1-", "T1+"))
        for (y, l0, l1) in zip(before.y, before.lin, after.lin)
            push!(df, (case, "S2+P lin", tau, qmin, qmax, y, sqrt((l0^2 + l1^2) / 2)))
        end
    end
    writetable("sanos_lv_first_expiry.csv", df)
end

@figure "sanos_lv_first_expiry" begin
    df = readcsv("sanos_lv_first_expiry.csv")
    fig = bookFigure(size=(760, 360))
    Legend(fig[0, 1:2], [LineElement(color=PALETTE[i], linewidth=3, linestyle=i == 3 ? :dash : :solid) for i in eachindex(SANOS_LV_CONFIGS)], [last(c) for c in SANOS_LV_CONFIGS],
        orientation=:horizontal, tellwidth=false, tellheight=true)
    for (c, (case, ttl)) in enumerate((("20250213", "13 Feb. 2025"), ("20250310", "10 Mar. 2025")))
        d0 = df[string.(df.Case).==case, :]
        ax = bookAxis(fig[1, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Local volatility in %" : "", yscale=log10,
            title=@sprintf("%s, T = %.3f", ttl, d0.Expiry[1]))
        vspan!(ax, [d0.QuoteMin[1]], [d0.QuoteMax[1]], color=(C_GRID, 0.6))
        for (i, (cfg, label)) in enumerate(SANOS_LV_CONFIGS)
            d = d0[d0.Config.==cfg, :]
            keep = isfinite.(d.Value) .& (d.Value .> 0)
            lines!(ax, d.X[keep], d.Value[keep], label=label, color=PALETTE[i], linestyle=i == 3 ? :dash : :solid)
        end
        nodes = d0.X[d0.Config.=="node"]
        linesegments!(ax, vec([Point2f(x, y) for y in (4.0, 6.5), x in nodes]), color=:black, linewidth=0.8)
        ylims!(ax, 4, 2e6)
    end
    fig
end

## Kahale surface: first expiry density and Dupire local volatility in time of several surfaces, from the data of the
## note on the Kahale surface (mypapers/kahale_first_slice, its scripts kfs_*.jl compute them in their own projects:
## SANOS in sanos_julia; the others with AQFED); all the methods are calibrated to the whole surface

const KFS_DATA = expanduser("~/mypapers/kahale_first_slice/data")
#first expiry: (file, method name in the note, label, panel) exact fits (a), least-squares fits (b)
const KFS_DENSITY = [("sanos", "SANOS P0", "SANOS", 1), ("ah", "B-spline AH FD", "B-spline AH", 1), ("rbf", "CVI 15", "CVI, 15 knots, λ = 10⁻⁴", 1),
    ("rbf", "CVI", "CVI", 2), ("ls", "Exp. spline", "Exponential spline", 2), ("poly", "Poly 9", "Polynomial, degree 9", 2), ("rbf", "MQ+F", "MQ+F", 2)]
const KFS_LV = [("ah", "B-spline AH FD", "B-spline AH"), ("sanos", "SANOS P0", "SANOS"), ("rbf", "CVI", "CVI"),
    ("ls", "Exp. spline", "Exponential spline"), ("poly", "Poly 9", "Polynomial, degree 9")]
const KFS_LV_Y = (-0.1, 0.1, -0.3, 0.5) #inside the quotes (top), at the edge and beyond them (bottom)

@compute "kahale_first_expiry" begin
    df = DataFrame(Kind=String[], Label=String[], Panel=Int[], Y=Float64[], T=Float64[], Value=Float64[])
    read(f) = CSV.read(joinpath(KFS_DATA, f), DataFrame)
    for (f, m, label, p) in KFS_DENSITY
        d = read(f * ".csv")
        d = d[(d.method.==m).&(d.setting.=="surface").&(d.kind.=="density"), :]
        append!(df, DataFrame(Kind="density", Label=label, Panel=p, Y=d.y, T=0.175, Value=d.value))
        s = read(f * "_summary.csv")
        r = only(eachrow(s[(s.method.==m).&(s.setting.=="surface"), :]))
        push!(df, ("rmse", label, p, NaN, r.surface_rmse_bp, r.rmse_bp)) #T: RMSE on the surface, Value: on the first expiry
    end
    for (f, m, label) in KFS_LV
        d = read(f * "_lv.csv")
        for (p, y) in enumerate(KFS_LV_Y)
            e = d[(d.method.==m).&(d.grid.==(abs(y) <= 0.35 ? "quotes" : "wings")).&(abs.(d.y .- y).<1e-9), :]
            append!(df, DataFrame(Kind="lv", Label=label, Panel=p, Y=y, T=e.t, Value=e.lv))
        end
    end
    q = read("quotes.csv")
    append!(df, DataFrame(Kind="quote", Label="", Panel=0, Y=q.y, T=q.tte, Value=q.vol))
    writetable("kahale_first_expiry.csv", df)
end

@figure "kahale_first_expiry" begin
    df = readcsv("kahale_first_expiry.csv")
    q = df[df.Kind.=="quote", :]
    y1 = q.Y[q.T.==minimum(q.T)]
    fig = bookFigure(size=(760, 460))
    for (p, ttl) in enumerate(("Exact or nearly exact fits", "Least-squares fits"))
        ax = bookAxis(fig[1, p], xlabel="Forward log-moneyness", ylabel=p == 1 ? "Probability density" : "", title=ttl)
        for (i, label) in enumerate(unique(df.Label[(df.Kind.=="density").&(df.Panel.==p)]))
            d = df[(df.Kind.=="density").&(df.Label.==label), :]
            r = only(eachrow(df[(df.Kind.=="rmse").&(df.Label.==label), :]))
            lines!(ax, d.Y, d.Value, color=PALETTE[i], linestyle=[:solid, :dash, :dot, :dashdot][i], label=@sprintf("%s (%.1f bp)", label, r.Value))
        end
        linesegments!(ax, vec([Point2f(x, y) for y in (0.0, 0.25), x in y1]), color=:black, linewidth=0.8)
        xlims!(ax, -0.22, 0.38); ylims!(ax, 0, nothing)
        Legend(fig[2, p], ax, framevisible=false, tellheight=true, tellwidth=false, rowgap=0)
    end
    fig
end

@figure "kahale_lv_time" begin
    df = readcsv("kahale_first_expiry.csv")
    ttes = sort(unique(df.T[df.Kind.=="quote"]))
    fig = bookFigure(size=(760, 720))
    labels = [l for (_, _, l) in KFS_LV]
    for (p, y) in enumerate(KFS_LV_Y)
        r, c = fldmod1(p, 2)
        ax = bookAxis(fig[r, c], xlabel=r == 2 ? "Time to expiry" : "", ylabel=c == 1 ? "Local volatility in %" : "", xscale=log10,
            yscale=r == 2 ? log10 : identity, title=@sprintf("Forward log-moneyness %.1f", y),
            xticks=([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"]))
        p == 3 && (ax.yticks = ([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"]))
        p == 4 && (ax.yticks = ([10, 100, 1000, 10000], ["10", "100", "1000", "10000"]))
        vlines!(ax, ttes, color=C_GRID, linewidth=0.8)
        for (i, label) in enumerate(labels)
            d = df[(df.Kind.=="lv").&(df.Label.==label).&(df.Panel.==p), :]
            lines!(ax, d.T, d.Value, color=PALETTE[i], linestyle=[:solid, :dash, :dot, :dashdot, :solid][i], label=label)
        end
        p == 1 && Legend(fig[0, 1:2], ax, orientation=:horizontal, nbanks=2, framevisible=false, tellheight=true, tellwidth=false)
    end
    fig
end

## Kahale surface: ripples in strike of the local volatility of the exact or nearly exact fits against smoothed fits, at
## t = 2.5, from the data of the note (kfs_ah_wiggles.jl for the B-spline Andreasen-Huge model, kfs_rbf.jl, kfs_ls.jl)
const KFS_WIGGLE_T = 2.5
#(panel, label, source file, method in the note, color index, linestyle)
const KFS_WIGGLES = [(1, "AH, 12 knots", "ah_wiggles", "AH 12", 1, :solid),
    (1, "CVI, 15 knots, λ = 10⁻⁴", "rbf", "CVI 15", 0, :dash),
    (1, "Exp. spline, no penalty", "ls", "Exp. spline quotes", 3, :solid),
    (2, "AH, 12 knots, penalty 0.01", "ah_wiggles", "AH 12 pen", 1, :solid),
    (2, "CVI, 8 knots, λ = 0.01", "rbf", "CVI", 0, :dash),
    (2, "Exp. spline, logistic", "ls", "Exp. logistic", 3, :solid),
    (2, "Exp. spline", "ls", "Exp. spline", 4, :dashdot),
    (2, "SANOS", "sanos", "SANOS P0", 2, :dot)]

@compute "kahale_lv_strike" begin
    df = DataFrame(Panel=Int[], Label=String[], Kind=String[], Y=Float64[], Value=Float64[])
    read(f) = CSV.read(joinpath(KFS_DATA, f), DataFrame)
    w = read("ah_wiggles.csv")
    for (p, label, f, m, _, _) in KFS_WIGGLES
        if f == "ah_wiggles"
            d = w[(w.method.==m).&(w.kind.=="dupire"), :]
            rmse = only(w[(w.method.==m).&(w.kind.=="rmse"), :value])
            append!(df, DataFrame(Panel=p, Label=label, Kind="lv", Y=d.y, Value=d.value))
        else
            l = read(f * "_lv.csv"); l = l[(l.method.==m).&(l.grid.=="quotes"), :]
            tc = unique(l.t)[argmin(abs.(unique(l.t) .- KFS_WIGGLE_T))]
            d = sort(l[l.t.==tc, :], :y)
            s = read(f * "_summary.csv")
            rmse = only(s[(s.method.==m).&(s.setting.=="surface"), :surface_rmse_bp])
            append!(df, DataFrame(Panel=p, Label=label, Kind="lv", Y=d.y, Value=d.lv))
        end
        push!(df, (p, label, "rmse", NaN, rmse))
    end
    q = read("quotes.csv")
    tn = minimum(q.tte[q.tte.>=KFS_WIGGLE_T])
    append!(df, DataFrame(Panel=0, Label="", Kind="quote", Y=q.y[q.tte.==tn], Value=tn))
    writetable("kahale_lv_strike.csv", df)
end

@figure "kahale_lv_strike" begin
    df = readcsv("kahale_lv_strike.csv")
    yq = df.Y[df.Kind.=="quote"]
    fig = bookFigure(size=(760, 560))
    for (p, ttl) in enumerate(("Exact or nearly exact fits", "Smoothed fits"))
        ax = bookAxis(fig[1, p], xlabel="Forward log-moneyness", ylabel=p == 1 ? "Local volatility in %" : "", title=@sprintf("%s, t = %.1f", ttl, KFS_WIGGLE_T))
        for (pp, label, _, _, ci, ls) in KFS_WIGGLES
            pp == p || continue
            d = df[(df.Kind.=="lv").&(df.Label.==label), :]
            r = only(df[(df.Kind.=="rmse").&(df.Label.==label), :Value])
            lines!(ax, d.Y, d.Value, color=ci == 0 ? :black : PALETTE[ci], linestyle=ls, label=@sprintf("%s (%.1f bp)", label, r))
        end
        linesegments!(ax, vec([Point2f(x, v) for v in (8.0, 9.5), x in yq]), color=:black, linewidth=0.8)
        ylims!(ax, 8, 26); ax.yticks = 8:4:24
        Legend(fig[2, p], ax, framevisible=false, tellheight=true, tellwidth=false, rowgap=0)
    end
    fig
end

## Exact interpolation of the quotes (sec:rbf): the natural cubic spline in variance against log-moneyness and the
## multiquadric with a linear term and a bandwidth per center, twice the local spacing of the quotes, on the five Δ quotes of
## AUD/NZD 1w (sparse) and on the first expiry of the SPX500 surface of 23 January 2025 (41 quotes preprocessed by the data
## provider, dense), with the classical side conditions or with imposed wing slopes (secants of the two outer quotes,
## clamped to Lee's [0, 2/T]). All are free of arbitrage on the sparse quotes; on the dense ones, the multiquadric with
## side conditions oscillates in the outer intervals and its density turns negative there, not with the wing slopes.

"natural cubic spline of the values v at the abscissas y, continued linearly"
function naturalCubicSpline(y, v)
    n = length(y); h = diff(y); A = zeros(n, n); r = zeros(n); A[1, 1] = 1; A[n, n] = 1
    for i in 2:n-1
        A[i, i-1] = h[i-1]; A[i, i] = 2(h[i-1] + h[i]); A[i, i+1] = h[i]
        r[i] = 6((v[i+1] - v[i]) / h[i] - (v[i] - v[i-1]) / h[i-1])
    end
    M = A \ r
    return x -> begin
        x <= y[1] && return v[1] + ((v[2] - v[1]) / h[1] - h[1] * M[2] / 6) * (x - y[1])
        x >= y[n] && return v[n] + ((v[n] - v[n-1]) / h[n-1] + h[n-1] * M[n-1] / 6) * (x - y[n])
        i = clamp(searchsortedlast(y, x), 1, n - 1); a = (y[i+1] - x) / h[i]; b = (x - y[i]) / h[i]
        a * v[i] + b * v[i+1] + ((a^3 - a) * M[i] + (b^3 - b) * M[i+1]) * h[i]^2 / 6
    end
end
"""exact multiquadric interpolation with a linear term and the bandwidths c (one per center), Equation eqn:rbf_linear_system.
With slopes = (sL, sR), the two remaining equations impose the asymptotic slopes of the variance, sL as y -> -oo (growth
in -y) and sR as y -> +oo; with slopes = nothing, they are the classical side conditions sum(alpha) = sum(alpha y) = 0."""
function exactMultiquadric(y, v, c; slopes=wingSlopes(y, v))
    n = length(y)
    A = [sqrt(1 + ((y[i] - y[j]) / c[j])^2) for i in 1:n, j in 1:n]
    P = hcat(ones(n), y)
    s = if isnothing(slopes)
        [A P; P' zeros(2, 2)] \ [v; 0; 0]
    else
        r = (1 ./ c)'
        [A P; r 0 1; r 0 -1] \ [v; slopes[2]; slopes[1]]
    end
    α, β = s[1:n], s[n+1:end]
    return x -> sum(α[j] * sqrt(1 + ((x - y[j]) / c[j])^2) for j in 1:n) + β[1] + β[2] * x
end
"secant slopes of the variance v over the two outer quotes on each side, clamped to Lee's [0, 2/T] when T is given"
function wingSlopes(y, v, T=Inf)
    n = length(y)
    return (clamp(-(v[2] - v[1]) / (y[2] - y[1]), 0.0, 2 / T), clamp((v[n] - v[n-1]) / (y[n] - y[n-1]), 0.0, 2 / T))
end
localSpacing(y) = [j == 1 ? y[2] - y[1] : j == length(y) ? y[end] - y[end-1] : (y[j+1] - y[j-1]) / 2 for j in eachindex(y)]

const RBF_CASES = [("AUD/NZD 1w, 5 quotes", :audnzd), ("SPX500 23 Jan. 2025, T = 0.08, 41 quotes", :spx)]
@compute "rbf_exact_sparse_dense" begin
    out = DataFrame(Case=String[], Method=String[], Kind=String[], X=Float64[], Value=Float64[])
    for (name, key) in RBF_CASES
        y, vols, T = if key == :audnzd
            d = loadSmile(AUDNZD); (logmoneyness(d), d.vols, d.tte)
        else
            ttes, ys, vs = loadSPX2025("20250123"); (ys[1], vs[1], ttes[1])
        end
        v = vols .^ 2
        c = 2 .* localSpacing(y)
        for (method, f) in (("Natural cubic spline", naturalCubicSpline(y, v)),
            ("Multiquadric, side conditions", exactMultiquadric(y, v, c, slopes=nothing)),
            ("Multiquadric, wing slopes", exactMultiquadric(y, v, c, slopes=wingSlopes(y, v, T))))
            span = y[end] - y[1]
            for x in range(y[1] - 0.25span, y[end] + 0.25span, length=1501)
                push!(out, (name, method, "vol", x, 100sqrt(max(f(x), 0.0))))
                push!(out, (name, method, "density", x, densityFromTotalVariance(k -> T * f(k), x)))
            end
        end
        for (x, s) in zip(y, vols)
            push!(out, (name, "Market", "vol", x, 100s))
        end
    end
    writetable("rbf_exact_sparse_dense.csv", out)
end

@figure "rbf_exact_sparse_dense" begin
    df = readcsv("rbf_exact_sparse_dense.csv")
    fig = bookFigure(size=(760, 560))
    for (c, (name, _)) in enumerate(RBF_CASES)
        d = df[df.Case.==name, :]
        ax1 = bookAxis(fig[1, c], xlabel="", ylabel=c == 1 ? "Volatility in %" : "", title=name)
        ax2 = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Probability density" : "")
        for (i, m) in enumerate(("Natural cubic spline", "Multiquadric, side conditions", "Multiquadric, wing slopes"))
            ls = (:solid, :dot, :dash)[i]
            e = d[(d.Method.==m).&(d.Kind.=="vol"), :]
            lines!(ax1, e.X, e.Value, color=PALETTE[i], linestyle=ls, label=m)
            e = d[(d.Method.==m).&(d.Kind.=="density"), :]
            lines!(ax2, e.X, e.Value, color=PALETTE[i], linestyle=ls, label=m)
        end
        q = d[d.Method.=="Market", :]
        referenceScatter!(ax1, q.X, q.Value, label="Market", dense=false, markersize=6)
        hlines!(ax2, [0.0], color=:gray, linewidth=0.5)
        c == 2 && ylims!(ax2, -1.5, 4) #zoom on the wings, the peak is the same for all
        c == 1 && Legend(fig[3, 1:2], ax2, orientation=:horizontal, framevisible=false, tellheight=true)
    end
    fig
end

## Choice of norm for the closest arbitrage-free prices (sec:arbitrage_free_qp): the L2 projection (QP eqn:call_qp, solved
## by Collocation.filterConvexPrices) against the L1 projection (linear program, Clarabel), and the iteratively reweighted
## least squares (IRLS) that solves the L1 problem by repeated QPs, on SPXW 1w (2017) and SPX500 1m (2018) quotes with the
## inverse vega weights of the book. A synthetic study on an SVI smile with noise and stale quotes compares the errors of
## both projections to the true smile.

"constraints G z ≤ h of the projection QP eqn:call_qp, with the margin ε"
function projectionConstraints(strikes, forward; ε=1e-10)
    n = length(strikes); G = zeros(2n, n); h = zeros(2n)
    for i in 2:n-1
        dm, dp = strikes[i] - strikes[i-1], strikes[i+1] - strikes[i]
        G[i, i-1] = -1 / dm; G[i, i] = 1 / dm + 1 / dp; G[i, i+1] = -1 / dp
    end
    G[1, 1] = 1 / (strikes[2] - strikes[1]); G[1, 2] = -G[1, 1]
    G[n, n] = 1 / (strikes[n] - strikes[n-1]); G[n, n-1] = -G[n, n]
    for i in 1:n
        h[i] = -ε; G[n+i, i] = -1; h[n+i] = -max(forward - strikes[i], 0) - ε
    end
    h[1] = 1 - ε
    return G, h
end
"L1 projection: minimize Σ w_i |z_i - c_i| subject to G z ≤ h, as a linear program in (z, t) with -t ≤ z - c ≤ t (sparse)"
function projectL1(strikes, c, w, forward; ε=1e-10)
    SAm = Collocation.SparseArrays; CL = Collocation.Clarabel
    n = length(c); G, h = projectionConstraints(strikes, forward, ε=ε); G = SAm.sparse(G)
    Id = SAm.spdiagm(0 => ones(n))
    A = [G SAm.spzeros(2n, n); Id -Id; -Id -Id]
    solver = CL.Solver(SAm.spzeros(2n, 2n), [zeros(n); w], A, [h; c; -c],
        [CL.NonnegativeConeT(4n)], CL.Settings(verbose=false, tol_gap_abs=1e-14, tol_gap_rel=1e-12, tol_feas=1e-12))
    return CL.solve!(solver).x[1:n]
end
"L2 projection eqn:call_qp with the weights W = diag(w)"
projectL2(strikes, c, w, forward; ε=1e-10) = Collocation.filterConvexPrices(strikes, c, w, forward, forceConvexity=true, tol=ε)[2]
"IRLS for the L1 projection: QP eqn:call_qp with W_ii = sqrt(w_i / max(|z_i - c_i|, δ)), z from the previous iteration, from the L2 projection"
function projectIRLS(strikes, c, w, forward; iterations=50, δ=1e-9 * maximum(c))
    z = projectL2(strikes, c, w, forward); objective = [sum(w .* abs.(z .- c))]
    for _ in 1:iterations
        z = projectL2(strikes, c, sqrt.(w ./ max.(abs.(z .- c), δ)), forward)
        push!(objective, sum(w .* abs.(z .- c)))
    end
    return z, objective
end

"L2 projection with the smoothing penalty eqn:call_qp_penalty λ w̄² (K_m-K_1)⁴/(m-3) Σ (p_{i+1}-p_i)² on the discrete density
p_i = 2 b_i/(K_{i+1}-K_{i-1}) of the butterflies b = -(G z)_{2..m-1}, w̄² the mean squared weight; λ does not depend on m"
function projectSmooth(strikes, c, w, forward, λ; ε=1e-10)
    SAm = Collocation.SparseArrays; CL = Collocation.Clarabel
    m = length(c); G, h = projectionConstraints(strikes, forward, ε=ε); G = SAm.sparse(G)
    D = SAm.spdiagm(m - 3, m - 2, 0 => -ones(m - 3), 1 => ones(m - 3))
    S = SAm.spdiagm(0 => 2 ./ (strikes[3:end] .- strikes[1:end-2]))
    B = D * S * G[2:m-1, :]
    P = 2 .* (SAm.spdiagm(0 => w .^ 2) .+ (λ * sum(abs2, w) / m * (strikes[end] - strikes[1])^4 / (m - 3)) .* (B' * B))
    solver = CL.Solver(P, -2 .* w .^ 2 .* c, G, h, [CL.NonnegativeConeT(2m)],
        CL.Settings(verbose=false, tol_gap_abs=1e-14, tol_gap_rel=1e-12, tol_feas=1e-12))
    return CL.solve!(solver).x
end
const SMOOTH_LAMBDA = 1e-5

"L1 projection with ℓ1 trend filtering of the discrete density, eqn:call_lp_trend: minimize Σ w_i |z_i - c_i| + μ Σ |p_{i+1} - 2p_i + p_{i-1}|,
μ = λ (Σ w_i) (K_m-K_1)³/(m-4), as a sparse linear program in (z, t, u) with -t ≤ z - c ≤ t and -u ≤ D₂ S G_b z ≤ u"
function projectTrendFilter(strikes, c, w, forward, λ; ε=1e-10)
    SAm = Collocation.SparseArrays; CL = Collocation.Clarabel
    m = length(c); G, h = projectionConstraints(strikes, forward, ε=ε); G = SAm.sparse(G)
    diffm(n) = SAm.spdiagm(n - 1, n, 0 => -ones(n - 1), 1 => ones(n - 1))
    B = diffm(m - 3) * diffm(m - 2) * SAm.spdiagm(0 => 2 ./ (strikes[3:end] .- strikes[1:end-2])) * G[2:m-1, :]
    n = size(B, 1); μ = λ * sum(w) * (strikes[end] - strikes[1])^3 / n
    Id, In = SAm.spdiagm(0 => ones(m)), SAm.spdiagm(0 => ones(n))
    A = [G SAm.spzeros(2m, m) SAm.spzeros(2m, n); Id -Id SAm.spzeros(m, n); -Id -Id SAm.spzeros(m, n); B SAm.spzeros(n, m) -In; -B SAm.spzeros(n, m) -In]
    solver = CL.Solver(SAm.spzeros(2m + n, 2m + n), [zeros(m); w; fill(μ, n)], A, [h; c; -c; zeros(2n)], [CL.NonnegativeConeT(4m + 2n)],
        CL.Settings(verbose=false, tol_gap_abs=1e-12, tol_gap_rel=1e-10, tol_feas=1e-12))
    return CL.solve!(solver).x[1:m]
end
const TREND_LAMBDA = 1e-6

const L1L2_CASES = [("SPXW 1w", "spxw170324_170316", (-0.245, -0.14)), ("SPX500 1m", "spx500_20180205_1m", (0.02, 0.1))]
@compute "l1_l2_projection" begin
    out = DataFrame(Case=String[], Method=String[], Kind=String[], X=Float64[], Value=Float64[])
    for (name, file, (lo, hi)) in L1L2_CASES
        d = loadSmile(file); T, f = d.tte, d.forward
        y = log.(d.strikes ./ f)
        c, w = Collocation.weightedPrices(true, d.strikes, d.vols, d.weights, f, 1.0, T, vegaFloor=1e-8)
        z2, z1 = projectL2(d.strikes, c, w, f), projectL1(d.strikes, c, w, f)
        zi, obj = projectIRLS(d.strikes, c, w, f)
        iv(z) = [Black.impliedVolatility(true, x, f, k, T, 1.0) for (x, k) in zip(z, d.strikes)]
        @printf("%s: L1 objective of L2 %.5g, IRLS after 1, 5, 50 iterations %.5g %.5g %.5g, LP %.5g\n", name, obj[1], obj[2], obj[6], obj[end], sum(w .* abs.(z1 .- c)))
        yy = range(lo, hi, length=801)
        zs = projectSmooth(d.strikes, c, w, f, SMOOTH_LAMBDA)  #L2 with the smoothing penalty eqn:call_qp_penalty
        zt = projectTrendFilter(d.strikes, c, w, f, TREND_LAMBDA)  #L1 with trend filtering eqn:call_lp_trend
        for (m, v) in (("Market", d.vols), ("L2", iv(z2)), ("L1", iv(z1)), ("IRLS", iv(zi)), ("L2 penalized", iv(zs)), ("L1 trend filtering", iv(zt)))
            dv = 1e4 .* (v .- d.vols)
            spline = naturalCubicSpline(y, v .^ 2)
            yd = range(y[1], y[end], length=4000)
            dens = [densityFromTotalVariance(k -> T * spline(k), x) for x in yd]
            @printf("  %-6s moved %3d (>1 bp) of %d, max %6.1f bp | spline density min %7.2f, negative mass %.3f\n", m, count(abs.(dv) .> 1),
                length(dv), maximum(abs, dv), minimum(dens), step(yd) * sum(x -> max(-x, 0), dens))
            m == "IRLS" && continue
            if m != "Market"  #discrete density b_i K_i / ((K_{i+1} - K_{i-1})/2) in log-moneyness, b = -(G z)_{2..m-1}, from the projected prices
                zm = Dict("L2" => z2, "L1" => z1, "L2 penalized" => zs, "L1 trend filtering" => zt)[m]
                b = (projectionConstraints(d.strikes, f)[1]*zm)[2:length(zm)-1]
                append!(out, DataFrame(Case=name, Method=m, Kind="discrete", X=y[2:end-1], Value=-b .* d.strikes[2:end-1] ./ ((d.strikes[3:end] .- d.strikes[1:end-2]) ./ 2)))
            end
            append!(out, DataFrame(Case=name, Method=m, Kind="move", X=y, Value=dv))
            append!(out, DataFrame(Case=name, Method=m, Kind="quote", X=y, Value=100v))
            append!(out, DataFrame(Case=name, Method=m, Kind="vol", X=collect(yy), Value=[100sqrt(max(spline(x), 0.0)) for x in yy]))
            append!(out, DataFrame(Case=name, Method=m, Kind="density", X=collect(yy), Value=[densityFromTotalVariance(k -> T * spline(k), x) for x in yy]))
        end
    end
    writetable("l1_l2_projection.csv", out)
    #smoothing penalty on the butterflies (Noise and arbitrage paragraph): AAPL 2y mid quotes and SPX500 1m
    df = readtable("aapl_180119_160212_am_prop_vol.txt")
    aapl = (tte=AAPL2Y_TTE, forward=AAPL2Y_FORWARD, strikes=Float64.(df.Strike), vols=Float64.(df.Vol), weights=ones(nrow(df)))
    for (name, d) in (("AAPL 2y", aapl), ("SPX500 1m", loadSmile("spx500_20180205_1m"))), λ in (0.0, SMOOTH_LAMBDA, 1e-4)
        T, f = d.tte, d.forward; y = log.(d.strikes ./ f)
        c, w = Collocation.weightedPrices(true, d.strikes, d.vols, d.weights, f, 1.0, T, vegaFloor=1e-8)
        v = [Black.impliedVolatility(true, x, f, k, T, 1.0) for (x, k) in zip(projectSmooth(d.strikes, c, w, f, λ), d.strikes)]
        spline = naturalCubicSpline(y, v .^ 2)
        @printf("smoothed projection %-9s λ=%g: RMSE change %.1f bp, spline density min %.2f\n", name, λ,
            1e4 * sqrt(sum(abs2, v .- d.vols) / length(v)), minimum(densityFromTotalVariance(k -> T * spline(k), x) for x in range(y[1], y[end], length=4000)))
    end
    #synthetic smile: SVI total variance at T = 1/12, 57 strikes, bid-ask spread in vol 80 bp at the money widening in the wings,
    #weights 1/spread, noise of a quarter of the spread, and stale quotes off by 3 spreads; 300 draws with arbitrage
    T, f = 1 / 12, 100.0
    ys = collect(-0.30:0.0075:0.12); K = f .* exp.(ys)
    volTrue = sqrt.((0.0015 .+ 0.04 .* (-0.7 .* (ys .- 0.01) .+ sqrt.((ys .- 0.01) .^ 2 .+ 0.06^2))) ./ T)
    spread = 0.008 .* (1 .+ 40 .* ys .^ 2)
    stale(rng, v, mult) = (i = rand(rng, 2:length(v)-1); v[i] += mult * spread[i] * rand(rng, (-1, 1)); v)
    for (label, gen) in (("noise", rng -> volTrue .+ spread ./ 4 .* randn(rng, length(ys))),
        ("stale quote, no noise", rng -> stale(rng, copy(volTrue), 1.0)),
        ("noise and stale quote 3 spreads", rng -> stale(rng, volTrue .+ spread ./ 4 .* randn(rng, length(ys)), 3.0)))
        rng = Random.Xoshiro(42); err = zeros(3, 2); count_ = 0
        for _ in 1:300
            v = gen(rng)
            c, w = Collocation.weightedPrices(true, K, v, 1 ./ spread, f, 1.0, T, vegaFloor=1e-8)
            G, h = projectionConstraints(K, f, ε=0.0)
            any(G * c .> h .+ 1e-14) || continue
            count_ += 1
            for (j, vj) in enumerate((v, [Black.impliedVolatility(true, x, f, k, T, 1.0) for (x, k) in zip(projectL2(K, c, w, f), K)],
                [Black.impliedVolatility(true, x, f, k, T, 1.0) for (x, k) in zip(projectL1(K, c, w, f), K)]))
                e = 1e4 .* (vj .- volTrue)
                err[j, :] .+= (sqrt(sum(abs2, e) / length(e)), maximum(abs, e))
            end
        end
        err ./= count_
        @printf("synthetic, %-32s (%d draws): error to the true vols RMSE/max bp: quotes %.1f/%.1f, L2 %.1f/%.1f, L1 %.1f/%.1f\n", label, count_, err'...)
    end
end

@figure "l1_l2_projection" begin
    df = readcsv("l1_l2_projection.csv")
    fig = bookFigure(size=(760, 375))
    styles = Dict("L2" => (PALETTE[1], :solid), "L1" => (PALETTE[2], :dash), "L2 penalized" => (PALETTE[4], :solid), "L1 trend filtering" => (PALETTE[3], :dash))
    for (c, (name, _, _)) in enumerate(L1L2_CASES)
        d = df[df.Case.==name, :]
        sel(m, k) = d[(d.Method.==m).&(d.Kind.==k), :]
        ax1 = bookAxis(fig[1, c], xlabel="", ylabel=c == 1 ? "Move (bp)" : "", title=name)
        hlines!(ax1, [0.0], color=:gray, linewidth=0.5)
        e = sel("L2", "move"); stem!(ax1, e.X, e.Value, color=PALETTE[1], stemcolor=PALETTE[1], markersize=4, label="L2")
        e = sel("L1", "move"); scatter!(ax1, e.X, e.Value, color=:transparent, strokecolor=PALETTE[2], strokewidth=1.2, markersize=7, label="L1")
        e = sel("L2 penalized", "move"); scatter!(ax1, e.X, e.Value, color=PALETTE[4], marker=:diamond, markersize=4, label="L2 penalized")
        e = sel("L1 trend filtering", "move"); scatter!(ax1, e.X, e.Value, color=PALETTE[3], marker=:utriangle, markersize=4, label="L1 trend filtering")
        #discrete density of the projected prices: no interpolation
        ax2 = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Density" : "", yscale=log10)
        for m in ("L2", "L1", "L2 penalized", "L1 trend filtering")
            col, ls = styles[m]
            e = sel(m, "discrete"); e.Value .= max.(e.Value, 1e-3)  #log scale: butterflies at the bound ε drawn at 1e-3
            scatterlines!(ax2, e.X, e.Value, color=col, linestyle=ls, linewidth=m == "L2 penalized" ? 1.6 : 1.0,
                marker=Dict("L2" => :circle, "L1" => :xcross, "L2 penalized" => :diamond, "L1 trend filtering" => :utriangle)[m], markersize=m == "L1" ? 6 : 4, label=m)
        end
        linkxaxes!(ax1, ax2)
    end
    mk = Dict("L2" => :circle, "L1" => :xcross, "L2 penalized" => :diamond, "L1 trend filtering" => :utriangle)
    names = ["L2", "L1", "L2 penalized", "L1 trend filtering"]
    Legend(fig[3, 1:2], [[LineElement(color=styles[m][1], linestyle=styles[m][2], linewidth=1.4), MarkerElement(marker=mk[m], color=styles[m][1], markersize=6)] for m in names],
        names, orientation=:horizontal, framevisible=false, patchsize=(22, 10), tellheight=true)
    fig
end

@figure "l1_l2_spline" begin
    df = readcsv("l1_l2_projection.csv")
    fig = bookFigure(size=(760, 375))
    styles = Dict("Market" => (:gray40, :dot), "L2" => (PALETTE[1], :solid), "L1" => (PALETTE[2], :dash), "L2 penalized" => (PALETTE[4], :solid), "L1 trend filtering" => (PALETTE[3], :dash))
    for (c, (name, _, (lo, hi))) in enumerate(L1L2_CASES)
        d = df[df.Case.==name, :]
        sel(m, k) = d[(d.Method.==m).&(d.Kind.==k), :]
        ax2 = bookAxis(fig[1, c], xlabel="", ylabel=c == 1 ? "Vol (%)" : "", title=name)
        ax3 = bookAxis(fig[2, c], xlabel="Forward log-moneyness", ylabel=c == 1 ? "Density" : "")
        for m in ("Market", "L2", "L1", "L2 penalized", "L1 trend filtering")
            col, ls = styles[m]
            e = sel(m, "vol"); lines!(ax2, e.X, e.Value, color=col, linestyle=ls, linewidth=m == "Market" ? 0.8 : 1.2, label=m)
            q = sel(m, "quote"); q = q[(q.X.>=lo).&(q.X.<=hi), :]
            m == "Market" ? scatter!(ax2, q.X, q.Value, color=:transparent, strokecolor=col, strokewidth=0.8, markersize=5) :
            scatter!(ax2, q.X, q.Value, color=col, marker=Dict("L2" => :circle, "L1" => :xcross, "L2 penalized" => :diamond, "L1 trend filtering" => :utriangle)[m], markersize=m == "L1" ? 6 : 4)
            #the spline density of the raw quotes is an order of magnitude larger (minimum -147 on SPX500 1m): not shown
            m == "Market" || (e = sel(m, "density"); lines!(ax3, e.X, e.Value, color=col, linestyle=ls, linewidth=m in ("L2 penalized", "L1 trend filtering") ? 1.8 : 1.2, label=m))
        end
        hlines!(ax3, [0.0], color=:gray, linewidth=0.5)
        xlims!(ax2, lo, hi); xlims!(ax3, lo, hi)
    end
    names = ["Market", "L2", "L1", "L2 penalized", "L1 trend filtering"]
    mk = Dict("Market" => :circle, "L2" => :circle, "L1" => :xcross, "L2 penalized" => :diamond, "L1 trend filtering" => :utriangle)
    Legend(fig[3, 1:2], [[LineElement(color=styles[m][1], linestyle=styles[m][2], linewidth=1.4),
        MarkerElement(marker=mk[m], color=m == "Market" ? :transparent : styles[m][1], strokecolor=styles[m][1], strokewidth=m == "Market" ? 0.8 : 0, markersize=6)] for m in names],
        names, orientation=:horizontal, framevisible=false, patchsize=(22, 10), tellheight=true)
    fig
end
