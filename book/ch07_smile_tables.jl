# Chapter 7, comparison on single smiles (tbl:arbfree_interp_exact and tbl:arbfree_interp_approx): the methods of the
# chapter, with the settings recommended in the text, on three arbitrage-free smiles (the two cases of Jäckel and the
# five AUD/NZD quotes, fitted as exactly as possible) and on three raw smiles (SPX500 1m, TSLA 1m, AAPL 4d, least
# squares). Weighted root mean square error in implied volatility (weights of the quotes, normalized by their sum of
# squares, as tbl:fengler_prior) in basis points, and the median of three calibration times in milliseconds. SANOS is
# computed by sanos_julia (examples/book_sanos_p0.jl smiles -> book_sanos_smiles.csv, model vol at the quotes).

using AQFED, AQFED.VolatilityModels, AQFED.Black, AQFED.Collocation, AQFED.PDDE, Printf, Random, Statistics
isdefined(@__MODULE__, :quadraticLVGModel) || include(joinpath(@__DIR__, "smile_methods.jl"))
isdefined(@__MODULE__, :fenglerProjection) || include(joinpath(@__DIR__, "ch07_fengler.jl"))

const SMILE_TABLE_EXACT = ["jaeckel_case_i", "jaeckel_case_ii", "audnzd_20140702_1w"]
const SMILE_TABLE_RAW = ["spx500_20180205_1m", "tsla_20180615_1m", "aapl_20131028_4d"]
const SMILE_TABLE_METHODS = ["SVI", "xSSVI", "Schaback", "Fengler on a multiquadric", "Lognormal kernels (CSA)", "Quintic collocation",
    "Exponential spline collocation", "Quadratic LVG", "B-spline Andreasen-Huge", "CVI", "SANOS"]
const SANOS_SMILES = expanduser("~/mypapers/sanos_practice/compare/data/book_sanos_smiles.csv")

"""implied volatility at the strike k of a smile given by its option price price(isCall, k), from the out-of-the-money
option (puts priced as puts: the parity of a deep in-the-money call loses all the digits of a tiny put)"""
function smileTableVol(d, price, k)
    isCall = k >= d.forward
    p = price(isCall, k)
    try
        return Black.impliedVolatility(isCall, max(p, 1e-300), d.forward, k, d.tte, 1.0)
    catch
        return NaN
    end
end

"""vol(k) of the polynomial collocation of degree `deg` (sec:calibrating_to_market): isotonic sum of squares, two starts for
the cubic (LeFloch-Oosterlee guess, Bachelier), degree continuation, analytic Jacobian"""
function polyCollocationVol(d, prices, wv, deg; minSlope=1e-6)
    g, _, _ = Collocation.fitPolynomialCollocationSlice(d.strikes, prices, wv, d.forward; deg=deg, minSlope=minSlope)
    s = Collocation.PolynomialCollocationSurface([d.tte], [d.forward], [g])
    k -> smileTableVol(d, (c, x) -> Collocation.priceEuropean(s, c, x, 1), k)
end

## Table tbl:collo_rmse: SVI and the polynomial collocation of degrees 3 to 11 on the SPX500 1m smile of 5 February 2018
## (mixture of 6 lognormals from mixture_comparison_summary.csv, B6)
@compute "collo_rmse" begin
    d = loadSmile("spx500_20180205_1m")
    prices, wv = Collocation.weightedPrices(true, d.strikes, d.vols, d.weights, d.forward, 1.0, d.tte, vegaFloor=1e-8)
    out = DataFrame(Model=String[], Parameters=Int[], RMSE=Float64[], Time_ms=Float64[])
    svi = smileTableBuilders(d, false)["SVI"]
    push!(out, ("SVI", 5, smileTableRow(d, svi()), 1e3 * median([@elapsed(svi()) for _ in 1:5])))
    for deg in (3, 5, 7, 9, 11)
        f = () -> polyCollocationVol(d, prices, wv, deg)
        push!(out, ("Degree $deg", deg, smileTableRow(d, f()), 1e3 * median([@elapsed(f()) for _ in 1:5])))
    end
    foreach(println, eachrow(out))
    writetable("collo_rmse.csv", out)
end

"""vol(k) of each method on the smile d, `exact`: the settings to fit as exactly as possible (all the quotes as knots),
otherwise the least-squares settings of the text"""
function smileTableBuilders(d, exact)
    y = logmoneyness(d)
    prices, wv = Collocation.weightedPrices(true, d.strikes, d.vols, d.weights, d.forward, 1.0, d.tte, vegaFloor=1e-8)
    wn = d.weights ./ mean(d.weights)
    sliceVol(v) = k -> sqrt(max(v(log(k / d.forward)), 0.0))
    b = Dict{String,Function}()
    b["SVI"] = () -> begin
        Random.seed!(1)
        s, _ = VolatilityModels.calibrateSVISection(d.tte, d.forward, y, d.vols, wn)
        k -> sqrt(AQFED.TermStructure.varianceByLogmoneyness(s, log(k / d.forward)))
    end
    b["xSSVI"] = () -> begin
        s = VolatilityModels.calibrateXSSVISection(d.tte, d.forward, y, d.vols, wn .^ 2)
        k -> sqrt(AQFED.TermStructure.varianceByLogmoneyness(s, log(k / d.forward)))
    end
    b["Schaback"] = () -> begin
        upper = 2d.strikes[end]
        cs = if exact
            schabackExact(d, d.strikes, prices, upper=upper)
        else
            strikesf, pricesf = Collocation.filterConvexPrices(d.strikes, prices, wv, d.forward, tol=1e-6)
            schaback8Knots(d, strikesf, pricesf, upper=upper)
        end
        k -> smileTableVol(d, (c, x) -> c ? cs(x) : cs(x) - (d.forward - x), k)
    end
    b["Fengler on a multiquadric"] = () -> begin
        mq = fenglerPrior(d, y)
        w = z -> VolatilityModels.totalVarianceDerivatives(mq, z, d.tte)[1]
        sp = fenglerProjection(w, d.tte, y[1], y[end])
        k -> fenglerVol(sp, log(k / d.forward), d.tte)
    end
    b["Lognormal kernels (CSA)"] = () -> begin
        kn = first(VolatilityModels.calibrateLognormalMixtureGrid(d.tte, d.forward, d.strikes, prices, wv,
            adaptive=true, overlap=4 / 3, smoothing=exact ? 0.0 : :auto))
        k -> smileTableVol(d, (c, x) -> priceEuropean(kn, c, x), k)
    end
    b["Quintic collocation"] = () -> polyCollocationVol(d, prices, wv, 5)
    b["Exponential spline collocation"] = () -> begin
        #one expiry of the log-spline surface (sec:exp_quad_spline_collo), floor 0.2σ√T, monotone tails: raw quotes 10, 17, 31
        #knots, log-slope penalty 1e-6; exact one more refinement (59 knots) and 1e-9 (no penalty stalls: 74 bp on Jäckel I)
        surf, _, _ = VolatilityModels.calibrateLogSplineSurface([d.tte], [d.forward], [d.strikes], [d.vols];
            λ=exact ? 1e-9 : 1e-6, refinements=exact ? 3 : 2)
        k -> smileTableVol(d, (c, x) -> VolatilityModels.priceEuropean(surf, c, x, 1), k)
    end
    b["Quadratic LVG"] = () -> begin
        l = PDDE.calibrateQuadraticLVG(d.tte, d.forward, d.strikes, prices, wv; model=PDDE.Quadratic(), location=exact ? "Mid-XX" : "Equidistributed",
            size=exact ? 0 : 10, L=d.strikes[1] / 2, U=d.strikes[end] * 2)
        k -> smileTableVol(d, (c, x) -> PDDE.priceEuropean(l, c, x), k)
    end
    b["B-spline Andreasen-Huge"] = () -> begin
        x = d.strikes ./ d.forward
        c = [Black.blackScholesFormula(true, xi, 1.0, v^2 * d.tte, 1.0, 1.0) for (xi, v) in zip(x, d.vols)]
        s = PDDE.calibrateBSplineAHSurface([d.tte], [1.0], [x], [c], [wn]; useVol=true, grid=:uniform, gridSize=1601, priceMap=:kernel,
            smoothWings=true, knotExtension=0.1, (exact ? (location="Mid-XX",) : (size=12,))...)
        k -> sqrt(PDDE.varianceByLogmoneyness(s, log(k / d.forward), d.tte))
    end
    b["CVI"] = () -> begin
        sl = VolatilityModels.calibrateConvexVolatilitySurface([d.tte], [1.0], [y], [d.vols], [(exact ? 1e-4 : 0.005) ./ wn]; basis=:cvi, n=15,
            λ=0.01)[1].slices[1]
        sliceVol(z -> VolatilityModels.varianceByLogmoneyness(VolatilityModels.CVISurface([sl]), z, d.tte))
    end
    return b
end

function smileTableRow(d, vol)
    e = [1e4 * (vol(k) - v) for (k, v) in zip(d.strikes, d.vols)]
    ok = isfinite.(e)
    count(ok) < length(e) && return NaN
    return sqrt(sum(abs2, d.weights .* e) / sum(abs2, d.weights))
end

@compute "smile_tables" begin
    out = DataFrame(Data=String[], Table=String[], Method=String[], RMSE=Float64[], Time_ms=Float64[])
    sanos = isfile(SANOS_SMILES) ? CSV.read(SANOS_SMILES, DataFrame) : nothing
    for (table, names) in (("exact", SMILE_TABLE_EXACT), ("raw", SMILE_TABLE_RAW)), name in names
        d = loadSmile(name)
        builders = smileTableBuilders(d, table == "exact")
        for method in SMILE_TABLE_METHODS
            rmse, t = NaN, NaN
            if method == "SANOS"
                if sanos !== nothing
                    s = sanos[sanos.name.==name, :]
                    mv = Dict(zip(s.strike, s.model_vol))
                    rmse = smileTableRow(d, k -> get(mv, k, NaN)); t = 1e3s.time_s[1]
                end
            else
                try
                    vol = builders[method]()
                    rmse = smileTableRow(d, vol)
                    t = 1e3 * median([@elapsed(builders[method]()) for _ in 1:3])
                catch err
                    @warn "$method on $name" exception = err
                end
            end
            push!(out, (name, table, method, rmse, t))
            @printf("%-20s %-28s %9.2f bp %9.2f ms\n", name, method, rmse, t)
        end
    end
    writetable("smile_tables.csv", out)
end

## Exponential spline collocation on the AAPL options 4 days before the earnings of 28 October 2013 (bimodal density),
## against CVI: implied volatility and density of the log-moneyness (second difference of the Black price of the model vol)
@compute "aapl_4d_expspline" begin
    d = loadSmile("aapl_20131028_4d")
    b = smileTableBuilders(d, false)
    out = DataFrame(Method=String[], Kind=String[], Y=Float64[], Value=Float64[])
    append!(out, DataFrame(Method="Market", Kind="vol", Y=log.(d.strikes ./ d.forward), Value=100 .* d.vols))
    span = log(d.strikes[end] / d.strikes[1])
    yy = range(log(d.strikes[1] / d.forward) - 0.1span, log(d.strikes[end] / d.forward) + 0.1span, length=401)
    for λ in (1e-6, 1e-5) #exponential spline, 31 knots: analytic density φ(z)/s(z)
        surf, _, _ = VolatilityModels.calibrateLogSplineSurface([d.tte], [d.forward], [d.strikes], [d.vols]; λ=λ)
        m = @sprintf("Exponential spline, λ = %.0e", λ)
        for y in yy
            k = exp(y)
            push!(out, (m, "vol", y, 100smileTableVol(d, (c, x) -> VolatilityModels.priceEuropean(surf, c, x, 1), d.forward * k)))
            push!(out, (m, "density", y, k * Collocation.LogSplineModel.density(surf.slices[1], k)))
        end
    end
    vol = b["CVI"]() #CVI: density by the second difference of the Black price
    call(k) = Black.blackScholesFormula(true, k, d.forward, vol(k)^2 * d.tte, 1.0, 1.0)
    for y in yy
        k = d.forward * exp(y); h = 1e-3 * k
        push!(out, ("CVI", "vol", y, 100vol(k)))
        push!(out, ("CVI", "density", y, k * (call(k + h) - 2call(k) + call(k - h)) / h^2))
    end
    writetable("aapl_4d_expspline.csv", out)
end

@figure "aapl_4d_expspline" begin
    df = readcsv("aapl_4d_expspline.csv")
    fig = bookFigure(size=(760, 300))
    ax = bookAxis(fig[1, 1], xlabel="Forward log-moneyness", ylabel="Implied volatility in %")
    q = df[df.Method.=="Market", :]
    referenceScatter!(ax, q.Y, q.Value, label="Market")
    ax2 = bookAxis(fig[1, 2], xlabel="Forward log-moneyness", ylabel="Probability density")
    for (i, m) in enumerate(("Exponential spline, λ = 1e-06", "Exponential spline, λ = 1e-05", "CVI"))
        e = df[(df.Method.==m).&(df.Kind.=="vol"), :]
        lines!(ax, e.Y, e.Value, color=PALETTE[i], label=replace(m, "1e-06" => "10⁻⁶", "1e-05" => "10⁻⁵"))
        e = df[(df.Method.==m).&(df.Kind.=="density"), :]
        lines!(ax2, e.Y, e.Value, color=PALETTE[i])
    end
    axislegend(ax, position=:ct)
    fig
end

