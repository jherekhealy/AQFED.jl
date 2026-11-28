## Robustness of the global minimizers on the Heston calibration (book chapter 11, Table tbl:heston_global_failures).
## Twelve problems: SPX500 options of 1995 or 2010, volatility or price error measure, and three selections of the quotes
## (all, normalized price above 1e-6, or expiries up to one year and |ln K/F| <= 0.2). Each minimizer runs with 20 seeds.
## A failure is a minimum at a distance larger than 0.1 from the best one in (v0, θ, σ, ρ), κ being poorly determined.
## The objective uses the Gauss-Laguerre rule on the Lewis contour with n=128, accurate on these problems.

using Base.Threads

const GLOBAL_GL128 = CAL_GL128
const GLOBAL_SEEDS = 20

function globalProblems()
    problems = NamedTuple[]
    for (name, file, r, q) in (("1995", "spx500_1995.csv", 0.06, 0.0262), ("2010", "spx500_2010.csv", 0.02, 0.01))
        data = loadCalibrationSurface(file)
        for useVol in (true, false)
            all = calibrationOptions(data, r, q; useVol=useVol, minRelPrice=0.0)
            filtered = calibrationOptions(data, r, q; useVol=useVol, minRelPrice=1e-6)
            short = [o for o in filtered if o.τ <= 1.0 && abs(log(o.strike / o.forward)) <= 0.2]
            for (selection, list) in (("all", all), ("price>1e-6", filtered), ("T<=1, |y|<=0.2", short))
                push!(problems, (data=name, measure=useVol ? "vol" : "price", selection=selection, list=list, useVol=useVol))
            end
        end
    end
    return problems
end

const GLOBAL_MINIMIZERS = vcat(
    ["DE" => (make, list, useVol, seed) -> calibrateDE(make, list, useVol; seed=seed),
        "SA" => (make, list, useVol, seed) -> calibrateSA(make, list, useVol; seed=seed)],
    [("PSO S=$S $(topology) $(boundary)" => (make, list, useVol, seed) -> calibratePSO(make, list, useVol; swarmSize=S, c=(S == 16 ? 2.1 : 2.2),
        maxIterations=(S == 16 ? 200 : 100), rng=MT19937(seed), boundary=boundary, topology=topology))
     for S in (16, 50) for topology in (:vonNeumann, :global) for boundary in (:nearestExcluded, :nearest, :infinity, :reflect)])

@compute "heston_global_robustness" begin
    problems = globalProblems()
    rows = NamedTuple[]
    lk = ReentrantLock()
    for (ip, pb) in enumerate(problems)
        objective = rmseObjective(GLOBAL_GL128, pb.list, pb.useVol)
        objective([0.07, 1.4, 0.08, 0.57, -0.37])
        jobs = [(m, f, seed) for (m, f) in GLOBAL_MINIMIZERS for seed in CAL_SEED .+ (0:GLOBAL_SEEDS-1)]
        results = Vector{Any}(undef, length(jobs))
        @threads for k in eachindex(jobs)
            m, f, seed = jobs[k]
            t = @elapsed x = f(GLOBAL_GL128, pb.list, pb.useVol, seed)
            results[k] = (m, seed, x, rmseObjective(GLOBAL_GL128, pb.list, pb.useVol)(x), t)
        end
        #the best minimum: the best run, polished by Levenberg-Marquardt
        _, _, xb, _, _ = results[argmin([r[4] for r in results])]
        xr = calibrateLM(GLOBAL_GL128, pb.list, (v0=xb[1], κ=xb[2], θ=xb[3], σ=xb[4], ρ=xb[5]), pb.useVol)
        fr = objective(xr)
        if fr > minimum(r[4] for r in results)
            xr, fr = xb, minimum(r[4] for r in results)
        end
        for (m, seed, x, f, t) in results
            distance = norm((x.-xr)[[1, 3, 4, 5]])
            push!(rows, (Data=pb.data, Measure=pb.measure, Selection=pb.selection, Minimizer=m, Seed=seed, RMSE=f, BestRMSE=fr,
                Distance=distance, TimeSeconds=t, v0=x[1], kappa=x[2], theta=x[3], sigma=x[4], rho=x[5]))
        end
        @info "global robustness" ip pb.data pb.measure pb.selection fr xr
        writetable("heston_global_robustness.csv", DataFrame(rows))
    end
end
