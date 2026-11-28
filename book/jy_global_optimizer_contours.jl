# Paired, low-node DE/PSO contour calibration checks on four representative surfaces.
# Same data, bounds, seeds, and evaluation budgets per contour. Market-fit errors are
# re-evaluated with scaled 512-node Lewis to avoid ranking each method by its own bias.
# Run: LD_LIBRARY_PATH=/tmp/libgsfix julia --project=book -t1 book/jy_global_optimizer_contours.jl

include(joinpath(@__DIR__, "jy_low_node_liquid_benchmark.jl"))

const GLOBAL_TEST_SURFACES = Dict(
    ("corpus", "2025-01-02", "raw") => nothing,
    ("corpus", "2025-02-13", "raw") => nothing,
    ("corpus", "2025-04-08", "raw") => nothing,
    ("quotes_proj", "20250409_nocut", "raw") => nothing,
)

function readDEQuoteSurfaces()
    return vcat(
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "corpus_quotes.csv"), "corpus", "date"),
        readQuoteSurfaces(joinpath(SANOS_COMPARE_DATA, "quotes_proj.csv"), "quotes_proj", "case"),
    )
end

function seededDE(make, options, seed; generations=100, population=10)
    problem = GlobalOptimization.Problem(5, rmseObjective(make, options, true), CAL_LOW_GLOBAL, CAL_HIGH_GLOBAL)
    optim = GlobalOptimization.makeDifferentialEvolutionOptimizer(GlobalOptimization.OptimizerParams(population), problem,
        MT19937(seed), GlobalOptimization.Best1Bin(0.9, 0.5))
    GlobalOptimization.optimize(optim, GlobalOptimization.TerminationCriteria(generations, 50, 1e-7, 1e-7))
    return copy(GlobalOptimization.minimizer(optim))
end

function runGlobalContourBenchmark()
    rows = readDEQuoteSurfaces()
    selected = filter(r -> haskey(GLOBAL_TEST_SURFACES, (r[1], r[2], r[3])), rows)
    seeds = (5489, 2025, 7411, 1731, 20261123)
    path = joinpath(@__DIR__, "jy_global_optimizer_contours_large.csv")
    open(path, "w") do io
        println(io, "source,case,variant,optimizer,seed,contour,n,noptions,nexpiries,seconds,eval_budget_approx,objective_n,rmse_iv_lewis512,v0,kappa,theta,sigma,rho")
        for nodes in (32, 64)
            contours = (("joshi", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=nodes, isScaled=true, contour=:joshi)),
                        ("lewis", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=nodes, isScaled=true, contour=:lewis)),
                        ("attari", (cf, t) -> JoshiYangCharFuncPricer(cf, t; n=nodes, isScaled=true, contour=:attari)))
            for (source, case, variant, options) in selected, (contour, make) in contours, seed in seeds
                objective = rmseObjective(make, options, true)
                objective([0.04, 1.0, 0.04, 0.7, -0.5])
                refmaker = LIQUID_REFERENCE
                for optimizer in ("DE", "PSO")
                    seconds = @elapsed x = if optimizer == "DE"
                        seededDE(make, options, seed)
                    else
                        calibratePSO(make, options, true; swarmSize=16, maxIterations=62,
                            tol=0.0, relTol=1e-10, rng=MT19937(seed))
                    end
                    lowObjective = objective(x)
                    refResiduals = calibrationResiduals!(zeros(length(options)), refmaker, x, options, true)
                    refRMSE = calibrationRMSE(refResiduals, options)
                    budget = 1000 # up to 100 generations × 10 (DE), or 63 × 16 (PSO)
                    println(io, join((source, case, variant, optimizer, seed, contour, nodes, length(options),
                        length(unique(o.τ for o in options)), seconds, budget, lowObjective, refRMSE, x...), ','))
                    println(stderr, "$case n=$nodes $optimizer $contour seed=$seed objective=$lowObjective ref=$refRMSE")
                end
            end
        end
    end
    println("wrote ", path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    runGlobalContourBenchmark()
end
