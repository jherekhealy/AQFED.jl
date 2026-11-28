# Joshi–Yang and Fourier pricer rebenchmark

Date: 2026-11-23. The original pricing rebenchmark used the current AQFED and local CharFuncPricing worktrees, including pre-existing direct put correction and optional adaptive JY node scaling. The subsequent contour/AD work extended those working-tree changes; results below distinguish the two benchmark stages.

## What changed after auditing the previous benchmark

The previous exploratory benchmark was outside the repository; its indexing and sampling issues are summarized here, and the replacement benchmark is maintained in this repository.

- Its all-option RMSE used `idx_all = 1:length(ref_prices)`. Since `ref_prices` is a 600×13 matrix, this indexed only the first 600 linear entries, not all 7,800 prices.
- The sample stride was 35 over a Cartesian product whose two fastest dimensions have lengths 7 and 5. That aliases those dimensions and does not give a representative sample.
- The old script timed one cold pass and did not warm each method or repeat the full run.

The replacement script uses a fixed random seed and 100 randomly selected parameter tuples for each maturity, warms each pricer on all strikes, then takes the median of three full single-threaded passes. It also reports Black-delta buckets and normalized errors. Run it with:

```sh
julia --project=book -t1 book/joshi_yang_rebenchmark.jl
```

The generated stdout is saved as `book/joshi_yang_rebenchmark.csv`.

## Andersen–Lake suite: 600 parameter sets, 7,800 puts

The suite uses the six maturities and parameter ranges in `book/ch09_charfunc_tables.jl`. Each sample has 13 put prices. The Black delta is computed from the full-control average variance; delta is a screening proxy, not Heston's model delta. Errors are against AL with 2,000 tanh-sinh nodes. FCC independently agrees with that reference to a maximum absolute price difference of about `5.2e-9` on this sample.

| Method | Time (s), 7,800 prices | RMSE, all prices | RMSE, 0.1–99.9% abs Black delta (4,902) | RMSE, 1–99% abs Black delta (4,505) |
|---|---:|---:|---:|---:|
| Andersen–Lake, n=200 | 0.175 | 3.96e-7 | 4.86e-7 | 4.99e-7 |
| COS, M=200, L=8 | 0.034 | 91.9 | 104.8 | 98.3 |
| COS, adaptive | 8.77 | 0.110 | 4.69e-4 | 3.90e-4 |
| JY, n=64, unscaled | 0.062 | 256.9 | 47.3 | 15.1 |
| JY, n=128, unscaled | 0.070 | 259.9 | 74.1 | 16.5 |
| JY, n=128, scaled | 0.072 | 260.0 | 74.1 | 16.5 |
| FCC, qTol=1e-9 | 0.052 | 8.58e-11 | 7.67e-11 | 7.94e-11 |

Errors are absolute price units. On this grid, normalized RMSE (absolute error divided by forward) for JY-128 is about 10% in both liquid-delta masks. These large global errors come from stressed parameter/strike combinations; they do not contradict the good local SPX calibration results below. They do show why a global optimizer or a poor starting point can be exposed to bad wing prices.

The adaptive scale did not improve this sample's aggregate JY-128 error and added about 2% to its runtime. For maturities 10 and 30 years, JY-128 normalized RMSE was about 18% and 14%, respectively. Fixed COS at M=200, L=8 also failed badly in the long-maturity/high-volatility corners; COS should not be described as a universal fallback without adaptive truncation or case checks.

Filtering AL to the same Black-delta masks reduces work, but less than the option count because pricer construction is still paid once per parameter set:

| AL-200 selection | Prices | Median time (s) | Prices/s |
|---|---:|---:|---:|
| All | 7,800 | 0.175 | 44,550 |
| 0.1–99.9% abs Black delta | 4,902 | 0.123 | 39,949 |
| 1–99% abs Black delta | 4,505 | 0.113 | 39,986 |

## Concrete SPX calibration rerun

The original calibration script and historical surfaces were available, so I reran the LM experiments unchanged. Prices were fitted in implied-volatility space; the reported RMSE is evaluated with AL-200. Results reproduce the prior conclusions for these two negative-correlation equity surfaces:

| Surface | Method | Parameters `(v0, κ, θ, σ, ρ)` | Vol RMSE | LM iterations | Time (s) |
|---|---|---|---:|---:|---:|
| SPX 1995 / Kahale | AL-200 | `(0.00947, 5.4422, 0.02317, 0.9324, -0.5839)` | 5.19893e-3 | 10 | 1.355 |
|  | COS-200, L=8 | `(0.00968, 5.3406, 0.02318, 0.9205, -0.5826)` | 5.20006e-3 | 24 | 0.428 |
|  | JY-64 | `(0.00947, 5.4429, 0.02317, 0.9326, -0.5839)` | 5.19893e-3 | 15 | 1.177 |
|  | JY-128, scaled | `(0.00947, 5.4422, 0.02317, 0.9324, -0.5839)` | 5.19893e-3 | 14 | 0.309 |
| SPX 2010 | AL-200 | `(0.07180, 1.4306, 0.08005, 0.5693, -0.3718)` | 5.03545e-3 | 10 | 0.234 |
|  | COS-200, L=8 | `(0.07180, 1.4306, 0.08005, 0.5693, -0.3718)` | 5.03545e-3 | 10 | 0.044 |
|  | JY-64 | `(0.07180, 1.4305, 0.08005, 0.5693, -0.3718)` | 5.03545e-3 | 10 | 0.081 |
|  | JY-128, scaled | `(0.07180, 1.4306, 0.08005, 0.5693, -0.3718)` | 5.03545e-3 | 10 | 0.089 |

These results support JY for local calibration on these equity surfaces. They do not establish robustness for global search, positive correlation, long expiries, or deep wings.

## Contour comparison: same 128-point Laguerre budget

I also compared three controlled Fourier integrals over `ρ ∈ [-0.9, 0.95]`, with `v0=θ=0.04`, `κ=0.5`, `σ=1`, `F=1`, and strikes `K/F=1, 1.5`:

- JY: CF sampled at `u-i`; Black control variance matched through the derivative at `-i`.
- Lewis: CF sampled at `u-i/2`; control matched in value at `-i/2` (the half moment).
- Attari-style: CF sampled on the real line; control matched through the derivative at zero.

All use 128 Gauss–Laguerre points and the same adaptive node scale. For `T=10`, after `κ-ρσ` crosses zero at `ρ=0.5`, JY control variance rises from 0.062 at `ρ=0.5` to 1.63 at `ρ=0.95`; its largest absolute error over the shown strikes reaches about `1.25e-3`. Lewis control variance remains below 0.071 and its maximum error is below `2.3e-10`; Attari's matched variance is 0.04 and its maximum error is below `1.5e-9`. For `T=1` and 3, all three were accurate across this sweep. This supports the alternative contours as a strong robustness option in this stress case, but not as a universal winner: JY's contour/control matching is effective in the regular regime, and different models can have different analytic strips and quadrature behavior.

The corresponding plot is included at [`book/figures/joshi_positive_rho.png`](figures/joshi_positive_rho.png). The maintained `JoshiYangCharFuncPricer` exposes `contour=:joshi`, `:lewis`, and `:attari`, with shared adaptive node scaling and contour-matched controls.

## Practical reading

- Withdraw the earlier claims that JY was globally best on the AL suite, that scaling had a large accuracy benefit, and that fixed COS was uniformly robust. The old summary's all-option statistic was misindexed, and its parameter sample was aliased.
- The re-run still supports JY for local LM calibration on SPX-like negative-correlation surfaces.
- For global optimization, poor starts, or positive-correlation/long-dated problems, use price safeguards and compare against AL, FCC, or a real-axis control-variate variant. The Lewis and Attari contours are now implemented; broader positive-correlation market calibration remains useful before choosing a universal default.

## Broader quote-surface contour calibration

To check whether the contour conclusion generalizes beyond two SPX examples, I ran the three scaled 128-node contours on the copied quote corpus at [`book/data/jy_contour_quotes`](data/jy_contour_quotes) and on the quote surfaces bundled with AQFED. It contains 151 dates in `corpus_quotes.csv` with `raw` and `surface` variants, plus 13 `quotes_proj.csv` cases with `raw`, `expiry`, and `surface` variants: 341 surface representations total. Each fit used the same Forde-style starting guess, implied-volatility residuals, bounds, and ForwardDiff Jacobian. Contours were warmed before the corpus sweep; each surface/contour was calibrated once. The quote-surface supplement uses one warm-up and three measured calibrations per contour/Jacobian pair and reports median time.

Across the 341 corpus surfaces, Joshi and Lewis have median/p90 calibration times of 0.195/0.261 s and 0.190/0.256 s, respectively; Attari is faster in this run at 0.131/0.180 s. Median iteration count is 12 for each. Median fitted-vol RMSE is 0.005717 for all three, and 321 of 341 surfaces have a maximum contour-to-contour RMSE spread below `1e-8` (325 are below `1e-6`). Thus there is no meaningful final-fit accuracy winner on the converged majority. These timings are specific to this CPU, Julia session, and implementation.

The tail cases matter: 17 of the 341 surface representations had at least one contour reach the 200-iteration limit. Across the 1,023 individual fits, 12 Joshi, 11 Lewis, and 17 Attari fits reached that cap. The CSV labels these `iteration_cap`; their terminal RMSE is not evidence that a contour's integral is inaccurate. Several are recent no-cut/poor-start cases, so optimizer restarts or shared-start comparisons are needed before ranking calibration robustness. The data are almost entirely SPX/equity quotes and therefore do not settle positive-correlation FX behavior.

Per-surface delta-bucket RMSE summaries also show little contour separation on the converged majority. Median bucket RMSE across surfaces for Joshi/Lewis/Attari is approximately 1.16%/1.16%/1.16% for absolute delta below 0.1% (175 surfaces contain such quotes), 1.18%/1.18%/1.18% for 0.1–1%, 0.786%/0.786%/0.786% for 1–10%, and 0.518%/0.518%/0.518% for 10–90%. These are calibration residuals, not pricing-error benchmarks against a high-precision reference; they check whether a contour systematically sacrifices a market-delta region. The rounded medians are nearly identical.

The AQFED quote-data supplement includes Kahale, several SPX dates, AAPL, TSLA, AUD/NZD, and Jaeckel cases (9 data sets × 3 contours × 2 Jacobians). On these small, varied samples, ForwardDiff typically reduces runtime compared with forward FD, but several are single-expiry/sparse calibration problems and the AUD/NZD sample has only five quotes for five parameters. Treat those as implementation/conditioning checks, not robust market-calibration evidence. The broader date corpus remains the stronger evidence for equity-surface calibration.

Reproducible artifacts:

- Corpus driver: [`book/jy_contour_corpus_benchmark.jl`](jy_contour_corpus_benchmark.jl)
- Corpus results: [`book/jy_contour_corpus_results.csv`](jy_contour_corpus_results.csv)
- AQFED quote-surface driver: [`book/joshi_yang_contour_surfaces.jl`](joshi_yang_contour_surfaces.jl)
- AQFED quote-surface results: [`book/jy_contour_quote_surfaces.csv`](jy_contour_quote_surfaces.csv)

**Updated conclusion:** retain Joshi as an efficient specialized contour in its regular regime, but the 341-surface calibration corpus gives no accuracy basis for preferring it over Lewis. Attari was fastest on this corpus but hit the iteration limit more often; those cases need restart-controlled follow-up before interpreting this as worse robustness. Lewis remains a sensible alternative for positive-correlation or long-maturity moment-growth concerns, supported by the analytic stress sweep, while the market corpus itself does not test that regime. No single contour is established as best overall.

## COS-256, fixed `L=8`, on the same calibration corpus

I calibrated COS-256 with fixed `L=8` on the same 341 quote representations. The paired run used the same Forde guess, bounds, implied-volatility objective, 200-iteration cap, and forward finite-difference Jacobian for both COS and scaled JY-128. This keeps calibration-path and timing comparisons paired; JY's existing ForwardDiff results provide a separate check on its most robust local-Jacobian outcome. COS uses its usual cumulant-based fixed interval and has no control variate here.

On the 302 dated corpus representations, median final market-vol RMSE was `0.0056798` for JY and `0.0056799` for COS—effectively the same at the aggregate level. JY had lower RMSE on 296/302; COS was lower on 6, usually by a very small amount. On the 39 projected cases, median RMSE was `0.00941347` for JY and `0.00941349` for COS; JY was lower on 28 and COS on 11. The COS wins are concentrated in difficult projected/no-cut cases and need the convergence caveats below. Considering all 341 cases, JY had lower RMSE on 324. Among the 323 cases where both methods stopped before the cap, COS was lower on 10 and JY on 313, with median COS/JY RMSE ratio `1.000021`.

COS was slower in this paired finite-difference run: median `0.308 s` versus `0.263 s` for JY (about 17% slower), with median 15 versus 12 LM iterations. COS reached the 200-iteration cap on 13 surfaces, compared with 11 for JY. Delta-bucket medians are nearly tied: for `|Δ|=0.1–1%`, JY/COS are `0.0118175/0.0118192`; for 1–5%, `0.0088192/0.0088215`; for 5–10%, `0.00702528/0.00702531`; for 10–25%, `0.00517086/0.00517078`; for 25–40%, `0.00509030/0.00509031`; and for 40–50%, `0.00603883/0.00603887`. These are per-surface median market-vol residuals.

Where the methods separate, the difficult cases dominate. On `corpus 2025-04-08` raw, the paired finite-difference run ended at `0.0182` JY versus `0.0364` COS, with both reaching the iteration cap. On `quotes_proj 20260331` raw, JY ended at `0.0122`, while COS reached the cap at `0.0465`. Conversely, COS sometimes returned a lower residual on projected no-cut cases, but those fits often hit the iteration cap and change materially with the JY Jacobian path. For example, the paired finite-difference JY fit on `quotes_proj 20250409_nocut` raw was a poor local result (`0.268` RMSE after 8 iterations); the existing ForwardDiff JY fit is `0.0420`. COS reached `0.0629` after hitting its cap. This is a calibration-path issue, not evidence that COS is more accurate there.

The plot shows the paired RMSEs across all 341 surfaces; points on the diagonal have equal fit RMSE. [`book/cos256_vs_jy_corpus.csv`](cos256_vs_jy_corpus.csv) has full per-surface results; the reproducible driver and plot script are [`book/cos256_vs_jy_corpus.jl`](cos256_vs_jy_corpus.jl) and [`book/plot_cos256_vs_jy_corpus.py`](plot_cos256_vs_jy_corpus.py), and the figure is [`book/figures/cos256_vs_jy_corpus.png`](figures/cos256_vs_jy_corpus.png).

**Conclusion:** COS-256, `L=8`, is not more accurate or faster overall on these calibration cases. It matches JY's aggregate fit quality on most surfaces, while JY is modestly faster and hits the iteration cap slightly less often. COS can land in a better or worse basin on individual difficult surfaces; the no-cut cases need stronger optimizer/restart and high-accuracy pricing controls before using them to rank the methods.

## Low-node check on liquid strikes

I also priced every quote on all 341 surfaces with scaled 32- and 64-node rules, using the same parameter vector for all contours: the scaled JY-128 fit saved in the corpus results. I retained absolute Black delta `>= 0.1%`, then separately computed errors for `>= 1%` and `>= 5%`. The reference is scaled 512-node Lewis; its own check against 256-node Lewis has median RMSE `1.3e-14` and is below `1e-6` on 334 of 341 surfaces. Seven hard cases have a less stable reference and are not used for the converged-surface summary. The errors below are model-price quadrature errors expressed as implied-volatility differences, not errors against market quotes.

For the 294 SPX corpus surfaces with a converged JY-128 fit and a stable high-node reference, the 32-node median/p90 error on all `|Δ| >= 0.1%` quotes is `4.89e-7 / 1.27e-6` for Joshi, `5.25e-7 / 1.40e-6` for Lewis, and `5.73e-7 / 1.54e-6` for Attari. At 64 nodes, all three are around `1e-11` median. Restricting to `|Δ| >= 1%`, the 32-node medians are `1.66e-7`, `1.31e-7`, and `1.06e-7`, respectively. These are immaterial differences in ordinary use; Joshi is not systematically worse, and there is no meaningful broad-corpus counterexample among the converged standard SPX fits.

There is one useful stress example in `quotes_proj 20250409_nocut`, expiry variant. With 32 nodes and `|Δ| >= 0.1%` (962 quotes, of which 31 are in the 0.1–1% bucket), RMSE against the Lewis-512 reference is 3.16 vol points for Joshi, 3.12 for Lewis, and 3.08 for Attari. The reference check is very tight (`1.7e-10`). On the more liquid `|Δ| >= 1%` subset (931 quotes), errors are `2.73e-5`, `2.12e-5`, and `4.31e-5`: Joshi is modestly worse than Lewis, but better than Attari. At 64 nodes, Joshi and Lewis fall to `2.88e-7` and `2.08e-7` on that subset; Attari is `5.46e-6`. This is a weak, contour-specific 32-node example rather than a blocker.

Treat that case cautiously: the saved 128-node calibration itself reached the 200-iteration cap, had a poor market-vol RMSE (`4.48%`), and pushed `σ` to its upper bound of 4. The larger total errors are concentrated in the lowest included delta bucket, where all three contours are poor. Thus it demonstrates that a 32-node JY approximation can lose slightly to Lewis on a difficult, liquid subset, but does not show a stable, well-calibrated market case where Joshi fails while Lewis/Attari succeed. At 64 nodes, the converged SPX corpus shows no practically significant contour separation.

The low-node driver and full per-surface output are [`book/jy_low_node_liquid_benchmark.jl`](jy_low_node_liquid_benchmark.jl) and [`book/jy_low_node_liquid_results.csv`](jy_low_node_liquid_results.csv). The driver also records the 256-versus-512 reference check and delta-bucket counts/RMSEs.

## Low-node accuracy at optimizer starting guesses

Because terminal fits can hide a poor contour at the optimizer's starting point, I repeated the same 32/64-node, common-parameter pricing comparison using the actual Forde-style initial guess for each of the 341 surfaces. Absolute delta filters and the 256-versus-512 Lewis reference check are unchanged. Of the 341 initial guesses, 332 have reference-check error below `1e-6`.

At 32 nodes, median total liquid-quote error is `6.98e-10` for Joshi, `1.73e-10` for Lewis, and `1.63e-10` for Attari. These differences are still tiny for most starts. However, the near-ATM region shows a repeatable Joshi advantage: on the 40–50% delta bucket, Joshi's median error is `2.19e-13` versus `2.28e-12` for Lewis and `2.94e-11` for Attari, and Joshi has lower error on all 332 stable surfaces. Across 25–40% delta, Joshi beats Attari on 300/332 surfaces. This directly answers the ATM question: on these actual starting guesses, Joshi is especially accurate near ATM at 32 nodes; there is no general evidence that all contours are poor there.

The most notable start-point difference is `corpus 2025-04-08`, with starting `ρ=-0.756` and `σ=2.098`. On its liquid quotes, 32-node implied-vol pricing error versus Lewis-512 is `9.3e-8` for Joshi, `2.2e-7` for Lewis, and `8.3e-4` for Attari; the Attari error remains about `8.5e-4` for delta `>=5%`, including near-ATM strikes. Similar Attari errors appear on 2025-04-04 and 2025-04-07 at starting vol-of-vol 1.58 and 1.78. The subsequent JY-128 LM fits for these dates hit the iteration cap and moved σ close to its upper bound of 4. So these are genuine optimizer entry points in the corpus, but also difficult high-vol-of-vol calibrations; they suggest Attari's real-axis variant can be a poor low-node choice during calibration even when the end-of-fit market benchmark alone obscures it. At 64 nodes the Attari errors shrink substantially but remain around `3.6e-4` on 2025-04-08, while Joshi and Lewis are below `1e-8`.

This run compares the actual starting points and fitted endpoints; it does not yet record every intermediate LM iterate. The full starting-guess results are [`book/jy_initial_guess_liquid_results.csv`](jy_initial_guess_liquid_results.csv), produced by [`book/jy_initial_guess_liquid_benchmark.jl`](jy_initial_guess_liquid_benchmark.jl).

## Differential evolution and particle swarm

I expanded the global-optimizer comparison to four full surfaces: regular SPX dates 2025-01-02 and 2025-02-13, high-vol-of-vol SPX 2025-04-08, and the difficult `quotes_proj 20250409_nocut` case. All three contours were run at 32 and 64 nodes with five matched seeds. DE used a population of 10 for up to 100 generations; PSO used 16 particles for up to 62 iterations. This is about 1,000 objective evaluations per run, with PSO allowed to stop early on stagnation. The 240 candidates were scored again with scaled Lewis-512.

On the three regular/high-vol SPX surfaces, no contour consistently improved global-search results. For example, on 2025-01-02 at 32 nodes, DE median market-vol RMSE across seeds was 0.00623 Joshi, 0.00617 Lewis, and 0.00617 Attari; at 64 nodes it was 0.00625, 0.00626, and 0.00626. On 2025-04-08, 32-node DE results were essentially tied at 0.0178303 across contours, and 64-node results were also tied to the shown precision. PSO results were similarly close on these surfaces. Seed variation remained comparable to or larger than contour variation. Attari's large error at the April 8 Forde starting guess disappeared after the global search moved away from that point, which shows why start-point pricing behavior and optimizer outcomes need separate checks.

The no-cut case is a warning about low-node global calibration rather than a clean contour ranking. Optimizers pushed σ close to 4. On these candidates, 32-node objective RMSE was typically around 0.025–0.032 while 512-node Lewis validation was around 0.041–0.049; at 64 nodes the gap remained about 0.01. A separate 256-versus-512 Lewis check had median difference around `1e-5`, but individual candidates reached `1.5e-3`. The low-node rules are therefore materially biased in this corner, and the high-node validation is not uniformly converged either. I exclude this case from claims about which contour helps DE/PSO.

**Conclusion:** with roughly 1,000 evaluations, DE and PSO did not show a systematic convergence advantage for Joshi, Lewis, or Attari on regular equity surfaces. Contour-specific low-node bias can distort the objective in extreme no-cut/high-σ cases; use a higher-accuracy confirmation objective there. Reproducible driver: [`book/jy_global_optimizer_contours.jl`](jy_global_optimizer_contours.jl). Full 240-run results: [`book/jy_global_optimizer_contours_large.csv`](jy_global_optimizer_contours_large.csv). The 256/512 validation for no-cut candidates is [`book/jy_global_refcheck.csv`](jy_global_refcheck.csv), generated by [`book/jy_global_refcheck.jl`](jy_global_refcheck.jl).

### Do DE/PSO endpoints make better LM starts with a particular contour?

For each of the three corpus surfaces other than the unstable no-cut case, I selected each optimizer/contour/node combination's best of five seeds by its own low-node objective. This gives 36 starts. I polished all of them using the same scaled 128-node Lewis LM with ForwardDiff, then evaluated the result using Lewis-512. Every polish converged without hitting the 200-iteration cap. On the regular dates, all starts reproduced the prior LM minima (`0.0061229195` for 2025-01-02 and `0.0057659724` for 2025-02-13), with contour/start differences below `3e-12`. On 2025-04-08, all starts converged in 6–9 LM iterations to within `1.3e-7` RMSE of one another, around `0.0178302`, versus the earlier Forde-started contour LM runs that hit the cap near `0.0396` RMSE. The global result is useful as an LM start on that hard surface, but the contour used by DE/PSO did not materially determine the polished minimum.

This is a best-seed-per-setting polish check, not a second independent optimizer run. The no-cut case was excluded because low-node objectives and the 256/512 reference disagree materially there. Results are [`book/jy_global_lm_polish.csv`](jy_global_lm_polish.csv), produced by [`book/jy_global_lm_polish.jl`](jy_global_lm_polish.jl).

## Calibration Jacobians: ForwardDiff versus forward finite differences

I added a price-level ForwardDiff Jacobian path to the book LM helper (`jacobian=:forwarddiff`) and the production fixed/direct Heston calibration functions (`autodiff=:forwarddiff`). The Jacobian is differentiated through each pricer's price calculation. For implied-volatility residuals, it uses the implicit Black relation `dIV/dp = (dPrice/dp) / BlackVega`, avoiding differentiation through the implied-volatility root solver. The existing forward finite-difference path remains available.

The table below uses the same 99 SPX-1995 options and 126 SPX-2010 options, same smart starting guess, and scaled 128-point JY contours or FCC. Each calibration was warmed once; times are medians of three further complete LM runs, including pricer construction. RMSE is the final weighted market implied-volatility RMSE. Parameters are `(v0, κ, θ, σ, ρ)`.

| Surface | Pricer | Jacobian | Time (s) | LM iterations | Vol RMSE |
|---|---|---|---:|---:|---:|
| SPX 1995 | JY Joshi | Forward FD | 0.0858 | 14 | 5.19893128e-3 |
|  | JY Joshi | ForwardDiff | 0.0451 | 10 | 5.19893127e-3 |
|  | JY Lewis | Forward FD | 0.0842 | 15 | 5.19893174e-3 |
|  | JY Lewis | ForwardDiff | 0.0436 | 10 | 5.19893127e-3 |
|  | JY Attari | Forward FD | 0.0802 | 14 | 5.19893130e-3 |
|  | JY Attari | ForwardDiff | 0.0384 | 10 | 5.19893127e-3 |
|  | FCC | Forward FD | 0.0994 | 23 | 5.19893293e-3 |
|  | FCC | ForwardDiff | 0.0280 | 10 | 5.19893127e-3 |
| SPX 2010 | JY Joshi | Forward FD | 0.0891 | 10 | 5.03545191e-3 |
|  | JY Joshi | ForwardDiff | 0.0522 | 10 | 5.03545191e-3 |
|  | JY Lewis | Forward FD | 0.0939 | 15 | 5.03545192e-3 |
|  | JY Lewis | ForwardDiff | 0.0515 | 10 | 5.03545191e-3 |
|  | JY Attari | Forward FD | 0.0862 | 10 | 5.03545191e-3 |
|  | JY Attari | ForwardDiff | 0.0438 | 10 | 5.03545191e-3 |
|  | FCC | Forward FD | 0.0631 | 18 | 5.03545196e-3 |
|  | FCC | ForwardDiff | 0.0305 | 10 | 5.03545191e-3 |

ForwardDiff reduced warmed calibration time by about 1.6–3.6× on these cases and brought the methods to the same fit within the reported precision. Forward FD sometimes needed more iterations, most notably for FCC on SPX 1995. The final parameters also agree closely; the largest difference in these runs is for FCC on SPX 1995, where forward FD gives `κ=5.44736` versus `5.44216` with ForwardDiff, while both fits have essentially identical market RMSE. This is evidence for a faster and more stable local Jacobian on these smooth calibration cases, not a claim that ForwardDiff makes the objective globally smoother.

The exact repeatable output is in `book/joshi_yang_autodiff_calibration.csv`; the benchmark driver is `book/joshi_yang_autodiff_calibration.jl`.

### Contour conclusion

There is a practical reason to retain Joshi's original contour: it can converge especially quickly with a small Laguerre budget in its regular regime. In the paper's long-dated negative-correlation example, n=10 JY was more accurate than Lewis around ATM, while Lewis was better on the far-OTM put; by n=64, JY errors were around `1e-9`, versus roughly `1e-6` for Lewis, and Attari was less accurate still. The adaptive scale equals 1 at that long maturity, so this comparison is about contour/control matching, not scaling.

That advantage is conditional. When `κ - ρσ < 0` at long maturities, the JY share-measure control can become enormous and the JY integral loses accuracy, while Lewis and Attari remained accurate in the `T=10`, `ρ`-sweep stress case. On the two negative-correlation SPX surfaces, all three 128-point contours gave the same calibration quality; Lewis and Attari were somewhat faster in these particular runs, with no meaningful fit improvement. Thus JY is a good specialized choice for low-node accuracy in its regular regime, but there is no reason to make it the only contour. For a general-purpose Heston pricer, selectable contours are useful; Lewis is a sensible robust alternative when moment growth is a concern. The two equity calibrations do not establish a universal ranking for FX or positive-correlation markets.
