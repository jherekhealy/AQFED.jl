# Payoff language: scripts behind the paper's measurements

The payoff language is in the library: `AQFED.PathLib` (rules on one path),
`src/payoff/`. Reverse mode is the Enzyme package extension `ext/AQFEDEnzymeExt.jl`. Its tests are in `test/payoff_*_test.jl`.

These scripts reproduce the timings and studies of the note in `mypapers/payoff_dsl`. Run them from this folder,
in its own environment (it adds Enzyme, which is only a weak dependency of AQFED):

    julia --project=. -t 14 book_bench.jl

| Script | Paper |
|---|---|
| `book_bench.jl` | multithreading: the parallel designs of a book (dynamic, two-level). The static, pipeline and store designs of the paper's table are in git history up to 7683659 |
| `thread_balance.jl` | multithreading: per-worker finish times and block counts of the self-scheduled pricer |
| `ad_book.jl` | AD per block: book gradients, ForwardDiff against Enzyme, block sizes |
| `bermudan_bench.jl` | parallel Bermudan timings |
| `scheme_ad_check.jl` | pathwise AD per variance scheme with Feller violated (Table `tab:lrbias`) |
| `dvss2_lr_proto.jl` | likelihood ratio weight of DVSS2X, standalone (Table `tab:lrfix`) |

`setup.jl` brings the library names into `Main` for these scripts. The earlier prototypes, checks and benchmarks
(first-generation DSL, streaming pricer, migration checks) are in git history up to commit 7fe99d8, and the
broadcast grammar `AQFED.PayoffLib` with its comparison benchmarks (`aad_measure.jl`, `aad_doubleheston.jl`) up to 9b4b7c5.
