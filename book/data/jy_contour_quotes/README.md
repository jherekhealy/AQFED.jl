# Quote data for the JY contour benchmarks

These CSV snapshots are the market-quote inputs used by the contour calibration and low-node pricing benchmarks in this repository. They are stored here so the benchmark scripts do not read quote data from another checkout or from a home-directory path.

| File | Contents | SHA-256 |
|---|---|---|
| `corpus_quotes.csv` | 151 dated SPX surfaces, each with `raw` and `surface` quote variants | `02ed2a74c5e709a155a8994fcf914592a11f972b687a870142c966e4ed9b5d19` |
| `corpus_quotes_dec2025.csv` | the 12 SPX surfaces of 11 to 31 December 2025, same filters and variants, for out-of-sample tests | `9a997c206420d6823e062c338c3f5a9e2cf3667686b2727aa80f71531633deea` |
| `quotes_proj.csv` | 13 projected SPX quote cases, with `raw`, `expiry`, and `surface` variants | `c3a4a3480d2e4e00abc699bf98f87079dc812bf636b2930ad1be85780cb708e2` |

The columns are `date` or `case`, `variant`, `j`, `tte`, `y`, and `iv`; `y` is log-moneyness and `iv` is implied volatility. The projection variants are alternative quote snapshots, not additional independent market dates. These files preserve the exact inputs used for the reported benchmark runs.

`corpus_quotes.csv` holds January to August 2025 and is not extended, so that the reported runs stay reproducible. Both files
are exported from the SANOS corpus (`sanos_k/SanosSurfaces/test/reference/spx_corpus_2025.csv`) by
`mypapers/sanos_practice/compare/scripts/export_corpus_quotes.jl` and `export_corpus_quotes_dec2025.jl`.
