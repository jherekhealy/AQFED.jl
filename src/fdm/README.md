# Finite Difference Methods

Finite difference solvers for one-dimensional and multi-state option problems.

## Time stepping (`solver.jl`)
- `priceTRBDF2` solves the backward problem with time-stepping schemes `TRBDF2`, `CrankNicolson`, `BDF1` and `Rannacher` (the latter damps the first steps of Crank-Nicolson).
- Boundary conditions via `Down` and `Up`; `DividendPolicy`, `NoCalibration` and `ForwardCalibration` control dividend handling and grid calibration.

## Explicit and stabilised explicit schemes
- `priceRKL2`, `priceRKG2`, `priceRKC2`: Runge-Kutta-Legendre, Gegenbauer and Chebyshev super-time-stepping, for stiff diffusion problems with large stable steps.
- `priceExplicitEuler`: baseline explicit scheme.

## Scripted products
A product is written once, in the payoff language of the Monte Carlo pricers (`PathLib`), and priced backward by `PathPDE.priceBackward` under `ConstantBlackModel`, `TSBlackModel`, `LocalVolatilityModel` or `HestonModel`:

```julia
using AQFED, AQFED.PathPDE, AQFED.TermStructure
using AQFED.PathLib: Product, on, touch, set, pay, terminate, above

accumulator = Product(state=(Q=0.0,), rules=[
    on((1:52) ./ 52) do st, m
        out = above(m, m.S, 110.0)
        Q = st.Q + 1 + above(m, m.S, 100.0)
        set(Q = Q), pay(m.t, out * Q * (m.S - 100)), terminate(out)
    end,
    on((1:12) ./ 12) do st, m
        set(Q = 0.0), pay(m.t, st.Q * (m.S - 100))
    end])
r = priceBackward(accumulator, HestonModel(0.04, 1.5, 0.04, -0.7, 0.5, 0.03, 0.01), 100.0)
r.price, r.delta, r.gamma
```

- The grids of the state fields follow from a pilot simulation, date by date. `states=(Q=2,)` or `states=(Q=grid,)` sets them.
- `above` is averaged over the grid cell, so barriers do not have to be on the grid. Strikes are placed on it with `points=[K]`.
- A field that only matters through its ratio to the asset (the previous fixing of a cliquet) has no grid under Black and Heston.
- `touch(level; dir, from, to)` is a rule monitored continuously. Ready-made: `oneTouch`, `noTouch`, `doubleTouch`, `kikoTouch`. The other products of `PathLib` (`cliquet`, `tarf`, `memoryExpress`, `asian`, ...) are monitored on their dates.
- `bermudan` products and `seasoned` products are priced the same way. Three or more continuous fields are better priced by Monte Carlo.
- Schemes: `:TRBDF2` (default in one dimension) and `:RKG2` (Heston, touch rules).

`script.jl` has the older matrix form: `BackwardScript` with `ScriptEvent`s (`on`, `jump!`, `setState!`) acts on V(S, Q) directly. Ready-made: `autocallScript`, `asianScript`, `volatilitySwapScript`, `discreteVolatilitySwapScript`. Both `priceTRBDF2` and `priceBackward` price it.

## Other
- `heston.jl`: finite differences for the Heston model, with the time-stepping `method`s `"RKG2"` (explicit), `"HV"` (Hundsdorfer-Verwer ADI, the fastest) and `"TRBDF2"` (TR-BDF2 with ADI sweeps, more accurate per step) of `heston_steps.jl`; `american_dividends.jl`: American options with discrete dividends; `grid.jl`: grid construction; `rkl.jl`: RKL coefficients.

## Figure

![Absolute error of the TR-BDF2 price against Black-Scholes as](../../resources/images/fdm_trbdf2_convergence.png)

*Absolute error of the TR-BDF2 price against Black-Scholes as the spatial grid is refined (N = 100 time steps). The error falls roughly along the dashed slope -2 line, with some irregularity at fine grids.*

Code that generates the figure (run from the repository root with CairoMakie installed):

```julia
using AQFED, CairoMakie
import AQFED.FDM: priceTRBDF2, VanillaEuropean
import AQFED.TermStructure: CapitalizedDividend
import AQFED.Black

# Error of the TR-BDF2 finite difference price against Black-Scholes, as the spatial grid is refined
strike = 100.0; spot = 100.0; tte = 1.0; vol = 0.2; r = 0.05
forward = spot * exp(r * tte); df = exp(-r * tte)
dividends = CapitalizedDividend{Float64}[]
reference = Black.blackScholesFormula(true, strike, forward, vol^2 * tte, 1.0, df)
payoff = VanillaEuropean(true, strike, tte)
Ms = [25, 50, 100, 200, 400, 800, 1600]
errors = [abs(priceTRBDF2(payoff, spot, forward, vol^2 * tte, df, dividends, M=m, N=100)(spot) - reference) for m in Ms]

fig = Figure(size=(800, 450))
ax = Axis(fig[1, 1], xlabel="number of spatial points M", ylabel="absolute error",
    xscale=log10, yscale=log10, title="TR-BDF2 European call: error against Black-Scholes")
scatterlines!(ax, Ms, errors, label="TR-BDF2 (N = 100 time steps)")
lines!(ax, Ms, errors[1] .* (Ms ./ Ms[1]) .^ (-2.0), linestyle=:dash, color=:gray, label="slope -2")
axislegend(ax, position=:lb)
save("resources/images/fdm_trbdf2_convergence.png", fig, px_per_unit=2)
```
