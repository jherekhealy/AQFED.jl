## Stochastic Collocation
In the Collocation module, you will find an implementation of the polynomial stochastic collocation to fit a given set of implied volatilities, or of call option prices.

The prices need not to be arbitrage free:
- A utility function `isArbitrageFree` verifies if given undiscounted call option prices are arbitrage free.
- The function `filterConvexPrices` returns the closest set of arbitrage free prices.

There is a small error in the original paper and in the third edition of the book, the polynomials used in the sum of square may be of equal degree, while the paper specifies one of the polynomials with a lower degree.

## Example
### TSLA input
```julia
using AQFED; using AQFED.Collocation
#TSLA example
strikes = Float64.([20, 25, 50, 55, 75, 100, 120, 125, 140, 150, 160, 175, 180, 195, 200, 210, 230, 240, 250, 255, 260, 270, 275, 280, 285, 290, 300, 310, 315, 320, 325, 330, 335, 340, 350, 360, 370, 380, 390, 400, 410, 420, 430, 440, 450, 460, 470, 480, 490, 500, 510, 520, 550, 580, 590, 600, 650, 670, 680, 690, 700]);
vols =[1.21744983334323, 1.1529735541872308, 1.0013512993166844, 1.0087013871410198, 0.9055919576135943, 0.8196499269009432, 0.779704840770866, 0.753927847741657, 0.7255349986293694, 0.7036962946028743, 0.6870907597202961, 0.6631489459500445, 0.6542809839143336, 0.6310048431894977, 0.6231979513191437, 0.6154526014300009, 0.5866214834144697, 0.5783751483731193, 0.5625036590124762, 0.5625539176150428, 0.5572331684618123, 0.5485212417739607, 0.5456131657256524, 0.540060895711996,0.5384776792271245, 0.5325298112839504, 0.5222410647552144, 0.5202396738775005, 0.5168414254536685, 0.5127405490209541, 0.5100440087558921, 0.50711984442627, 0.5042896073005682, 0.5013959697030379, 0.4961897259221575, 0.4914478237113829, 0.48571052433313705, 0.4820982302575811, 0.4776551485043659, 0.4682253137830999, 0.46912624306506934, 0.4652049749994563, 0.4621036693145566, 0.45969798571592985, 0.4561356005182957, 0.45418189139835186, 0.4515451651258398,0.44541885580442636, 0.4452833907060621, 0.44303755690672525, 0.43939212779385645, 0.4413175310749832, 0.4336322023390991, 0.4297053821023934, 0.4284357423754355, 0.4241077476619805, 0.4222672729031064, 0.4203436892852212, 0.4193419518701644, 0.41934732346075626, 0.41758929420417745];
forward = 356.73063159822254
tte = 1.5917808219178082
w1 = ones(length(strikes));
prices, weights = Collocation.weightedPrices(true, strikes, vols, w1, forward, 1.0, tte)
```
### Plot X coordinate vs. strikes

(mostly useful to understand the technique, not to use the technique)
```julia
using Plots
strikesf, pricesf = Collocation.filterConvexPrices(strikes, prices, weights, forward,tol=1e-6)
strikesf, pif, xif = Collocation.makeXFromUndiscountedPrices(strikesf, pricesf)
p1 = plot(xif, strikesf, seriestype= :scatter, label="reference")
```
### Plot the actual degree-5 and degree-11 collocations on top.

The `degGuess` parameter allows to choose the kind of initial guess we want to use.

- `degGuess=1` corresponds to a Bachelier model initial guess and works well in general while being very simple.
- `degGuess=3` is for a cubic, which also works well, and is closer to the solution in general. Input prices are filtered for convexity.
- Larger degrees use a tweak (an additional point at strike=0 and x=-3) to avoid the cases where the polynomial fits very well the X array, but is ill-suited to price as it crosses 0 too "early" on, at a too large strike; as such they are not recommended to use.

High degree collocation also tends to require much more steps in the minimizer.
```julia
isoc,m = Collocation.makeIsotonicCollocation(strikesf, pricesf, weights, tte, forward, 1.0,deg=5)
sol5 = Collocation.Polynomial(isoc)
println("Solution ", sol5, " ",Collocation.stats(sol5), " measure ",m)
isoc,m = Collocation.makeIsotonicCollocation(strikes, pricesf, weights, tte, forward, 1.0,deg=11,degGuess=1)
sol = Collocation.Polynomial(isoc)
println("Solution ", sol, " ",Collocation.stats(sol), " measure ",m)
x = collect(-3.0:0.01:3.0);
plot!(x, sol5.(x), label="degree-5")
plot!(x, sol.(x), label="degree-11")
```
![Implied volatilities](/resources/images/collocation_x_y.png)

### Plot of the density
A high degree has a tendency to create a spike. Prefer a degree <= 7.

This may be seen as a disadvantage: it looks awkward, since it is located in the extrapolation part. It is artificial since it is due to the interpolation part, but impact the extrapolation.
It could also be interpreted more positively, as it allows to fit well implied volatilities with a steep curvature. In the latter case, the
spike will be rightly located in the interpolation part.

```julia
k = collect(10:1.0:2000);
p2 = plot(k, Collocation.density.(sol,k), label="degree-11")
plot!(k, Collocation.density.(sol5,k), label="degree-5")
```
It is possible to mitigate the spike via an appropriate choice of the `minSlope` parameter (e.g. `minSlope=0.1` on this example), at the cost of a worse fit. A more appropriate solution is to rely on regularization (as in the B-spline collocation case), a term in `penalty*hermiteIntegral(derivative(p,2)^2)` seems appropriate on this example, with `penalty=1e-7`.

```julia
isoc,m = Collocation.makeIsotonicCollocation(strikes, pricesf, weights, tte, forward, 1.0,deg=11,degGuess=1,penalty=1e-7)
p3 = plot(k, Collocation.density.(Collocation.Polynomial(isoc),k), label="degree-11-P")
plot!(k, Collocation.density.(sol,k), label="degree-11")
plot!(k, Collocation.density.(sol5,k), label="degree-5")
```
![Probability Density](/resources/images/collocation_density.png)


### Plot of the implied vols
```julia
ivk = @. Black.impliedVolatility(true, Collocation.priceEuropean(sol, true, k,forward,1.0), forward, k, tte, 1.0);
ivk5 = @. Black.impliedVolatility(true, Collocation.priceEuropean(sol5,true, k,forward,1.0), forward, k, tte, 1.0);
p3 = plot(strikes, vols, seriestype= :scatter)
plot!(k, ivk)
plot!(k, ivk5)
  ```
![Implied volatilities](/resources/images/collocation_vols.png)

We use by default the inverse quadratic method to find x for at a given strike. The `useHalley=false` flag may be used to rely on the Polynomials.roots function instead, which is more robust, but slower.

### Shorter maturity
```julia
strikes = Float64.([150, 155, 160, 165, 175, 180, 185, 190, 195, 200, 205, 210, 215, 220, 225, 230, 235, 240, 245, 250, 255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 350, 355, 360, 365, 370, 375, 380, 385, 390, 395, 400, 405, 410, 415, 420, 425, 430, 435, 440, 445, 450, 455, 460, 465, 470, 475, 480, 500, 520, 540, 560, 580])
vols = [1.0354207293271083, 0.9594199540767598, 0.9691592997116513, 0.921628193615727, 0.922211330770905, 0.8847766875013793, 0.8783544778003536, 0.8513146324654995, 0.8827044619549536, 0.8306675656174141, 0.7908245509298024, 0.7558509594446964, 0.7597364594588467, 0.7403822080716124, 0.7298680110662008, 0.7091863887722245, 0.6818559320159979, 0.661436341750887, 0.6462309799739886, 0.629398669713696, 0.6145630586631312, 0.5938324665922039, 0.5805662721081856, 0.5694652563270426, 0.5536895819277889, 0.5422671292669782, 0.533888799038778, 0.5234154661207774, 0.5168510552270291, 0.5072806473672078, 0.4997973159961659, 0.4896563997378466, 0.48239758503680114, 0.47936812363581066, 0.48000589145706996, 0.47575254134423506, 0.47114784824672207, 0.46788352167691066, 0.4656217516966071, 0.462996525592066, 0.4593993028842441, 0.4585651056438656, 0.45790487479638, 0.4552139844132186, 0.45344730213977413, 0.45040138270126456, 0.44800472164335725, 0.44919955536439704, 0.44788407072486525, 0.4498560128677439, 0.45218341600249046, 0.44936231891738604, 0.44881496768582435, 0.4516047756853702, 0.45554688648955244, 0.4608658483565173, 0.4599545390661706, 0.4634099812656424, 0.4716998585738154, 0.4758803092917464, 0.48100099895733817, 0.48559069655772896, 0.49064468784617526, 0.49606127734737687, 0.5011170526132833, 0.5059204240563129, 0.5149247954706585, 0.5517620518081904, 0.5776531692627265, 0.5992609035805616, 0.6259792014943727]
forward = 357.75592553175875
tte = 0.0958904109589041
w1 = ones(length(strikes))
prices, weights = Collocation.weightedPrices(true, strikes, vols, w1, forward, 1.0, tte, vegaFloor = 1e-2)
isoc,m = Collocation.makeIsotonicCollocation(strikes, prices, weights, tte, forward, 1.0,deg=7,degGuess=3)
sol = Collocation.Polynomial(isoc)
println("Solution ", sol, " ",coeffs(sol), " ",Collocation.stats(sol), " measure ",m)
ivk = @. Black.impliedVolatility(true, Collocation.priceEuropean(sol, true, k,forward,1.0), forward, k, tte, 1.0);
p3 = plot(strikes, vols, seriestype= :scatter)
plot!(k, ivk, label="degree-7")
```
![Implied volatilities for a short maturity](/resources/images/collocation_vols_short.png)


## P. Jaeckel Wiggles
The polynomial collocation is often good enough, but for some extreme data, a good fit may not be achievable in practice. Such an example is the market data from Peter Jaeckel. This data is not real market data, but generated from a prior model, and hence it is extreme/not necessarily realistic.

The code below displays the fit of a septic polynomial and the exponential B-Spline of Le Floc'h.

`makeExpBSplineCollocation` (src/collocation/expbspline.jl) is legacy code, kept for the examples below. The same model, parameterized by the slopes at the knots and fitted by sequential QP, is `Collocation.LogSplineModel` (src/collocation/logspline.jl), with calendar arbitrage free surfaces in `VolatilityModels.calibrateLogSplineSurface` (last section).
```julia
using StatsBase
using Plots
using AQFED.Collocation, AQFED.Black, AQFED.Black
strikes = [0.035123777453185,
		0.049095433048156,
		0.068624781300891,
		0.095922580089594,
		0.134078990076508,
		0.18741338653678,
		0.261963320525776,
		0.366167980681693,
		0.511823524787378,
		0.715418426368358,
		1.0,
		1.39778339939642,
		1.95379843162821,
		2.73098701349666,
		3.81732831143284,
		5.33579814376678,
		7.45829006788743,
		10.4250740447762,
		14.5719954372667,
		20.3684933182917,
		28.4707418310251];
	vols = [	0.642412798191439,
		0.621682849924325,
		0.590577891369241,
		0.553137221952525,
		0.511398042127817,
		0.466699250819768,
		0.420225808661573,
		0.373296313420122,
		0.327557513727855,
		0.285106482185545,
		0.249328882881654,
		0.228967051575314,
		0.220857187809035,
		0.218762825294675,
		0.218742183617652,
		0.218432406892364,
		0.217198426268117,
		0.21573928902421,
		0.214619929462215,
		0.2141074555437,
		0.21457985392644];
		forward = 1.0
		tte = 5.07222222222222
		w1 = ones(length(strikes));
		prices, weights = Collocation.weightedPrices(true, strikes, vols, w1, forward, 1.0, tte, vegaFloor = 1e-5)
		isoc,m = Collocation.makeIsotonicCollocation(strikes, prices, weights, tte, forward, 1.0,deg=7,degGuess=1)
		sol = Collocation.Polynomial(isoc)
		println("Solution ", sol, " ",Collocation.coeffs(sol), " ",Collocation.stats(sol), " measure ",m)
		ivstrikes = @. Black.impliedVolatility(true, Collocation.priceEuropean(sol, true, strikes,forward,1.0), forward, strikes, tte, 1.0);		
		StatsBase.rmsd(ivstrikes,vols)
		k = collect(strikes[1]/1.2:0.01:strikes[end]*1.2)
		ivk = @. Black.impliedVolatility(true, Collocation.priceEuropean(sol, true, k,forward,1.0), forward, k, tte, 1.0);		
		p3 = plot(log.(strikes), vols, seriestype= :scatter, label="Reference"); xlabel!("log(strike)"); ylabel!("volatility")
		plot!(log.(k), ivk, label="degree-7 polynomial")
		#Exponential B-spline collocation
		pspl,m = Collocation.makeExpBSplineCollocation(strikes, prices, weights, tte, forward, 1.0,penalty=1e-2,size=0,minSlope=1e-8, rawFit = true)
		ivstrikes = @. Black.impliedVolatility(true, Collocation.priceEuropean(pspl, true, strikes,forward,1.0), forward, strikes, tte, 1.0);	StatsBase.rmsd(ivstrikes,vols)
		bspl,m = Collocation.makeExpBSplineCollocation(strikes, prices, weights, tte, forward, 1.0,penalty=0e-2,size=0,minSlope=1e-8, rawFit = true)
		ivstrikes = @. Black.impliedVolatility(true, Collocation.priceEuropean(bspl, true, strikes,forward,1.0), forward, strikes, tte, 1.0);	StatsBase.rmsd(ivstrikes,vols)
		ivk = @. Black.impliedVolatility(true, Collocation.priceEuropean(bspl, true, k,forward,1.0), forward, k, tte, 1.0);		
		plot!(log.(k), ivk, label="exp. B-spline")
		p2 = plot(log.(k), (Collocation.density.(bspl,k)), label="exp. B-spline")
		#Shaback rational spline interpolation
		allStrikes = vcat(0.0, strikes, 100.0); allPrices = vcat(forward ,prices, 0.0);
		leftB = Math.FirstDerivativeBoundary(-1.0)
		rightB = Math.FirstDerivativeBoundary(0.0)
		cs = Math.makeConvexSchabackRationalSpline(allStrikes, allPrices, leftB, rightB, iterations=128)
		ivstrikes = @. Black.impliedVolatility(true, cs(strikes), forward, strikes, tte, 1.0);	StatsBase.rmsd(ivstrikes,vols)
		ivk = @. Black.impliedVolatility(true, cs(k), forward, k, tte, 1.0);
		plot!(log.(k), Math.evaluateSecondDerivative.(cs,k), label="Schaback")
```
The polynomial does not allow to match the reference extreme implied vols. The exponential B-spline works well. The rational spline interpolation is exact but leads to small (minor?) wiggles in the right wing of the implied volatility plot.

![Implied volatilities on P. Jaeckel extreme market data](/resources/images/jaeckel_expbspline_vol.png)

Note that the exponentional B-spline implementation required a few specific tricks to work well:

* a different kind of regularization for real market data such the TSLA examples (use the difference in 1/g' instead of g'', as the probability density depends on 1/g').
* a proper choice of the first coefficient, such that the theoretical forward does not explode. The first coefficient may be chosen arbitrarily as it is then adjusted to match the market forward price.
* some care with NaNs due to the interaction of the exponential and normal cumulative distribution functions. This also interplays with automatic forward differentiation.
* the use of knots at x instead of in the middle avoids some oscillations when no penalty is used.

| Method | RMSE in implied vol % |
|:-------|--------------:|
| Polynomial degree 7 | 5.099 |
| Exponential B-spline lambda=0 | 0.012 |
| Exponential B-spline lambda=1e-2 | 0.050 |
| Schaback rational spline | 5.0e-16 |

The code is still fragile, more so than polynomial collocation, due to the third point above. But it is good enough to illustrate the technique.

![Zoom on the right wing of the implied volatilities of P. Jaeckel extreme market data](/resources/images/jaeckel_schaback_vol.png)

## Exponential B-Spline Collocation vs. Schaback Rational Spline on TSLA
The Schaback rational spline may also be applied to produce a smooth least-squares fit instead of an exact interpolation. Smoothness is introduced through a penalty in the minimization, in a similar fashion as for the exponential B-spline collocation.

A key aspect for the rational spline is the choice of the right boundary, which must be far-away to avoid a spurious spike near the right boundary in the density, due to absorption at the boundary. A typical rule is to use K<sub>max</sub>=forward e<sup>8σ &radic;τ</sup> where σ is the at-the-money implied Black volatility. Left extrapolation is given by V<sub>call</sub>(K=0) = forward (although it may correspond to a somewhat arbitrary choice of shape). For the right boundary, we use V<sub>call</sub>(K<sub>max</sub>) = 0.
Below is an example of the density with the right boundary set at 4 vs. 8 standard deviations  on the TSLA quotes of the first section.

![Rational spline boundary impact](/resources/images/schaback_tsla_density_boundary.png)

How does the exponential B-spline collocation compare? On the TSLA example, the choice of a not too small minSlope parameter allows to produce a somewhat smoother implied density, because the location of the knots, fixed by the initial convex filtered prices, are then not too close. On the TSLA example, 1e-2 is a good trade-off between accuracy and smoothness. As a side-effect, it speeds up slightly the calibration (and this would also produce a smoother initial guess for the rational spline fit).

It is possible to obtain a much smoother implied density, by placing the knots at the Gauss-Hermite locations, along with fixing the number of knots. In the Figure below we compare the exponential B-spline implied density using the "raw" knots (implied by the convex prices), and 50 Gauss-Hermite knots. The choice of Gauss-Hermite location is somewhat arbitrary, although in line with the original polynomial stochastic collocation paper of Grzelak. The knots are a bit closer where it matters more to represent the density accurately, and in this regard, this choice leads to a better representation than uniformly spaced knots.

![Exponential B-spline collocation knots impact](/resources/images/expbspline_tsla_density_knots.png)

On this example, the exponential B-spline collocation and the rational spline lead to a very similar implied density with our choices for the regularization parameter.

| Method | RMSE | Time (ms) |
|:-------|--------------:|----:|
| Quintic Collocation | 1.416% | 23 |
| Nonic Collocation λ=1e-7 | 1.071% | 465 |
| Exponential B-spline collocation on raw knots λ=1e-2 | 0.356%  | 186 |
| Exponential B-spline collocation on 50 Gauss-Hermite knots λ=1e-2 | 0.365%  | 128 |
| Schaback rational spline λ=2e-4 | 0.371%  | 103 |

Despite its relative complexity, the exponential B-spline collocation is of similar speed as the rational spline. In comparison, the time to filter out the quotes for convexity takes around 25-50 ms, which we included in our timings in the above table. The polynomial collocation is of course much faster for low degrees (up to 5 - the quintic collocation itself takes 3ms, the remaining time is for convex filtering, which may be further optimized by the use of another algorithm), and then deteriorates significantly due to the number of iterations required to find the minimum as the problem becomes less well-posed with increasing polynomial degree. The RMSE is calculated with regards to the original market implied vols. The difference in RMSE may be more drastic against the convexity filtered vols.

Below is the code corresponding to the figures and table above.
```julia
prices, weights = Collocation.weightedPrices(true, strikes, vols, w1, forward, 1.0, tte)
strikesf, pricesf = Collocation.filterConvexPrices(strikes, prices, weights, forward,tol=1e-6)
midIndex = trunc(Int,length(vols)/2); endStrike = forward*exp(4*vols[midIndex]*sqrt(tte))
#normalize prices and strikes by forward
allStrikes = vcat(0.0, strikesf, endStrike)./forward; allPrices = vcat(forward ,pricesf, 0.0)./forward; allWeights = vcat(1.0, weights .* forward, 1.0);
leftB = Math.FirstDerivativeBoundary(-1.0); rightB = Math.FirstDerivativeBoundary(0.0);
cs,m = Math.fitConvexSchabackRationalSpline(allStrikes, allPrices, allWeights,  leftB, rightB, penalty=2e-4,guessType=Math.Schaback{Float64}())
ivstrikes = @. Black.impliedVolatility(true, cs(strikes/forward)*forward, forward, strikes, tte, 1.0);	StatsBase.rmsd(ivstrikes,vols)
k = collect(strikes[1]/1.2:0.1:strikes[end]*1.2);
p4 = plot(k, Math.evaluateSecondDerivative.(cs,k./forward)./forward, label="4 deviations", xlabel="Underlying price", ylabel="Implied probability density")
endStrike = forward*exp(8*vols[midIndex]*sqrt(tte)); allStrikes = vcat(0.0, strikesf, endStrike)./forward;
cs,m = Math.fitConvexSchabackRationalSpline(allStrikes, allPrices, allWeights,  leftB, rightB, penalty=2e-4,guessType=Math.Schaback{Float64}())
ivstrikes = @. Black.impliedVolatility(true, cs(strikes/forward)*forward, forward, strikes, tte, 1.0);	StatsBase.rmsd(ivstrikes,vols)
plot!(k, Math.evaluateSecondDerivative.(cs,k./forward)./forward, label="8 deviations")
pspl,m = Collocation.makeExpBSplineCollocation(strikes, prices, weights, tte, forward, 1.0,penalty=1.0e-2,size=0,minSlope=1e-2, rawFit = true)
ivstrikes = @. Black.impliedVolatility(true, Collocation.priceEuropean(pspl, true, strikes,forward,1.0), forward, strikes, tte, 1.0);   StatsBase.rmsd(ivstrikes,vols)
p2 = plot(k, (Collocation.density.(pspl,k)), label="Raw knots")
pspl,m = Collocation.makeExpBSplineCollocation(strikes, prices, weights, tte, forward, 1.0,penalty=1.0e-2,size=50,minSlope=1e-6, rawFit = false)
ivstrikes = @. Black.impliedVolatility(true, Collocation.priceEuropean(pspl, true, strikes,forward,1.0), forward, strikes, tte, 1.0);   StatsBase.rmsd(ivstrikes,vols)
plot!(k, (Collocation.density.(pspl,k)), label="Gauss-Hermite knots")
plot!(k, Math.evaluateSecondDerivative.(cs,k./forward)./forward, label="Schaback", xlabel="Underlying price", ylabel="Implied probability density")
```

## References
Le Floc'h, F. and Oosterlee, C. W. (2019) [Model-free stochastic collocation for an arbitrage-free implied volatility: Part I](https://link.springer.com/article/10.1007/s10203-019-00238-x)

Le Floc'h, F. and Oosterlee, C. W. (2019) [Model-Free stochastic collocation for an arbitrage-free implied volatility: Part II](https://www.mdpi.com/2227-9091/7/1/30)

## Calendar arbitrage free surface of polynomial collocations
`calibratePolynomialCollocationSurface` (src/collocation/poly_surface.jl) fits odd-degree polynomial collocations
S_T/F(0,T) = g_T(X), X ~ N(0,1), on several expiries, free of butterfly and calendar arbitrage by construction.
Two collocations are in convex order iff g2 - g1 = x r - r' with r ≥ 0 on ℝ (`calendarPolynomial`, `isCalendarArbitrageFree`);
in particular the leading coefficient of g_T must not decrease with T. Each slice adds a sum of squares r (lifted by a
constant when needed for the monotonicity of g_T). The slices are bootstrapped and then refined jointly.
`fitPolynomialCollocationSlice` is the single slice fit used underneath: analytic Jacobian (∂C/∂a_k is a truncated Gaussian
moment), two cubic starts (quantile guess, Bachelier), degree raised two by two from 3 to the target degree.
```julia
surf, θ, res = Collocation.calibratePolynomialCollocationSurface(expiries, forwards, strikes, callPrices, weights; deg=5)
Collocation.priceEuropean(surf, true, strike, j) #undiscounted call of expiry index j
```

`calibratePolynomialCollocationSurfaceSDP` (src/collocation/poly_surface_sdp.jl) fits the same surface jointly on the
coefficients of the collocations: E[g_j] = 1 is linear, g_j' ≥ ε_j and r_j ≥ 0 are exact semidefinite constraints on Gram
matrices, and each Levenberg-Marquardt step is a convex quadratic program with PSD cones (Clarabel), with a block-diagonal
Jacobian. It starts from the independent slices (no bootstrap needed). On the SPX surfaces of 2025 (κ = 0.2), it reaches a
better optimum than the joint fit through the parameterization from degree seven on (the same one below), seven to nine
times faster (2.2 bp in median at degree nine, in 9 s, against 2.8 bp in 60 s).
```julia
ε = 0.2 .* atmVols .* sqrt.(expiries) #minimum slopes κσ√T
surf, res = Collocation.calibratePolynomialCollocationSurfaceSDP(expiries, forwards, strikes, callPrices, weights; deg=9, minSlope=ε)
```

## Calendar arbitrage free surface of log-spline collocations
`calibrateLogSplineSurface` (src/vol/logspline_surface.jl, collocation in src/collocation/logspline.jl) fits
S_T/F(0,T) = A_T exp(m_T(Z)), Z ~ N(0,1), with s = m' piecewise linear and positive on common knots, constant beyond (the
exponential B-spline collocation of degree one, parameterized by its slopes). With s_{j,k} ≥ s_{j-1,k} at every knot, the
ratio of consecutive collocations is increasing and the surface is free of calendar arbitrage; slopes interpolated linearly
in time keep it so between the expiries. The fit is on arbitrage-free targets (`arbitrageFreeTargets`: the closest
arbitrage-free piecewise linear prices to the quotes and a smooth prior beyond them, one sparse QP), by sequential QP on the
slopes (floor κσ√T, roughness penalty λ), with 10, 17 and 31 knots.
```julia
surf, stages, targets = VolatilityModels.calibrateLogSplineSurface(expiries, forwards, strikes, vols; κ=0.2, λ=1e-6)
VolatilityModels.priceEuropean(surf, true, strike, j) #undiscounted call of expiry index j
VolatilityModels.priceEuropean(surf, true, strike, forward, t) #at any expiry t
```
