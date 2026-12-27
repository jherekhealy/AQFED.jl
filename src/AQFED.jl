module AQFED

__precompile__(true)
module Math
include("math/erfc.jl")
include("math/normal.jl")
include("math/as241.jl")
include("math/lambertw.jl")
include("math/delbourgo_gregory.jl")
include("math/transform.jl")
include("math/schaback.jl")
include("math/hypersphere.jl")
include("math/polyroots.jl")
include("math/cheb.jl")
include("math/quad.jl")
include("math/bivariatenormal.jl")
end


__precompile__(true)
module Random
include("random/splitmix64.jl")
include("random/mixmax.jl")
include("random/well1024a.jl")
include("random/mt64.jl")
include("random/blabla.jl")
include("random/philox.jl")
include("random/chacha.jl")
include("random/chacha_simd.jl")
include("random/mrg32k3a.jl")
include("random/mrg63k3a.jl")
include("random/mrg_skip.jl")
include("random/ssobol.jl")
include("random/burleysobol.jl")
include("random/dsobol.jl")
include("random/rngseq.jl")
end

module GlobalOptimization
include("minimizer/de.jl")
include("minimizer/sa.jl")
end

__precompile__(true)
module Black
include("black/black.jl")
include("black/iv_solver_common.jl")
include("black/iv_solver_halley.jl")
include("black/iv_solver_householder.jl")
include("black/iv_solver_lisor.jl")
include("black/iv_solver_jaeckel.jl")
include("black/iv_solver_inversegaussian.jl")
include("black/iv_solver_thiophene.jl")
impliedVolatility(isCall::Bool, price::T, f::T, strike::T, tte::T,  df::T)  where {T} =  impliedVolatilitySRHalley(isCall, price,f,strike,tte, df, T(0.0), 64, Householder())
export impliedVolatility

include("black/barrier.jl")
include("black/double_barrier.jl")
end

module Bachelier
include("bachelier/bachelier.jl")
include("bachelier/iv_solver_lfk.jl")
include("bachelier/iv_solver_chebyshev.jl")
end

module TermStructure
include("ts/surface.jl")
include("ts/svi.jl")
include("ts/curve.jl")
include("ts/variancecurve.jl")
include("ts/lv.jl")
include("ts/heston.jl")
include("ts/schobelzhu.jl")
include("ts/dividend.jl")
include("ts/fukasawa_interp.jl")
include("ts/sabr.jl")
end

module American
include("american/andersenlake.jl")
include("american/andersenlakepp.jl")
include("american/andersenlaken.jl")
include("american/andersenlakejh.jl")
include("american/andersenlakeg.jl")
include("american/andersenlakeintervals.jl")
include("american/ju98.jl")
include("american/bjerksund.jl")
include("american/juzhong.jl")
include("american/rkl.jl")
end

module FDM
include("fdm/payoff.jl")
include("fdm/script.jl")
include("fdm/solver.jl")
include("fdm/peclet.jl")
include("fdm/grid.jl")
include("fdm/trbdf2.jl")
include("fdm/american_dividends.jl")
include("fdm/log_trbdf2.jl")
include("fdm/rkl.jl")
include("fdm/heston_grid.jl")
include("fdm/heston_steps.jl")
include("fdm/payoff_smoothing.jl")
include("fdm/heston_payoffs.jl")
include("fdm/heston.jl")
end



module MonteCarlo
include("mc/bb.jl")
include("mc/bbvector.jl")
include("mc/payoffs.jl")
include("mc/barrier_payoffs.jl")
include("mc/regression.jl")
include("mc/black.jl")
include("mc/heston.jl")
include("mc/hestonlongstep.jl")
include("mc/hestonscmc.jl")
include("mc/hestoncjc.jl")
include("mc/hestonpaths.jl")
include("mc/lv.jl")
include("mc/lvbasket.jl")
include("mc/hestonlv.jl")
include("mc/schobelzhu.jl")
include("mc/hestonschemes.jl")
include("mc/hestonqeg.jl")
include("mc/hestonqtg.jl")
include("mc/pathgen.jl")
include("mc/cgmy.jl")
include("mc/longstaff_schwartz.jl")
end

# The payoff language: rules on one path (PathLib), on the generators above.
include("payoff/path_lib.jl")
# The same products priced backward by finite differences (PathPDE).
include("payoff/path_pde.jl")

module Collocation
include("collocation/convex.jl") #utilities to ensure convexity of prices, and build X for collocation
include("collocation/poly.jl")
include("collocation/poly_surface.jl") #calendar arbitrage free surface of polynomial collocations
include("collocation/poly_surface_sdp.jl") #its joint fit by semidefinite programming
include("collocation/trunc_surface_sdp.jl") #the same on a truncated Gaussian reference (positive asset)
include("collocation/logspline.jl") #log-spline collocation and its sequential QP fit
include("collocation/logpoly.jl")
include("collocation/pp_fast.jl")
include("collocation/bspline.jl")
include("collocation/expbspline.jl") #legacy single-slice exponential B-spline collocation, see logspline.jl
end


module Basket
include("basket/deelstra.jl")
include("basket/quad.jl")
include("basket/ju.jl")
include("basket/sabr.jl")
include("basket/mmc.jl")
include("basket/vorstexpansion.jl")
include("basket/spreadexpansion.jl")
include("basket/mc.jl")
include("basket/conditional.jl")
include("basket/collocation_basket.jl")
include("basket/collocation_moments.jl")
include("basket/collocation_mixture.jl")
end


module PLN
include("pln/etore_gobet.jl")
include("pln/gs.jl")
include("pln/basket_bridge.jl")
include("pln/hhl.jl")
include("pln/zhang.jl")
end
module Asian
include("asian/basketbridge.jl")
include("asian/gentleexpansion.jl")
include("asian/floatingstrike.jl")
include("asian/mc.jl")
include("asian/strikespread.jl")
end
module Spread
include("spread/black_integral.jl")
end
module PDDE
include("pdde/lvg.jl")
include("pdde/lvg_black.jl")
include("pdde/lvg_quadratic.jl")
include("pdde/lvg_quadratic_cmplx.jl")
include("pdde/ah.jl")
include("pdde/ah_bspline.jl")
include("pdde/sanos_dlv.jl")
include("pdde/green.jl")
include("pdde/longstep.jl")
end

module VolatilityModels
include("vol/fx_deltajaeckel.jl")
include("vol/fx_convention.jl")
include("vol/spline_surface.jl")
include("vol/ssvi_calibration.jl")
include("vol/svi_calibration.jl")
include("vol/fengler.jl")
include("vol/rbf.jl")
include("vol/cvi.jl")
include("vol/cvi2d.jl")
include("vol/rbf2d.jl")
include("vol/logspline_surface.jl")
include("vol/lnmixture.jl")
include("vol/varswap.jl")
include("vol/quadratic_lv.jl")
include("vol/quadratic_lv_pde.jl")
include("vol/sabr_calibration.jl")
include("vol/heston_bgm.jl")
include("vol/heston_hagan.jl")
include("vol/heston_calibration.jl")
include("vol/double_heston_calibration.jl")
include("vol/hestonts_calibration.jl")
include("vol/sz_calibration.jl")
include("vol/fx_calibration.jl")
include("vol/heston_cliquet_calibration.jl")
include("vol/heston_forward_start.jl")
include("vol/american_calibration.jl")
include("vol/american_chain.jl")
end


module Rough
include("rough/rheston_pade.jl")
include("rough/rheston_mc.jl")
include("rough/roughbergomi.jl")
include("rough/estimate.jl")
end

module Fractal 
include("fractal/common.jl")
include("fractal/bachelier_fractal.jl")
include("fractal/black_fractal.jl")
include("fractal/curran_fractal.jl")
end

end
