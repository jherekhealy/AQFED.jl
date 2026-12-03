# The library generators as sources of the payoff language, and its gradients, now in AQFED.PathLib. Reverse mode
# needs `using Enzyme` (package extension AQFEDEnzymeExt).
isdefined(@__MODULE__, :PathLib) || include(joinpath(@__DIR__, "path_lib.jl"))
import AQFED.MonteCarlo as MC
import AQFED.Random: AbstractRNGSeq, Chacha8SIMD
import ForwardDiff, Enzyme
using AQFED.PathLib: GenBlock, FormulaDiscount, blockBookValue, bookGradient
