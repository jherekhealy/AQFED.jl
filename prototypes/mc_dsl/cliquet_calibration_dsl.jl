# The cliquet calibration of the library with the payoff language as pricer, now in AQFED.PathLib.
isdefined(@__MODULE__, :Book) || include(joinpath(@__DIR__, "book.jl"))
import .PathLib as NL
import Random: seed!
import AQFED.Random: Chacha8SIMD, ScrambledSobolSeq, Owen, ScramblingRngAdapter
using AQFED.PathLib: dslCliquet, dslCliquetPricer, calibrationSeq
