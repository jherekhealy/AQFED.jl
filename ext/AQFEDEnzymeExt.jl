# Reverse-mode gradients of the payoff language with Enzyme, loaded by `using Enzyme`.
module AQFEDEnzymeExt

import Enzyme
import Enzyme.EnzymeRules
import AQFED.MonteCarlo as MC
import AQFED.Random as AQRandom
import AQFED.PathLib

# Random numbers carry no derivative: Enzyme must not differentiate (nor tape) the sequences, the inverse normal and
# the Brownian bridge that fill the normals of a block.
EnzymeRules.inactive(::typeof(AQRandom.nextn!), args...) = nothing
EnzymeRules.inactive(::typeof(AQRandom.next!), args...) = nothing
EnzymeRules.inactive(::typeof(AQRandom.skipTo!), args...) = nothing
EnzymeRules.inactive(::typeof(MC.transformByDim!), args...) = nothing
# the likelihood ratio weight q / detach(q) of the discrete variance laws: detach carries no derivative
EnzymeRules.inactive(::typeof(MC.detach), args...) = nothing

function PathLib._enzymeBlock!(dθ::AbstractVector, θ::AbstractVector, args...)
    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse), Enzyme.Const(PathLib.blockBookValue), Enzyme.Active,
        Enzyme.Duplicated(copy(θ), dθ), map(Enzyme.Const, args)...)
    return dθ
end

end # module
