# Block-wise scrambled Sobol normals must equal the slices of the full normalsSobol set.
include(joinpath(@__DIR__, "payoff_lib.jl"))
import .PayoffLib as PL
ds = [0.25, 0.5, 1.0]
nk, n = 3, 5000
for bridge in (false, true)
    full = PL.normalsSobol(ds, nk, n, 7; bridge=bridge)
    Z = Array{Float64,3}(undef, 1000, length(ds), nk)
    for start in (0, 1000, 3000)
        PL.sobolBlock!(Z, ds, n, start, 1000, 7; bridge=bridge)
        println("bridge=$bridge start=$start max |diff| ", maximum(abs.(Z .- full[start+1:start+1000, :, :])))
    end
end
