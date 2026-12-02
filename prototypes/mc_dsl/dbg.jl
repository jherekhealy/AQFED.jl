include(joinpath(@__DIR__, "mcdsl.jl"))
using .MCDSL
detModel = HoLeeEquity(100.0, 0.2, 0.0, 0.03, 0.0)
try
    println(price(vanilla(strike=105.0, T=1.0), detModel, 2000))
catch e
    showerror(stdout, e, catch_backtrace())
end
