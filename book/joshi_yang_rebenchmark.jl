using AQFED, CharFuncPricing, Statistics, Printf, Random
include(joinpath(@__DIR__, "BookTools.jl"))
using .BookTools
include(joinpath(@__DIR__, "ch09_charfunc_tables.jl"))

# Stratified deterministic sample: 100 evenly spaced parameter tuples per maturity.
sets0=alBenchmarkSets(); options=alBenchmarkOptions(); Random.seed!(5489)
sampled=NTuple{6,Float64}[]
for t in AL_MATURITIES
 s=filter(x->x[1]==t,sets0)
 append!(sampled,s[sort(randperm(length(s))[1:100])])
end
N,M=length(sampled),length(options)
refs=zeros(N,M); deltas=zeros(N,M)
for (i,s) in enumerate(sampled)
 t=s[1]; cf=alCharFunc(s); rp=ALCharFuncPricer(cf;n=2000)
 vatm=CharFuncPricing.computeControlVariance(cf,t,FullControlVariance()); sv=sqrt(max(vatm,0)*t)
 for (j,(f,k)) in enumerate(options)
  refs[i,j]=CharFuncPricing.priceEuropean(rp,false,k,f,t,1.0)
  d1=log(f/k)/sv+sv/2
  deltas[i,j]=CharFuncPricing.normcdf(-d1) # absolute put delta
 end
end
methods=[
 "AL-200" => ((c,t)->ALCharFuncPricer(c;n=200)),
 "COS-200-L8" => ((c,t)->makeCosCharFuncPricer(c,t,200,8)),
 "COS-adaptive" => ((c,t)->makeCosCharFuncPricer(c,t,8)),
 "JY-64-unscaled" => ((c,t)->JoshiYangCharFuncPricer(c,t;n=64,isScaled=false)),
 "JY-128-unscaled" => ((c,t)->JoshiYangCharFuncPricer(c,t;n=128,isScaled=false)),
 "JY-128-scaled" => ((c,t)->JoshiYangCharFuncPricer(c,t;n=128,isScaled=true)),
 "FCC-1e-9" => ((c,t)->FCCCharFuncPricer(c,t;qTol=1e-9)),
]
# Warm all methods on the first parameter set, including compilation.
for (_,make) in methods
 c=alCharFunc(first(sampled)); t=first(sampled)[1]; p=make(c,t)
 for (f,k) in options; CharFuncPricing.priceEuropean(p,false,k,f,t,1.0); end
end
# Three full timed passes; report median per-method build+price time.
results=Dict{String,Matrix{Float64}}(); timings=Dict{String,Vector{Float64}}()
for (name,make) in methods
 trialtimes=Float64[]; vals=zeros(N,M)
 for rep=1:3
  elapsed=@elapsed for (i,s) in enumerate(sampled)
   t=s[1]; pr=make(alCharFunc(s),t)
   for (j,(f,k)) in enumerate(options); vals[i,j]=CharFuncPricing.priceEuropean(pr,false,k,f,t,1.0); end
  end
  push!(trialtimes,elapsed)
 end
 results[name]=copy(vals); timings[name]=trialtimes
end
println("SUMMARY,method,n,median_seconds,seconds_per_7800,rmse_abs_price,max_abs_price")
for (name,_) in methods
 e=abs.(results[name].-refs)
 @printf("SUMMARY,%s,%d,%.8g,%.8g,%.8g,%.8g\n",name,N*M,median(timings[name]),median(timings[name]),sqrt(mean(abs2,e)),maximum(e))
end
println("BUCKET,method,delta_lo,delta_hi,n,rmse_abs_price,rmse_normalized_by_forward,max_abs_price")
buckets=[(0.0,0.001),(0.001,0.01),(0.01,0.1),(0.1,0.9),(0.9,0.99),(0.99,0.999),(0.999,1.0000001)]
for (lo,hi) in buckets
 ix=findall(d->lo<=d<hi,deltas)
 for (name,_) in methods
  e=abs.(results[name].-refs); en=e ./ repeat(reshape([o[1] for o in options],1,:),N,1)
  ee=e[ix]; enn=en[ix]
  @printf("BUCKET,%s,%.4g,%.4g,%d,%.8g,%.8g,%.8g\n",name,lo,hi,length(ix),sqrt(mean(abs2,ee)),sqrt(mean(abs2,enn)),maximum(ee))
 end
end
println("MATURITY,method,t,n,rmse_abs_price,rmse_normalized_by_forward,max_abs_price")
for t in AL_MATURITIES
 rows=findall(s->s[1]==t,sampled)
 for (name,_) in methods
  e=abs.(results[name][rows,:].-refs[rows,:]); en=e ./ repeat(reshape([o[1] for o in options],1,:),length(rows),1)
  @printf("MATURITY,%s,%.8g,%d,%.8g,%.8g,%.8g\n",name,t,length(rows)*M,sqrt(mean(abs2,e)),sqrt(mean(abs2,en)),maximum(e))
 end
end
for name in ("COS-200-L8","JY-64-unscaled","JY-128-unscaled","JY-128-scaled")
 e=abs.(results[name].-refs); idx=argmax(e); i,j=Tuple(idx); @printf("WORST,%s,err=%.9g,t=%.6g,v0=%.6g,theta=%.6g,kappa=%.6g,sigma=%.6g,rho=%.6g,F=%.6g,K=%.6g,delta=%.6g,ref=%.12g,price=%.12g\n",name,e[i,j],sampled[i]...,options[j]...,deltas[i,j],refs[i,j],results[name][i,j])
end
for (lo,hi,label) in ((0.0,1.00001,"all"),(0.001,0.999,"delta_0.1_to_99.9"),(0.01,0.99,"delta_1_to_99"))
 mask=(deltas .>= lo) .& (deltas .<= hi); nopt=count(mask)
 # warm one entire parameter set
 cf=alCharFunc(first(sampled)); pr=ALCharFuncPricer(cf;n=200)
 for j in 1:M; mask[1,j] && CharFuncPricing.priceEuropean(pr,false,options[j][2],options[j][1],sampled[1][1],1.0); end
 times=Float64[]
 for rep=1:3
  elapsed=@elapsed begin
   for (i,s) in enumerate(sampled)
    t=s[1]; rp=ALCharFuncPricer(alCharFunc(s);n=200)
    for j in 1:M
     if mask[i,j]; CharFuncPricing.priceEuropean(rp,false,options[j][2],options[j][1],t,1.0); end
    end
   end
  end
  push!(times,elapsed)
 end
 @printf("ALFILTER,%s,%d,%.8g,%.8g\n",label,nopt,median(times),nopt/median(times))
end
