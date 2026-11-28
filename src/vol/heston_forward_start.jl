using CharFuncPricing, Distributions
export priceForwardStartHeston

"""
    priceForwardStartHeston(params, tStart, τ, ks; nBins=2000, nCos=2048, lCos=16)

Undiscounted prices E[(S(tStart+τ)/S(tStart) - k)⁺] of forward-start calls under the Heston model `params`
(a `CharFuncPricing.HestonParams`), with zero rates and dividends.

The return over [tStart, tStart+τ] depends on the past only through the variance v(tStart), whose law is a scaled
non-central chi-square. The price is the average of Heston vanilla prices of maturity τ, initial variance v(tStart) and
forward 1, over `nBins` equal-probability bins of v(tStart) (mid quantiles), each priced by the COS method.
"""
function priceForwardStartHeston(params::CharFuncPricing.HestonParams{T}, tStart, τ, ks::AbstractVector; nBins::Int=2000, nCos::Int=2048, lCos=16) where {T}
    κ, θ, σ = params.κ, params.θ, params.σ
    prices = zeros(T, length(ks))
    variances = if tStart <= 0
        [params.v0]
    else
        c = σ^2 * (1 - exp(-κ * tStart)) / (4κ)
        law = NoncentralChisq(4κ * θ / σ^2, 4κ * exp(-κ * tStart) * params.v0 / (σ^2 * (1 - exp(-κ * tStart))))
        [c * quantile(law, q) for q in ((1:nBins) .- 0.5) ./ nBins]
    end
    for v in variances
        pricer = CharFuncPricing.makeCosCharFuncPricer(CharFuncPricing.DefaultCharFunc(CharFuncPricing.HestonParams(v, κ, θ, params.ρ, σ)), τ, nCos, lCos)
        for (l, k) in enumerate(ks)
            #out-of-the-money option for accuracy, call by parity below the forward
            prices[l] += k < 1 ? CharFuncPricing.priceEuropean(pricer, false, k, one(T), τ, one(T)) + 1 - k :
                         CharFuncPricing.priceEuropean(pricer, true, k, one(T), τ, one(T))
        end
    end
    return prices ./ length(variances)
end
