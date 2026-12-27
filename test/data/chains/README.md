# Listed option chains

The options on ANT, SPX, NDX and QQQ on 24 December 2026, and on ANT and bitcoin (Deribit) on 23 December 2026. Read them with `test/chain_data.jl`:
```julia
using AQFED
include(joinpath(pkgdir(AQFED), "test", "chain_data.jl"))
c = loadOptionChain("spx20261224") #c.ttes, c.forwards, c.dfs, c.ys, c.vols, c.bids, c.asks
q = loadChainQuotes("spx20261224") #q[1].days, q[1].strikes, q[1].callBids, ...
```

- `quotes/<name>.csv`: bid and ask prices of the calls and puts. `days` is the number of calendar days to the expiry, with a fraction for bitcoin.
- `<name>.csv`: implied volatilities (0.2 is 20%) of the mid, bid and ask prices, against `y` = ln(K/F). `tte` is days/365, `forward` and `df` the implied
  forward and discount factor of the expiry, `listed` its number of listed strikes.

The volatilities come from the quotes as follows.
- The options are out-of-the-money, with a positive bid, a mid price above half a tick, a spread of at most half the mid price, at least two days to the expiry,
  and a strike within 3.5 at-the-money standard deviations of the forward. The strikes stop at the second consecutive one without a bid.
- SPX and NDX are European: forwards from the put-call parity, with one zero rate for the chain.
- ANT and QQQ are American: forwards of `impliedAmericanForwards`, without borrow cost, with discrete proportional dividends for QQQ and none for ANT.
  The volatilities are those of the American prices.
- The bitcoin options are European, with prices in dollars, a zero rate, and a tick of 0.0001 bitcoin (4.7 dollars).
