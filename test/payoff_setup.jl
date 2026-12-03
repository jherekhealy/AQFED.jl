# Common imports of the payoff language tests (AQFED.PathLib: rules on one path).
using AQFED, Test, Statistics
import AQFED.MonteCarlo as MC
import AQFED.PathLib as NL
using AQFED.PathLib: Book, priceBook, priceBookStats, newBlock, fillBook!, evalAny, singleAssetBook, basketBook,
    bookGradient, dslCliquetPricer, hestonGen, lvGen, Digital, Logistic
