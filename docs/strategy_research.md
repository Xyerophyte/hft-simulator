# Strategy research: can the market maker be made to pay?

This file is the lab notebook for one question. The rules in the first section were written on 15 November 2026, before any of the new days had been opened, and are not edited afterwards. Results are added below them.

## Rules, fixed in advance

**Question.** With the simulator as it is (exact queue position, latency, a $0.0020 rebate and a $0.0030 take fee per share), is there a passive strategy that makes money after fees on days it was not designed on?

**Starting point.** On 30 December 2019 the naive strategy, which always joins the best bid and offer, ends 0.1 to 0.2 cents per share short of breakeven on INTC, MSFT and AMD once the rebate is counted. It earns about 0.55 cents at the fill and gives back about 0.7 within a second.

**Days.** Nasdaq publishes seven sample days from January 2019 to January 2020. They are assigned as follows, by date and before looking at any of them except the first:

| Role | Days |
| --- | --- |
| Development: anything may be looked at, measured and tuned here | 30 Dec 2019 (already examined), 30 Oct 2019, 30 Aug 2019 |
| Test: run once, with everything frozen | 30 Jul 2019, 30 Jan 2019 |
| Not downloaded, kept in reserve for a second test | 27 Mar 2019, 30 Jan 2020 |

**Stocks.** Chosen by a rule applied to 30 December 2019 only: among the 80 most active securities on Nasdaq's book that day, keep those that are not exchange-traded products, trade above $5, and spend at least 90% of quoted time at a one-cent spread; take the 12 most active of those. The list is then fixed for every other day.

The one-cent rule is deliberate. In a stock whose spread is pinned at one tick the queue is long and a place in it is worth something. In a stock with a wide spread (AAPL lost the most) a passive order is simply the first thing to be hit.

**What may be tuned.** The strategy's rules and parameters, on the development days only. One set of parameters for all stocks; nothing is fitted per stock or per day.

**What may not change after looking at the test days.** Anything.

**Simulation settings for the test.** Quotes of 100 shares, position limit 500 shares, trading from 09:35 to 15:55 with the position closed at the end, 50 microseconds of latency for the headline figure, with 500 microseconds and 5 milliseconds reported next to it.

**What counts as success.** Net P&L after fees, summed over the 12 stocks, is positive on each of the two test days at 50 microseconds. Reported alongside, whatever the outcome: the number of stock-days that were positive out of 24, net P&L per share traded, the same strategy's result on the development days (so the size of the overfitting is visible), and the naive strategy on the same stocks and days.

**What success would not mean.** The simulator has no market impact, models one exchange and charges flat fees. A positive result here is a result about this simulator. It is not evidence that the strategy would make money if traded, and nothing in this file is a recommendation to trade.

## The stocks

`scripts/pick_universe.sh` applied the rule to 30 December 2019 and chose, in order of activity:

AMD, MU, INTC, CSCO, XOM, SBUX, BAC, WFC, CMCSA, GOLD, AAL, HAL.

Two details of the rule had to be settled when it was first run, before any strategy result existed. "Not an exchange-traded product" uses the feed's ETP flag and also drops issue class Q, because the flag does not mark exchange-traded notes such as VXX. "Trades above $5" uses the best bid at noon, because stocks listed on other exchanges have no closing auction on Nasdaq. MSFT and AAPL, which the README's results use, are out: they spend 78% and 13% of the day at a one-cent spread.
