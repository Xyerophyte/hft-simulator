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

Every command below is `python3 python/research.py ...`, run in the container. A full day is split once into one small file per stock (`itch_split`); after that the twelve stocks on three days take about half a second per setting.

## What the development days showed

### 1. The naive strategy loses everywhere

`run baseline -- --strategy baseline --latency-us 50`

| Day | Net P&L | Shares traded | Cents per share | Stocks ahead |
| --- | --- | --- | --- | --- |
| 30 Dec 2019 | −$2,870 | 2,229,462 | −0.13 | 3 of 12 |
| 30 Oct 2019 | −$4,669 | 3,066,178 | −0.15 | 0 of 12 |
| 30 Aug 2019 | −$3,574 | 2,690,284 | −0.13 | 0 of 12 |
| All | −$11,113 | 7,985,924 | −0.14 | 3 of 36 |

Across 102,316 passive fills a share is worth +0.57 cents at the moment of the fill, rebate included, and −0.15 one second later. The mid price moves about 0.7 cents against the order within a second of nearly every fill: most fills at the best price happen while that level is being used up.

### 2. Queue position matters, but only as far as breaking even

The simulator now records, for every fill, the top of the book and the order's place in its queue just before the instant of the fill (`fills baseline`). Value of a filled share ten seconds later, in cents with the rebate, and the share of all fills in brackets:

| | 200 or fewer behind us | 201 to 500 | 501 to 1,000 | Over 1,000 |
| --- | --- | --- | --- | --- |
| At the front of the queue | −0.13 (14%) | −0.11 (9%) | −0.05 (5%) | −0.04 (3%) |
| Further back | −0.22 (20%) | −0.18 (11%) | −0.09 (6%) | −0.08 (5%) |

The remaining quarter of fills are orders left alone at their price after everything else there had gone; they are worth −0.12.

Position in the queue does what theory says: the more shares rest behind an order when it trades, the less the price follows through. But the best cell is still slightly negative. There is no state of the queue, visible before the fill, in which a passive fill at these fees is worth having.

### 3. Index moves do not give enough warning

`leadlag baseline --days 12302019` asks whether SPY or QQQ moved just before a fill, measured up to 50 microseconds before it. In the millisecond before a fill SPY had not moved for 93% of fills, and those are worth −0.15 after a second, the same as the average. The 6% of fills that did follow an index move against the order are worse (−0.19 to −0.24), so the signal is real, but it marks too few fills to change the total.

### 4. Taking instead of making is worse

`taker` tests the opposite trade: when one side of a one-tick spread is nearly empty, take what is left of it before it goes. Value per share after the $0.0030 fee, three days:

| Small side is at most | Trades | After 1 s | After 10 s | After 60 s |
| --- | --- | --- | --- | --- |
| 20% of the other side | 349,866 | −0.58 | −0.50 | −0.48 |
| 10% | 190,351 | −0.52 | −0.43 | −0.42 |
| 5% | 80,301 | −0.46 | −0.37 | −0.35 |
| 2% | 14,513 | −0.36 | −0.26 | −0.17 |

With no latency at all the last row is −0.31, −0.23, −0.15. The imbalance does predict the next move (before the fee the 2% row is worth +0.13 cents after a minute), but never by enough to pay a half-cent of spread and the fee.

### 5. A strategy built on the queue findings

`QueueMaker` (`include/hftsim/strategy/queue_maker.hpp`) quotes the same prices as the naive strategy but keeps an order only while its queue position is good: it does not join small levels, leaves a level that has shrunk, never sits alone inside the spread, keeps its place when the market moves away, and pulls an order that is about to trade without a cushion of shares behind it.

`sweep q1 --grid min-level=300,1000 front=0,200 min-behind=300,1000,3000 min-share=0,0.5,0.65 keep-ticks=0,2 -- --strategy queue --latency-us 50` ran 72 settings on the three days. None made money. The best:

| Setting | Net P&L | Shares traded | Cents per share | Stock-days ahead |
| --- | --- | --- | --- | --- |
| Naive | −$11,113 | 7,985,924 | −0.14 | 3 of 36 |
| QueueMaker, first guess (300 / 200 / 500) | −$3,112 | 1,618,096 | −0.19 | 10 of 36 |
| QueueMaker, best of 72 (1,000 / 200 / 3,000) | −$689 | 479,874 | −0.14 | 13 of 36 |

The three numbers are the smallest level worth joining, how few shares ahead counts as "about to trade", and the cushion required behind. Tuning shrinks the loss by trading less. It does not change what a traded share is worth: the best setting loses the same 0.14 cents per share as doing nothing clever. It was ahead on one of the three days (+$229 on 30 October), which is what noise around a small negative mean looks like.

### 6. Latency and the break-even rebate

| Latency | Naive, cents per share | QueueMaker best, cents per share |
| --- | --- | --- |
| 0 | −0.10 | −0.09 |
| 50 µs | −0.14 | −0.14 |
| 500 µs | −0.16 | −0.12 |
| 5 ms | −0.17 | −0.15 |

Even an infinitely fast participant loses a tenth of a cent per share. Put the other way round: the strategy would break even with a rebate of about $0.0030 per share at zero latency and $0.0034 at 50 microseconds, against the $0.0020 assumed here. For comparison, Nasdaq's fee filings from 2019 show a credit of $0.00305 per share for members providing the largest share of volume ([SEC release 34-87708](https://www.sec.gov/files/rules/sro/nasdaq/2019/34-87708.pdf)). The simulator's answer is the one a competitive market should give: a resting order is worth about what the fastest, highest-volume participant is paid for it, and nothing is left for anyone behind that.

## Frozen for the test

Written before either test day was split or read.

The development days give no reason to expect the test to pass. It is run anyway, once, because that was the rule, and because the out-of-sample number is the only one in this file that was not chosen after looking.

- Strategy: `--strategy queue --min-level 1000 --front 200 --min-behind 3000 --min-share 0 --keep-ticks 2 --max-spread 1`, the best of the 72 settings on the development days.
- Alongside: `--strategy baseline`.
- Everything else as stated in the rules: 100-share quotes, 500-share limit, 09:35 to 15:55, latencies of 50 µs, 500 µs and 5 ms, rebate $0.0020, take fee $0.0030.
- Prediction, recorded in advance: both lose money on both days, at roughly −0.14 cents per share.

## The test

Run once, on 15 November 2026, with the frozen settings: `run NAME --days 07302019 01302019 --final -- ...`. Nothing was changed afterwards.

At 50 microseconds, the headline:

| Strategy | Day | Net P&L | Shares traded | Cents per share | Stocks ahead |
| --- | --- | --- | --- | --- | --- |
| QueueMaker | 30 Jul 2019 | −$776 | 209,868 | −0.37 | 3 of 12 |
| QueueMaker | 30 Jan 2019 | −$240 | 365,682 | −0.07 | 7 of 12 |
| QueueMaker | Both | −$1,016 | 575,550 | −0.18 | 10 of 24 |
| Naive | 30 Jul 2019 | −$4,692 | 2,336,066 | −0.20 | 2 of 12 |
| Naive | 30 Jan 2019 | −$5,481 | 4,123,290 | −0.13 | 1 of 12 |
| Naive | Both | −$10,172 | 6,459,356 | −0.16 | 3 of 24 |

At the other latencies, both days together:

| Latency | QueueMaker | Naive |
| --- | --- | --- |
| 50 µs | −$1,016 (−0.18 c/share, 10 of 24 ahead) | −$10,172 (−0.16, 3 of 24) |
| 500 µs | −$1,012 (−0.14, 11 of 24) | −$12,094 (−0.18, 0 of 24) |
| 5 ms | −$725 (−0.08, 11 of 24) | −$12,323 (−0.17, 0 of 24) |

**The test fails.** Success was a positive total on each test day at 50 microseconds; QueueMaker lost on both. The prediction made beforehand held: a loss on both days for both strategies, at −0.18 and −0.16 cents per share against the −0.14 seen in development.

Reading the numbers:

- QueueMaker loses about a tenth as much money as the naive strategy because it trades about a tenth as much. Per share it is no better. That is the same picture as on the development days, so the tuning did not overfit; there was simply nothing to fit.
- Its per-share figures are noisy because its volume is small. One position in SBUX on 30 July cost $345 on 3,600 shares traded. The $119 profit on 30 January at 5 milliseconds is the same kind of noise in the other direction and should not be read as anything.
- No run on any day produced a fill that a first-in-first-out queue could not have produced.

## Conclusion

Can the market maker be made to pay? In this simulator, at these fees, on these stocks: no.

The reason is not a missing parameter. A passive fill at the best price is worth less than zero in every state of the queue that can be seen before it happens, because most fills happen as the level is being used up and the price follows. Taking instead of making is worse. The gap to breaking even is about a tenth of a cent per share with no latency at all, which is the difference between the rebate assumed here and the one the exchange paid its largest members.

What would change the answer, in order of how much each is worth:

1. **A higher rebate tier and near-zero latency together.** That gets to zero, not to a profit, and it describes a firm, not a strategy.
2. **Information this feed does not carry.** Quotes on the other exchanges and in index futures move first. The one cross-market signal that could be tested here (SPY and QQQ on Nasdaq's own book) was real but too rare.
3. **A better forecast from the same book.** Only the top level and the order's own queue position were used. Depth beyond the touch and the order flow of the last few seconds were not, and are the obvious next inputs. The break-even gap is small enough that a modest forecast would matter, and large enough that none has been shown.

What was not done: no model combining several signals, no stocks with wider spreads where quoting inside the spread is possible, and the two reserve days (27 March 2019, 30 January 2020) have not been downloaded, so a further out-of-sample test remains available for whatever is tried next.
