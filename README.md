# hftsim

An order-by-order limit order book and market-making backtester for Nasdaq TotalView-ITCH 5.0, in C++20.

It reads Nasdaq's binary feed, rebuilds every order book with each order's exact place in its queue, and replays one stock against a market-making strategy. Fills are decided by queue position, not by price touching, and orders take effect only after a configurable latency. Every result is split into the spread earned, the inventory gain or loss, and fees.

Run on one full day of real Nasdaq data (30 December 2019, 268.7 million messages):

- **Correct.** Every book is rebuilt with zero anomalies, all 118.6 million orders are accounted for by the end of the day, and the closing auction price it reconstructs for AAPL, $291.52, matches the published close.
- **Fast.** 100 ns per message to parse and update the book with 1.8 million orders live; 9 ns to parse alone.
- **Honest.** The strategy loses money. The decomposition shows why, and the losses grow with latency. A follow-up study on twelve stocks and five days, with two days held back for a single test, looked for a version that does not, and found none.

## What is in here

| Part | What it does |
| --- | --- |
| ITCH parser | Decodes all 23 message types. Each message's layout is declared once and used for decoding, encoding and a compile-time size check. |
| Order book | Full depth for every stock, FIFO queues at every price, built on a pooled order store and a purpose-built hash index. |
| Simulator | Event-driven replay with exact queue position, latency on orders and cancels, post-only and immediate-or-cancel orders, maker and taker fees. |
| Strategy | An inventory-aware market maker (microprice fair value, inventory skew) and a naive baseline to compare it with. |
| Analysis | P&L decomposition, markouts at 1, 10 and 60 seconds, queue statistics, latency sweeps; charts and a Markdown report. |
| Tests | 115 test cases, including differential tests against reference implementations. Run in Release, in Debug and under sanitizers. |

[DESIGN.md](DESIGN.md) explains how each part works, why it is built that way, what the simulation gets wrong, and two things the real data taught that synthetic data could not.

## Results on real data

One trading day, four stocks, quotes of 100 shares, a position limit of 500 shares, a maker rebate of $0.0020 and a taker fee of $0.0030 per share. One day is an anecdote, not evidence; the [strategy study](#can-it-be-made-to-pay) further down uses more.

### A naive market maker loses to adverse selection

The baseline strategy always joins the best bid and the best offer. On INTC it earned $890 of spread and $503 of rebates, and lost $1,867 on inventory: the positions it was given moved against it.

![INTC baseline: P&L and its sources](docs/img/intc_baseline_pnl.png)

The same thing, fill by fill: at the moment of a fill the baseline is about a third of a cent per share ahead of the mid price. One second later it is a third of a cent behind.

| Stock | Edge at the fill | After 1 s | After 10 s | After 60 s |
| --- | --- | --- | --- | --- |
| INTC | +0.35 | −0.33 | −0.29 | −0.39 |
| AMD | +0.35 | −0.41 | −0.42 | −0.47 |
| MSFT | +0.30 | −0.30 | −0.40 | −0.37 |
| AAPL | +0.69 | −0.87 | −1.11 | −0.81 |

Baseline strategy, maker fills, cents per share against the mid price.

### The smarter strategy loses less, mostly by trading less

The skewed strategy leans its quotes with the order book's imbalance and with its own inventory. Once the price has moved its fills are no better per share than the baseline's, but it steps out of the way far more often.

| Stock | Strategy | Net P&L | Spread capture | Inventory | Rebates less fees | Shares filled passively |
| --- | --- | --- | --- | --- | --- | --- |
| INTC | Baseline | −$474 | $890 | −$1,867 | $503 | 252,120 |
| INTC | Skewed | −$27 | $45 | −$94 | $21 | 10,745 |
| AMD | Baseline | −$1,137 | $1,702 | −$3,810 | $971 | 485,593 |
| AMD | Skewed | −$119 | $279 | −$527 | $128 | 64,083 |
| MSFT | Baseline | −$1,125 | $1,670 | −$3,899 | $1,104 | 552,724 |
| MSFT | Skewed | −$188 | $386 | −$739 | $164 | 82,090 |
| AAPL | Baseline | −$3,096 | $3,432 | −$7,521 | $993 | 496,959 |
| AAPL | Skewed | −$2,857 | $3,176 | −$6,720 | $686 | 343,223 |

Both at 50 microseconds of latency.

![INTC: what a fill is worth afterwards, baseline against skewed](docs/img/intc_markouts.png)

### Latency costs money

Net P&L of the skewed strategy as the delay between deciding and the order reaching the exchange grows:

| Stock | 0 | 50 µs | 500 µs | 5 ms | 50 ms |
| --- | --- | --- | --- | --- | --- |
| INTC | $35 | −$27 | −$49 | −$114 | −$80 |
| AMD | −$114 | −$119 | −$408 | −$610 | −$556 |
| MSFT | −$138 | −$188 | −$430 | −$496 | −$795 |
| AAPL | −$2,160 | −$2,857 | −$3,879 | −$5,932 | −$7,194 |

![MSFT: net P&L by latency](docs/img/msft_latency.png)

A slower participant's cancels arrive after the fills they were meant to prevent, and its quotes rest at stale prices for longer.

### Can it be made to pay?

No, and the attempt is written up in [docs/strategy_research.md](docs/strategy_research.md). The rules were fixed before any new data was opened: twelve stocks whose spread is pinned at one cent, chosen from one day by a written rule; three days to develop on; two days held back and run once.

On the development days every passive fill was traced back to the state of the book just before it. A fill is worth more the more shares are still resting behind the order, but the best case is break-even, not a profit:

| Order's place when it traded | 200 or fewer behind | 201 to 500 | 501 to 1,000 | Over 1,000 |
| --- | --- | --- | --- | --- |
| At the front of its queue | −0.13 | −0.11 | −0.05 | −0.04 |
| Further back | −0.22 | −0.18 | −0.09 | −0.08 |

Cents per share ten seconds after the fill, rebate included; 102,316 fills over three days.

A strategy built on that (`--strategy queue`: hold an order only while its queue position is good) was tuned on the three development days and then run once on the two it had never seen:

| Strategy | Net P&L, two test days | Shares traded | Cents per share | Stock-days ahead |
| --- | --- | --- | --- | --- |
| Naive | −$10,172 | 6,459,356 | −0.16 | 3 of 24 |
| Queue-aware, frozen | −$1,016 | 575,550 | −0.18 | 10 of 24 |

It loses a tenth as much by trading a tenth as much. A share it trades is worth no more. Taking liquidity instead was worse, and moves in SPY and QQQ gave too little warning to help. The break-even rebate works out at about $0.0030 per share with no latency at all, against the $0.0020 assumed, which is roughly what Nasdaq paid its largest members that year. The simulator gives the answer a competitive market should.

### Performance

Measured in a Linux container on an Intel Core Ultra 7 155H laptop, GCC 13, `-O3 -march=native`, one core.

| Measurement | Result |
| --- | --- |
| Parse only | 9 ns per message (114 million messages per second) |
| Parse and update every book, real data, 1.8 million orders live | 100 ns per message (10 million per second) |
| The same without prefetching | 156 ns per message |
| Per-message latency, real data | p50 95 ns, p99 492 ns, p99.9 857 ns |
| Whole day from disk, every book rebuilt | 33 seconds for 268.7 million messages |
| Order index against `std::unordered_map`, one million live orders | 104 ns against 544 ns per look up, erase and insert |

Real data is three times slower per message than a small synthetic feed, because with millions of orders live almost every lookup misses the CPU cache. Prefetching the memory each upcoming message will need takes 34 to 43 percent off, in every paired run. [DESIGN.md](DESIGN.md#8-performance) has the full account, including the point at which the compiler silently deleted that optimisation.

## Quick start

Everything runs in a Linux container, so the only requirement is Docker.

Build the toolchain image (once):

```bash
docker compose build
```

Build the project and run the tests:

```bash
docker compose run --rm dev scripts/test.sh
```

Run the whole pipeline on synthetic data (generate, parse, rebuild books, backtest, report):

```bash
docker compose run --rm dev scripts/demo.sh
```

The demo writes charts and reports to `results/synthetic/`. Synthetic data is random order flow for checking the machinery; its P&L means nothing.

To run the tests in every configuration (Release, Debug, and Debug with AddressSanitizer and UndefinedBehaviorSanitizer):

```bash
docker compose run --rm dev scripts/test.sh all
```

Build trees live in a Docker volume mounted at `/build`, and market data in one mounted at `/data`, so neither ends up in the source folder.

## Running on real Nasdaq data

Nasdaq publishes sample days of the full feed at <https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/>. They are 3.5 to 5.6 GB each, compressed.

Download one day into the data volume, verify it and unpack it. Nasdaq's server limits each connection to roughly half a megabyte per second, so the script fetches the file as parallel byte ranges:

```bash
docker compose run --rm dev scripts/download_itch.sh 12302019.NASDAQ_ITCH50 --connections 12 --unpack
```

Run the whole analysis for a list of stocks: statistics for the file, a rebuild of every book, and for each stock a latency sweep, the baseline for comparison, and reports with charts in `results/`:

```bash
docker compose run --rm dev scripts/real.sh /data/12302019.NASDAQ_ITCH50 INTC AMD MSFT AAPL
```

Or run one step by hand, for example a single backtest and its report:

```bash
docker compose run --rm dev /build/release/backtest /data/12302019.NASDAQ_ITCH50 --symbol INTC --out results/intc --latency-us 0,50,500,5000
```

```bash
docker compose run --rm dev python3 python/report.py results/intc
```

Every tool also reads the compressed file through a pipe (`gzip -dc FILE.gz | tool - ...`), which saves the disk space of the unpacked copy at the price of decompressing on every run.

## Tools

All tools print their options with `--help`.

| Tool | Purpose |
| --- | --- |
| `itch_stats FILE [--books] [--top N]` | Message counts by type and parsing throughput; with `--books`, rebuilds every order book and reports anomalies; with `--top`, lists the most active stocks. |
| `book_replay FILE --symbol SYM` | Rebuilds one stock's book: auction prices, top-of-book statistics, optional CSV of every best bid/offer change, optional depth snapshot at a given time. |
| `backtest FILE --symbol SYM --out DIR` | Runs a strategy (`--strategy skewed`, `baseline` or `queue`). Writes `summary.json`, `fills.csv` and `pnl.csv`. Several latencies can be swept in one pass over the file. |
| `itch_split FILE --symbols A,B --out DIR` | Copies chosen stocks out of a day's file, one small ITCH file each, so repeated backtests take a fraction of a second. |
| `itch_gen --out FILE` | Writes a synthetic ITCH file, reproducible from a seed. |
| `bench_replay` | Throughput and per-message latency of the parser and book, on data held in memory, with and without prefetching, run in alternating pairs. |
| `bench_micro` | Micro-benchmarks of the hash index and the price ladder against their standard-library alternatives. |
| `python/report.py DIR...` | Charts and a Markdown report from one or more runs. |
| `python/research.py` | Batch runs over a fixed set of stocks and days: P&L tables, parameter sweeps, and studies of what the book looked like before each fill. |
| `scripts/pick_universe.sh FILE` | Chooses the stocks for the strategy research from one day, by a written rule. |
| `scripts/sweep_prefetch.sh FILE` | Compares prefetch distances with interleaved runs, so a drifting machine cannot bias the result. |

`FILE` may be `-` to read from standard input.

## How fills are decided

A backtester that fills a passive order whenever the price touches it will report profits that do not exist. This one tracks the queue.

Because ITCH reports every individual order, each real order has a known arrival sequence. When a simulated order joins the book it records where it stands, and from then on:

- a real order **ahead** of it trading or cancelling only shortens the queue;
- a real order **behind** it trading means the aggressor would have reached it first, so it fills;
- a trade at a **worse price** means the aggressor traded through it, so it fills;
- a real order **arriving across** it would have traded with it, so it fills.

"Price" here is the price the trade happened at, which Nasdaq reports separately when an order is displayed at one price but ranked at a better one. Getting that wrong was a real bug, found only on real data: it credited fills that could not have happened. The simulator now counts any fill that a first-in-first-out queue could not have produced, and that count is zero for every run above.

Orders and cancels take effect one latency after the decision. In that time a post-only order can become unplaceable and a cancel can arrive after the fill it was meant to prevent.

Full detail, and the list of simplifications with the direction each one biases the results, is in [DESIGN.md](DESIGN.md).

## Limitations

- **Few days.** The first set of results is one day and four stocks, which is an anecdote. The strategy study uses five days and twelve stocks, which is better and still small.
- **No market impact.** The replayed market does not react to the simulated orders.
- **One venue.** Only Nasdaq's book is modelled; US equities trade on many exchanges.
- **Flat fees**, no hidden liquidity, instant order acknowledgements.
- **Simple signals.** The strategies use the top of the book and their own queue position. Depth beyond the best prices and recent order flow are not used.

## Layout

```
include/hftsim/   library headers: itch/ (parser), book/ (order book), sim/ (simulator), strategy/
src/              library sources
apps/             command-line tools
tests/            unit, differential and end-to-end tests (Catch2)
bench/            benchmarks
python/           report.py: charts and Markdown report
scripts/          build, test, demo, data download, real-data run
docs/             strategy_research.md, and img/ with the charts shown in this file
```

## Licence

MIT. See [LICENSE](LICENSE).
