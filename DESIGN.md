# Design

This document explains how the system works and why each part is built the way it is. It is written so that every decision can be defended, including the ones that are simplifications and the ones that turned out to be wrong.

## Contents

1. [The pipeline](#1-the-pipeline)
2. [Parsing ITCH](#2-parsing-itch)
3. [The order book](#3-the-order-book)
4. [The simulator](#4-the-simulator)
5. [The strategy](#5-the-strategy)
6. [What the simulation gets wrong](#6-what-the-simulation-gets-wrong)
7. [Testing](#7-testing)
8. [Performance](#8-performance)
9. [What real data taught](#9-what-real-data-taught)
10. [What comes next](#10-what-comes-next)

## 1. The pipeline

```mermaid
flowchart LR
    F[ITCH 5.0 file] --> P[Parser]
    P --> B[Order book builder]
    B --> S[Simulator]
    S <--> M[Strategy]
    S --> R[summary.json, fills.csv, pnl.csv]
    R --> Y[report.py: charts and tables]
```

Nasdaq's TotalView-ITCH feed is *market-by-order*: it reports every individual order being added, executed, cancelled or replaced, not just price levels. Replaying it rebuilds the complete book, including the position of every order in every queue. That is what makes an honest market-making backtest possible, because whether a passive order fills depends on where it sits in the queue.

Everything on the hot path is C++20 with no dependencies beyond the standard library. Prices are integers everywhere (ITCH's native 1/10,000 dollar); floating point appears only in reporting and in the strategy's fair-value arithmetic.

## 2. Parsing ITCH

**Format.** Nasdaq's files are a stream of messages, each preceded by a two-byte big-endian length. Every message starts with a one-byte type, a two-byte stock locate (a per-day integer id for the stock), a tracking number and a six-byte timestamp in nanoseconds since midnight. All 23 message types of ITCH 5.0 are decoded.

**One layout definition per message.** Each message struct lists its fields once, in wire order, in a `fields()` function ([messages.hpp](include/hftsim/itch/messages.hpp)). Passing a different "archive" object to that function produces three things ([wire.hpp](include/hftsim/itch/wire.hpp)):

- a decoder (reads big-endian bytes into the struct),
- an encoder (writes the struct back out, used by tests and the synthetic generator),
- the layout's size, evaluated at compile time and checked with `static_assert` against the size in the specification.

A decoder and an encoder written separately can disagree without either being obviously wrong. Here they cannot, and a field with the wrong width fails the build.

Because a shared layout makes round-trip tests blind to a mistake both directions share, the tests also decode *golden bytes*: messages written out by hand from the specification's offset tables.

**Static dispatch.** `parse()` is a function template over the handler type. Dispatch is one `switch` on the type byte, and each `handler.on(msg)` call is resolved at compile time and inlined. There are no virtual calls, and a handler that ignores a message type pays nothing for it, because the compiler can see that the decoded fields are unused. Decoding alone runs at about 9 ns per message.

**No undefined behaviour in the byte handling.** Fields are read with `memcpy` and a byte swap, never by casting a byte pointer to a struct pointer. The compiler turns that into a single load and a `bswap`/`movbe`, so it costs nothing, and there are no alignment or aliasing assumptions.

**Streaming.** [`StreamReader`](include/hftsim/itch/reader.hpp) reads fixed-size chunks and carries a partial trailing message over to the next chunk, so memory use is constant whatever the file size. It needs only a `FILE*`, so a compressed file is read through a pipe (`gzip -dc file.gz | tool -`).

**Lookahead.** The parser's [`Cursor`](include/hftsim/itch/parser.hpp) can read a few messages ahead of the one it is dispatching and tell the handler which orders are coming, so the handler can start fetching their memory. Section 8 explains why this matters and what it gains.

**Bad input.** A message with an unknown type, or a known type with the wrong length, is counted and skipped. The length prefix keeps the stream in step regardless of content.

## 3. The order book

The book has three parts: storage for orders, an index from order reference to order, and the price levels of each stock ([book/](include/hftsim/book)).

### Order storage

All resting orders live in one vector and refer to each other by 32-bit index, not by pointer ([order_pool.hpp](include/hftsim/book/order_pool.hpp)). A node is exactly 32 bytes, two to a cache line:

| Field | Bytes | Purpose |
| --- | --- | --- |
| `seq` | 8 | arrival sequence: lower means earlier, so ahead in the queue |
| `price`, `qty` | 4 + 4 | |
| `prev`, `next` | 4 + 4 | neighbours in the price level's queue |
| `locate`, `side` | 2 + 1 | which book, which side |

Indices instead of pointers halve the size of the links and let the vector grow without invalidating anything. Freed nodes go onto a free list threaded through the `next` field, so after warm-up no message causes a heap allocation.

### The order-reference index

Every execute, cancel, delete and replace message identifies its order by a 64-bit reference number, so the lookup from reference to node is the hottest operation in the book. [`FlatMap64`](include/hftsim/flat_map.hpp) is an open-addressing hash table built for exactly this:

- **One flat array, linear probing.** A lookup normally touches one cache line. `std::unordered_map` allocates a node per element and follows a pointer per lookup.
- **Fibonacci hashing** (multiply by 2^64/φ, keep the high bits). ITCH references are nearly sequential, which would cluster badly under a plain mask; the multiply spreads them.
- **Deletion by backward shift**, not tombstones. An order book inserts and erases constantly. Tombstones would accumulate and lengthen every probe; backward shift restores the table to the state it would have had if the erased key had never been inserted.
- **Load factor at most one half.**

Measured against `std::unordered_map` on a workload of look up, erase, insert with a fixed number of live orders, it is slightly ahead at a thousand live orders and about five times faster at one to four million, which is where a full market sits (section 8).

### Price levels

Each side of each book is a `std::vector<Level>` sorted from the worst price to the best, so the touch is the last element ([order_book.hpp](include/hftsim/book/order_book.hpp)). Within a level, orders form a doubly linked FIFO queue threaded through the pool, so a cancel from the middle of a queue is O(1).

Finding a level counts, without branching, how many of the last eight levels are at or better than the target price; if the answer is fewer than eight, that count is the position. Otherwise it binary-searches the rest. The first version used a loop with an early exit and was no faster than `std::map`: which level an order hits is close to random, so the exit branch mispredicted on almost every call. The branch-free version is 11 to 21 percent faster than `std::map` on the same workload.

That is a modest gain and worth stating plainly: **the ladder container is not where the time goes.** With the same order storage and index, a `std::map` ladder is within about 20 percent. The dominant cost in any order-by-order book is the random memory access to the hash slot and the order node. The sorted vector is kept because it is simple, gives the best price in O(1) with no pointer chase, and keeps the levels near the touch contiguous.

### Memory

Both the order store and the index are allocated through [`HugePageAllocator`](include/hftsim/util/huge_page_allocator.hpp), which asks the kernel for 2 MB pages once a block is large enough. At full-market size the two structures are over 100 MB and accessed at random; with ordinary 4 KB pages that is far more pages than the CPU's translation cache holds, so many accesses pay for a page-table walk before the data can be fetched. The request is advisory and can be switched off with `HFTSIM_HUGE_PAGES=0`, which is how its effect is measured.

### Bad input never corrupts a book

Events for unknown orders, duplicate references, zero-share orders and executions larger than the order are counted in `BookBuilder::Stats` and ignored or clamped. On the real feed all four counters are zero across 268.7 million messages, which is itself strong evidence that the book is being built correctly.

### Alternatives considered

- **Price-indexed array** (level = array slot at `(price - base) / tick`). O(1) with no search, and the fastest design for one liquid stock. Rejected for now because ITCH carries about 8,900 stocks with prices from under a dollar to hundreds of thousands, so each book would need its own window and a fallback for prices outside it.
- **`std::map` levels and `std::unordered_map` index.** The obvious first version. It is the reference implementation the differential test compares against.

## 4. The simulator

[`Simulator`](include/hftsim/sim/simulator.hpp) backtests one strategy trading one stock. It is itself an ITCH handler. For each message of the traded stock it does four things, in this order:

1. **Advance time.** Deliver anything of ours that is due before this message: orders and cancels arriving at the exchange, markout samples, P&L snapshots, the start and end of trading.
2. **Work out what the message means for our resting orders** (the fill rules below), using the book as it stood just before the message.
3. **Apply the message** to the book.
4. **Call the strategy**, which sees the updated book and may send orders or cancels.

The strategy only ever has access to state up to the current message, so look-ahead is impossible by construction rather than by care.

### How our orders get filled

Our orders are not in the historical data, so fills must be inferred. Most backtesters either fill a passive order the moment the price touches it (far too generous: it ignores the queue) or estimate queue position from level sizes (necessary with price-level data, but a guess). With order-by-order data neither is needed. Every real order has an arrival sequence. When our order reaches the book we record the next sequence number: every real order with a lower number is ahead of us and every later one is behind. From there the rules are exact:

| Market event | What it means for our resting order |
| --- | --- |
| A real order **ahead** of us at our price trades or is cancelled | The queue in front of us shrinks. No fill. |
| A real order **behind** us at our price trades | The aggressor would have reached us first. We fill, up to the executed quantity. |
| A trade happens at a **worse** price than ours | The aggressor traded through our price. We fill, up to the executed quantity. |
| A real order is **added on the other side** at a price that crosses ours | It would have traded with us instead of resting. We fill, up to its size, at our price. |

"Price" in these rules is the price the trade happened at. Usually that is the resting order's displayed price, but not always: Nasdaq displays some orders at one price while ranking them at a more aggressive one, and reports the price they actually trade at separately. A trade at a better price than ours says nothing about the queue at our price, and must not fill us. Section 9 describes how real data exposed a first version that got this wrong.

Fills are capped by the volume that actually traded, and when several of our orders are eligible they are filled in exchange priority (best price, then arrival) and never share the same shares. Executions flagged non-printable are auction crosses, not continuous trading; they move the queue but never fill us.

**A built-in check.** The simulator counts every maker fill that happens while orders that were ahead of us are still resting. A first-in-first-out queue cannot produce one, so the count must be zero, and it is, for every run on real data. If the feed ever does something the rules do not model, this is where it shows.

### Latency

A strategy decides using the book at event time *t*. Its order or cancel takes effect at *t* + latency. One figure stands for the whole loop: market data reaching us, the decision, and the order reaching the exchange. By then:

- the book may have moved, so a post-only order may be **rejected** because it would now cross;
- a cancel may arrive **after** the order it was meant to pull has been filled (counted as a late cancel).

An action due at time *T* takes effect after every market message stamped at or before *T*. Ties go to the market, so even with zero latency an order cannot overtake events carrying the timestamp it reacted to.

### Order types and fees

- **Post-only** orders rest in the book and are rejected if they would trade on arrival, against the market or against one of our own orders.
- **Immediate-or-cancel** orders trade against displayed liquidity up to their limit; the remainder is cancelled. They are used to close the position at the end of the session.

Fees are per share: a maker rebate (default −$0.0020) and a taker fee (default $0.0030), both configurable. These are in the range of Nasdaq's published schedule but are assumptions, not a model of fee tiers.

### P&L accounting

Position, cash and both P&L components are kept in integers. Two quantities are tracked as events happen:

- **Spread capture.** On each fill, `quantity × (mid − price)` for a buy and the reverse for a sell: the edge against the mid at that instant. Buying at the bid in a one-cent market captures half a cent a share.
- **Inventory P&L.** Whenever the mid moves, `position × change in mid`.

These add up exactly to the mark-to-mid value of the book (`cash + position × mid`), and the tests assert that identity in integers after every scenario and at every snapshot. Net P&L is that sum less fees. The split is the point: a market maker earns spread and rebates and gives some back through inventory, and a result that cannot be decomposed cannot be trusted.

**Markouts.** For each fill the simulator records the mid at the fill and again 1, 10 and 60 seconds later. `side × (mid later − fill price)` per share is what the fill turned out to be worth. If that falls as the horizon lengthens, fills are being adversely selected: we tend to buy just before the price drops.

**The book before each fill.** A markout says a fill was bad; it does not say whether anything could have been done about it. So each passive fill also records the best bid and offer with their sizes, and how many shares were ahead of and behind the order at its price, as they stood just before the first message carrying the fill's timestamp. That moment is chosen with care. One aggressive order appears in the feed as several messages with a single timestamp, so the book in the middle of the burst (which is what a fill handler naturally sees) is a state nobody could have acted on. The state before the burst is the last one a strategy could have reacted to. These columns are what `python/research.py fills` groups by.

### Session handling

The strategy is called only between the configured start and end of trading (09:35 to 15:55 by default, avoiding the opening and closing auctions). At the end, resting orders are pulled and the position is closed with a marketable order against the displayed book. A trading halt pulls our orders and pauses the strategy.

## 5. The strategy

[`MarketMaker`](include/hftsim/strategy/market_maker.hpp) keeps one bid and one ask working. On every book update:

```
fair        = mid, or the microprice (bid × ask_size + ask × bid_size) / (bid_size + ask_size)
reservation = fair − skew × inventory
bid         = round_down(reservation − half_spread)
ask         = round_up  (reservation + half_spread)
```

- **Microprice.** When the bid is much larger than the ask, the next move is more likely up. The microprice leans that way, which makes the strategy step its ask back a tick before it gets run over. This is its defence against adverse selection.
- **Inventory skew.** Holding a position shifts both quotes so the market is more likely to take the position away than to add to it. This is the reservation-price idea from Avellaneda and Stoikov in its simplest, linear form. It is not a calibrated implementation of their model, and is not described as one.
- **Always passive.** Quotes are clamped so they never cross, and (unless told otherwise) never step ahead of the current touch.
- **Position limit.** A side is switched off when a fill there would exceed the limit.
- **One working order per side.** To move a quote the strategy cancels and waits for the cancel to take effect before quoting again, so it is never exposed twice on one side.

The **baseline** preset turns the microprice and the skew off: it always joins the best bid and offer. It exists to be compared against.

On the one real day tested, both lose money (the README has the figures). The baseline is filled constantly and adversely; on the one-cent-spread stocks the skewed version trades 4 to 15 percent of the baseline's volume and loses correspondingly less. Neither has an edge. That is the expected result for an untuned textbook strategy with no speed advantage, and the system reporting it plainly is the point.

### A strategy that uses its place in the queue

[`QueueMaker`](include/hftsim/strategy/queue_maker.hpp) came out of measuring what the baseline's fills had in common. It quotes the same prices but decides on every book update whether each order is still worth having:

- it joins only a level that already holds a minimum number of shares, at a one-tick spread;
- it keeps an order the market has moved away from, because the place in the queue is worth more than the cancel;
- it leaves when the order is alone inside the spread, when its level has shrunk, or when it is about to trade without a cushion of shares behind it.

It uses nothing a real participant could not see: the public book and the position of its own order, which the simulator knows exactly. [docs/strategy_research.md](docs/strategy_research.md) describes how it was derived and tested. It trades far less than the baseline and loses far less in total, but a share it trades is worth no more: on two days held back for a single test it lost $1,016 on twelve stocks where the baseline lost $10,172, at 0.18 against 0.16 cents per share.

## 6. What the simulation gets wrong

Every backtest is a model. These are the known gaps and the direction each one pushes the results.

| Simplification | Effect on results |
| --- | --- |
| **No market impact.** The historical order flow does not react to our orders, and liquidity we take stays in the replayed book. | Optimistic, and more so as size grows. Acceptable for a small participant; wrong for a large one. |
| **One venue.** Only Nasdaq's book is replayed. US equities trade on more than a dozen exchanges with trade-through protection. | Our "best" quote may not be the national best, and flow that would have gone elsewhere is treated as available. Direction unclear; a reason not to read results as real-world P&L. |
| **Fills against orders behind us assume the aggressor's size is unchanged.** | Close to exact for small orders, since the fill is capped by real traded volume. |
| **Non-displayed liquidity is only partly visible.** Hidden orders appear in the feed only when they trade. | Slightly optimistic when hidden size sits at or inside the touch. |
| **Order acknowledgements are instant.** Only the outbound leg is delayed; the strategy learns of fills and cancels immediately. | Slightly optimistic. |
| **Cancel then new, not a single replace message.** Moving a quote costs two latencies. | Pessimistic at high latency. |
| **After a crossing add fills us partially, the real order still rests** in the replayed book, locking against our remainder. | An artefact of replay; the strategy's next update cancels the remainder. |
| **Flat fees.** No volume tiers, no regulatory fees. | Small. |
| **One stock at a time, and few days.** The first results are one day; the strategy study uses five days and twelve stocks. | Still a small sample. No single-day figure should be read as what a strategy earns. |

## 7. Testing

The tests are layered so that each layer can trust the one below. There are 115 test cases.

| Layer | What the tests establish |
| --- | --- |
| Byte order | Loads and stores against hand-written byte arrays, including unaligned reads. |
| Wire format | Golden bytes from the specification for the order-book messages; encode-then-parse round trips for all 23 types with random field values; compile-time size checks. |
| Parser | Truncation at every byte offset stops at a message boundary and resumes correctly; unknown and malformed messages are skipped without losing sync; chunked reading equals one in-memory parse. |
| Lookahead | Every order message is announced exactly once per stage, with the right reference, before it arrives, for a range of distances; nothing is read past the end of a buffer cut at every byte offset; books built with and without prefetching are identical. |
| Hash map | Differential test against `std::unordered_map` after every one of ~900,000 random operations, including a 16-slot table where probe runs wrap around the end of the array. |
| Order book | Hand-built scenarios for queue order, level removal and replace; a differential test against a deliberately naive reference book over 180,000 random operations that include invalid ones. |
| Generator | Its output parses cleanly, never crosses a book, never refers to a dead order, and rebuilds to the same book the generator holds. |
| Simulator | 30 scenarios small enough to work out on paper: queue position, trade-through, crossing adds, executions at a hidden price, the book recorded before a burst, latency and tie-breaking, late cancels, post-only rejection, IOC, fees, P&L decomposition, markouts, halts. |
| Queue-aware strategy | Its join and keep-or-leave decisions on hand-built books; then a synthetic session at zero latency in which every fill is checked against the rules: never alone inside the spread, never in a level below the minimum, never traded from the front without its cushion. |
| End to end | A full synthetic session: position limit never exceeded at any fill, accounting identity exact at every snapshot, every order in a final state, no fill a FIFO queue could not have produced, runs bit-for-bit reproducible. |

Everything runs in Release, in Debug (assertions on) and under AddressSanitizer and UndefinedBehaviorSanitizer, with warnings as errors (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion` and more).

Two checks go beyond ordinary unit tests:

- **A mutation check for the fill rule.** Putting the original, wrong handling of execution prices back makes four test cases fail, including the end-to-end one. The tests for that rule are known to bite.
- **A check on the binary itself.** `scripts/test.sh` disassembles the release build and fails if it contains no prefetch instruction. Section 9 explains why that is necessary.

## 8. Performance

Measured in a Linux container (Docker on Windows, so inside a virtual machine) on an Intel Core Ultra 7 155H laptop, GCC 13, `-O3 -march=native`, pinned to one core.

### Real data

The first 3 GiB of the 30 December 2019 file: 104.8 million messages, 8,900 stocks, 1.76 million orders live at peak.

| Parse and update every book | 4 KB pages | 2 MB pages |
| --- | --- | --- |
| No prefetching | 170 ns per message | 156 ns per message |
| With prefetching | 103 ns per message | 100 ns per message |

Parsing alone is 9 ns per message. Per-message latency with prefetching and 2 MB pages is p50 95 ns, p90 255 ns, p99 492 ns, p99.9 857 ns; without prefetching it is p50 221 ns, p99 932 ns. (Each sample wraps one message in two clock reads; the clock's own 16 ns is included.)

The whole day from disk, 268.7 million messages with every book rebuilt, takes 33 seconds, most of which is reading 8.25 GB.

### Why real data is three times slower than synthetic

A synthetic feed of 5 million messages over 50 stocks runs at 47 ns per message. Its 24,000 live orders fit in the CPU cache. The real feed has 1.76 million orders live: the index and the order store are over 100 MB between them, against 2 MB of L2 cache, and the order a message refers to is effectively at a random address. Each message therefore waits for memory twice, once for the index slot and once for the order, and those two waits cost more than everything else the message needs.

### Prefetching

The messages themselves are in the buffer, so the parser reads ahead. Sixteen messages before an order's message is processed, the handler is told its reference and asks the CPU to fetch the index slot. Four messages before, the slot has arrived, so the handler looks the order up and asks for the order. By the time the message is processed both are in cache. Because the second fetch depends on the result of the first, it has to be two stages at different distances.

This takes 34 to 43 percent off the time per message, in every one of eight paired runs. Distances were tuned by a sweep ([`scripts/sweep_prefetch.sh`](scripts/sweep_prefetch.sh)): anything from 12 to 32 messages for the first stage and 4 to 8 for the second is within 2 percent of the best, so the setting is not fragile.

Prefetching is not free. On the small synthetic feed, where nothing misses the cache, it makes things 35 percent *slower* (63 ns against 47 ns), because the lookahead does real work. It is therefore a separate handler (`PrefetchingItchBookHandler`), used for whole-market rebuilds and not for the single-stock simulator.

### What did not help

Two further ideas were implemented, measured properly and removed:

- **Fetching an order's queue neighbours** one or two messages ahead, since removing an order relinks them: 106 to 122 ns per message against 101 to 104.
- **Fetching the last order of the queue a new order will join**: 106 to 112 ns.

In both, finding out *what* to fetch cost more than the miss it avoided.

### How these were measured

A laptop's speed drifts by 10 to 20 percent over minutes as it heats up, which is as large as some of the effects of interest. So variants are run in alternating pairs within one process, every pair is printed, and a result is trusted only if it holds pair by pair. Comparisons across separate runs minutes apart were misleading more than once.

### Data-structure benchmarks

**Order-reference index** (`bench_micro`: look up, erase and insert one order, with a fixed number of orders live; median of 3):

| Live orders | `FlatMap64` | `std::unordered_map` |
| --- | --- | --- |
| 1,024 | 22 ns | 26 ns |
| 65,536 | 30 ns | 52 ns |
| 1,048,576 | 104 ns | 544 ns |
| 4,194,304 | 124 ns | 588 ns |

**Price ladder** (`bench_micro`: delete one order and add another; everything identical except the container holding the levels; median of 3):

| Live orders in the book | Sorted vector | `std::map` |
| --- | --- | --- |
| 256 | 55 ns | 69 ns |
| 1,024 | 60 ns | 75 ns |
| 4,096 | 65 ns | 77 ns |
| 16,384 | 73 ns | 82 ns |

## 9. What real data taught

Everything passed on synthetic data. Running on a real day turned up two problems that no synthetic test could have, and both are worth knowing about.

### A fill rule that was wrong

The simulator counts fills that a first-in-first-out queue could not produce: a trade behind us while orders ahead of us are still resting. On synthetic data the count was zero. On INTC it was 112 of 3,970 maker fills; on AMD, 366 of 6,513.

The queue bookkeeping was checked first and was exact: in every case the number of shares the simulator believed were ahead of us matched the real orders ahead. The feed really was executing orders from the back of the queue. Two hypotheses were tested against the data:

- *Orders modified in place keep their priority.* Rejected: 94 to 98 percent of the executed orders were ordinary new orders.
- *The trades happened at a different price.* Confirmed for 100 percent of cases, 112 of 112 and 366 of 366. Every one was an "Order Executed With Price" message whose execution price was more aggressive than the order's displayed price, and the orders were young, most under 100 milliseconds old.

These are orders that Nasdaq displays at one price while ranking them at a better one, for instance an order that would lock another exchange's quote and is shown a tick back. They trade at the better price, with price priority over the whole displayed queue. The first version of the fill rule looked only at the displayed price, concluded that a seller had reached the back of the queue at our price, and filled us. But a seller who was paid 59.66 has shown nothing about selling at 59.65.

The rule now uses the price the trade happened at. The count is zero for every run on all four stocks, the synthetic generator now produces such executions so the end-to-end test covers them, and putting the old rule back makes four test cases fail.

The bug flattered the results. With it, the skewed strategy on INTC at 50 microseconds made $41; without it, it loses $27.

### An optimisation the compiler deleted

Prefetching was implemented and measured at 38 percent faster. It was then refactored, and after the refactor it measured no faster at all. For a while that looked like noise, or the machine, or the virtual machine's memory. It was none of those: the release binary contained no prefetch instructions.

A prefetch changes nothing a program can observe, only what is in the cache. GCC's interprocedural analysis therefore classifies a function whose only work is a prefetch as free of side effects, and deletes calls to it whose result is unused, which is every call. The original version survived because its functions were small enough to be inlined before that analysis ran. The refactored version was slightly larger, was not inlined early, and was removed entirely, with no warning and no failing test, because the program was still correct.

Two defences are now in place ([prefetch.hpp](include/hftsim/util/prefetch.hpp)): every function on the path to a prefetch is forced inline, and the test script disassembles the release binary and fails if no prefetch instruction is present.

It also invalidated a conclusion. The two ideas in "What did not help" were first tested while the prefetches may or may not have been present, so those measurements meant nothing. They were re-implemented and measured again with the instructions verified in the binary before being rejected.

## 10. What comes next

- **More days.** The strategy study used five days and twelve stocks. Two more published days are held in reserve as a second out-of-sample test for whatever is tried next.
- **A replace message** in the simulator, so moving a quote costs one latency instead of two.
- **Feed-handler realism**: separate latencies for market data and order entry, and delayed acknowledgements.
- **A signal with an actual edge.** The top of the book and the order's own queue position are not enough: no state of the queue makes a passive fill worth having at these fees ([docs/strategy_research.md](docs/strategy_research.md)). Depth beyond the best prices and order flow over a short window are the next inputs to test.
- **A price-indexed ladder** for the handful of most active stocks, where the level search still shows up in a profile.
