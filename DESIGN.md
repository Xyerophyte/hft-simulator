# Design

This document explains how the system works and why each part is built the way it is. It is written so that every decision can be defended, including the ones that are simplifications.

## Contents

1. [The pipeline](#1-the-pipeline)
2. [Parsing ITCH](#2-parsing-itch)
3. [The order book](#3-the-order-book)
4. [The simulator](#4-the-simulator)
5. [The strategy](#5-the-strategy)
6. [What the simulation gets wrong](#6-what-the-simulation-gets-wrong)
7. [Testing](#7-testing)
8. [Performance](#8-performance)
9. [What comes next](#9-what-comes-next)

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

**Format.** Nasdaq's files are a stream of messages, each preceded by a two-byte big-endian length. Every message starts with a one-byte type, a two-byte stock locate (a per-day integer id for the security), a tracking number and a six-byte timestamp in nanoseconds since midnight. All 23 message types of ITCH 5.0 are decoded.

**One layout definition per message.** Each message struct lists its fields once, in wire order, in a `fields()` function ([messages.hpp](include/hftsim/itch/messages.hpp)). Passing a different "archive" object to that function produces three things ([wire.hpp](include/hftsim/itch/wire.hpp)):

- a decoder (reads big-endian bytes into the struct),
- an encoder (writes the struct back out, used by tests and the synthetic generator),
- the layout's size, evaluated at compile time and checked with `static_assert` against the size in the specification.

A decoder and an encoder written separately can disagree without either being obviously wrong. Here they cannot, and a field with the wrong width fails the build.

Because a shared layout makes round-trip tests blind to a mistake both directions share, the tests also decode *golden bytes*: messages written out by hand from the specification's offset tables.

**Static dispatch.** `parse()` is a function template over the handler type. Dispatch is one `switch` on the type byte, and each `handler.on(msg)` call is resolved at compile time and inlined. There are no virtual calls, and a handler that ignores a message type pays nothing for it, because the compiler can see that the decoded fields are unused. Decoding alone runs at about 10 ns per message.

**No undefined behaviour in the byte handling.** Fields are read with `memcpy` and a byte swap, never by casting a byte pointer to a struct pointer. The compiler turns that into a single load and a `bswap`/`movbe`, so it costs nothing, and there are no alignment or aliasing assumptions.

**Streaming.** [`StreamReader`](include/hftsim/itch/reader.hpp) reads fixed-size chunks and carries a partial trailing message over to the next chunk, so memory use is constant whatever the file size. It needs only a `FILE*`, so a compressed file is read through a pipe (`gzip -dc file.gz | tool -`).

**Bad input.** A message with an unknown type, or a known type with the wrong length, is counted and skipped. The length prefix keeps the stream in step regardless of content.

## 3. The order book

The book has three parts: storage for orders, an index from order reference to order, and the price levels of each security ([book/](include/hftsim/book)).

### Order storage

All resting orders live in one `std::vector<OrderNode>` and refer to each other by 32-bit index, not by pointer ([order_pool.hpp](include/hftsim/book/order_pool.hpp)). A node is exactly 32 bytes, two to a cache line:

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

Measured against `std::unordered_map` on a workload of look up, erase, insert with a fixed number of live orders (`bench_micro`, see section 8), it is slightly ahead at a thousand live orders and several times faster at one to four million, which is where a full market sits.

### Price levels

Each side of each book is a `std::vector<Level>` sorted from the worst price to the best, so the touch is the last element ([order_book.hpp](include/hftsim/book/order_book.hpp)). Within a level, orders form a doubly linked FIFO queue threaded through the pool, so a cancel from the middle of a queue is O(1).

Finding a level counts, without branching, how many of the last eight levels are at or better than the target price; if the answer is fewer than eight, that count is the position. Otherwise it binary-searches the rest. The first version used a loop with an early exit and was no faster than `std::map`: which level an order hits is close to random, so the exit branch mispredicted on almost every call. The branch-free version is 15 to 20 percent faster than `std::map` on the same workload.

That is a modest gain and worth stating plainly: **the ladder container is not where the time goes.** With the same order storage and index, a `std::map` ladder is within 20 percent. The dominant cost in any order-by-order book is the random memory access to the hash slot and the order node. The sorted vector is kept because it is simple, gives the best price in O(1) with no pointer chase, and keeps the levels near the touch contiguous.

### Bad input never corrupts a book

Events for unknown orders, duplicate references, zero-share orders and executions larger than the order are counted in `BookBuilder::Stats` and ignored or clamped. On a clean feed all four counters are zero, which is itself a useful check that the book is being built correctly.

### Alternatives considered

- **Price-indexed array** (level = array slot at `(price - base) / tick`). O(1) with no search, and the fastest design for one liquid security. Rejected for now because ITCH carries about 8,000 securities with prices from under a dollar to hundreds of thousands, so each book would need its own window and a fallback for prices outside it.
- **`std::map` levels and `std::unordered_map` index.** The obvious first version. It is the reference implementation the differential test compares against.

## 4. The simulator

[`Simulator`](include/hftsim/sim/simulator.hpp) backtests one strategy trading one security. It is itself an ITCH handler. For each message of the traded security it does four things, in this order:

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
| A real order at a **worse** price than ours trades | The aggressor traded through our price. We fill, up to the executed quantity. |
| A real order is **added on the other side** at a price that crosses ours | It would have traded with us instead of resting. We fill, up to its size, at our price. |

Fills are capped by the volume that actually traded, and when several of our orders are eligible they are filled in exchange priority (best price, then arrival) and never share the same shares. Executions flagged non-printable are auction crosses, not continuous trading; they move the queue but never fill us.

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

## 6. What the simulation gets wrong

Every backtest is a model. These are the known gaps and the direction each one pushes the results.

| Simplification | Effect on results |
| --- | --- |
| **No market impact.** The historical order flow does not react to our orders, and liquidity we take stays in the replayed book. | Optimistic, and more so as size grows. Acceptable for a small participant; wrong for a large one. |
| **One venue.** Only Nasdaq's book is replayed. US equities trade on more than a dozen exchanges with trade-through protection. | Our "best" quote may not be the national best, and flow that would have gone elsewhere is treated as available. Direction unclear; a reason not to read results as real-world P&L. |
| **Fills against orders behind us assume the aggressor's size is unchanged.** | Close to exact for small orders, since the fill is capped by real traded volume. |
| **Non-displayed liquidity is ignored.** Hidden orders at our price have priority rules we cannot see. | Slightly optimistic when hidden size sits at the touch. |
| **Order acknowledgements are instant.** Only the outbound leg is delayed; the strategy learns of fills and cancels immediately. | Slightly optimistic. |
| **Cancel then new, not a single replace message.** Moving a quote costs two latencies. | Pessimistic at high latency. |
| **After a crossing add fills us partially, the real order still rests** in the replayed book, locking against our remainder. | An artefact of replay; the strategy's next update cancels the remainder. |
| **Flat fees.** No volume tiers, no regulatory fees. | Small. |
| **One trading day, one security at a time.** | Any single-day result is an anecdote. |

## 7. Testing

The tests are layered so that each layer can trust the one below.

| Layer | What the tests establish |
| --- | --- |
| Byte order | Loads and stores against hand-written byte arrays, including unaligned reads. |
| Wire format | Golden bytes from the specification for the order-book messages; encode-then-parse round trips for all 23 types with random field values; compile-time size checks. |
| Parser | Truncation at every byte offset stops at a message boundary and resumes correctly; unknown and malformed messages are skipped without losing sync; chunked reading equals one in-memory parse. |
| Hash map | Differential test against `std::unordered_map` after every one of ~900,000 random operations, including a 16-slot table where probe runs wrap around the end of the array. |
| Order book | Hand-built scenarios for queue order, level removal and replace; a differential test against a deliberately naive reference book over 180,000 random operations that include invalid ones. |
| Generator | Its output parses cleanly, never crosses a book, never refers to a dead order, and rebuilds to the same book the generator holds. |
| Simulator | 25 scenarios small enough to work out on paper: queue position, trade-through, crossing adds, latency and tie-breaking, late cancels, post-only rejection, IOC, fees, P&L decomposition, markouts, halts. |
| End to end | A full synthetic session: position limit never exceeded at any fill, accounting identity exact at every snapshot, every order in a final state, runs bit-for-bit reproducible. |

Everything runs in Release, in Debug (assertions on) and under AddressSanitizer and UndefinedBehaviorSanitizer, with warnings as errors (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion` and more).

## 8. Performance

Measured in a Linux container on an Intel Core Ultra 7 155H laptop, GCC 13, `-O3 -march=native`, pinned to one core. These are numbers for **synthetic data**, where the whole book fits in the CPU cache; a real feed with millions of live orders will be slower because of cache misses on the order index. Real-data figures will replace these once measured.

**Replay** (`bench_replay`, 5 million messages across 50 securities, best of 5):

| Measurement | Result |
| --- | --- |
| Parse only | 10 ns per message, 98 million messages per second |
| Parse and rebuild every book | 46 ns per message, 22 million messages per second |
| Per-message latency, parse and book update | p50 63 ns, p90 109 ns, p99 211 ns, p99.9 362 ns |

Per-message latency wraps every message in two clock reads; the clock's own cost (16 ns per pair) is included in each sample.

**Order-reference index** (`bench_micro`: look up, erase and insert one order, with a fixed number of orders live; median of 3):

| Live orders | `FlatMap64` | `std::unordered_map` |
| --- | --- | --- |
| 1,024 | 22 ns | 27 ns |
| 65,536 | 30 ns | 73 ns |
| 1,048,576 | 101 ns | 878 ns |
| 4,194,304 | 148 ns | 840 ns |

The gap at the large sizes varied between four and nine times from run to run on this laptop; the direction never did.

**Price ladder** (`bench_micro`: delete one order and add another; everything identical except the container holding the levels; median of 3):

| Live orders in the book | Sorted vector | `std::map` |
| --- | --- | --- |
| 256 | 56 ns | 65 ns |
| 1,024 | 61 ns | 72 ns |
| 4,096 | 65 ns | 79 ns |
| 16,384 | 68 ns | 83 ns |

## 9. What comes next

- **Measure on real data** and tune from there. The first candidate is prefetching: peek at the next few messages, compute their hash slots, and issue prefetches so the cache miss overlaps with useful work.
- **A replace message** in the simulator, so moving a quote costs one latency instead of two.
- **Several days and several securities**, so results are a distribution and not an anecdote.
- **Feed-handler realism**: separate latencies for market data and order entry, and delayed acknowledgements.
