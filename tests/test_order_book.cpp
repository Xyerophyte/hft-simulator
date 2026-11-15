#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hftsim/book/book_builder.hpp"
#include "hftsim/util/rng.hpp"

using namespace hftsim;

namespace {

constexpr std::uint16_t kLoc = 7;

/// Quantities of the orders queued at a price, front of the queue first.
std::vector<std::uint32_t> queue_at(const BookBuilder& b, std::uint16_t locate, Side side, std::uint32_t price)
{
    std::vector<std::uint32_t> out;
    const Level* level = b.book(locate).find_level(side, price);
    if (level == nullptr) {
        return out;
    }
    for (std::uint32_t idx = level->head; idx != kNullIndex; idx = b.pool()[idx].next) {
        out.push_back(b.pool()[idx].qty);
    }
    return out;
}

/// Prices of one side from the best level outwards.
std::vector<std::uint32_t> prices_from_best(const BookBuilder& b, std::uint16_t locate, Side side)
{
    std::vector<std::uint32_t> out;
    const auto levels = b.book(locate).levels(side);
    for (auto it = levels.rbegin(); it != levels.rend(); ++it) {
        out.push_back(it->price);
    }
    return out;
}

using Qtys = std::vector<std::uint32_t>;
using Prices = std::vector<std::uint32_t>;

} // namespace

TEST_CASE("book: empty book has no best prices", "[book]")
{
    BookBuilder b;
    const OrderBook& book = b.book(kLoc);
    CHECK(book.empty());
    CHECK(book.best(Side::Buy) == nullptr);
    CHECK(book.best(Side::Sell) == nullptr);
    CHECK(book.level_from_best(Side::Buy, 0) == nullptr);
    CHECK(book.qty_at(Side::Buy, 100) == 0);
    CHECK_FALSE(book.crossed_or_locked());
    CHECK(book.check_invariants(b.pool()));
}

TEST_CASE("book: best bid is the highest bid, best ask the lowest ask", "[book]")
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Buy, 100, 9'900);
    b.add(kLoc, 2, Side::Buy, 200, 10'000);
    b.add(kLoc, 3, Side::Buy, 300, 9'800);
    b.add(kLoc, 4, Side::Sell, 400, 10'300);
    b.add(kLoc, 5, Side::Sell, 500, 10'100);
    b.add(kLoc, 6, Side::Sell, 600, 10'200);

    const OrderBook& book = b.book(kLoc);
    REQUIRE(book.best(Side::Buy) != nullptr);
    REQUIRE(book.best(Side::Sell) != nullptr);
    CHECK(book.best(Side::Buy)->price == 10'000);
    CHECK(book.best(Side::Buy)->qty == 200);
    CHECK(book.best(Side::Sell)->price == 10'100);
    CHECK(book.best(Side::Sell)->qty == 500);

    CHECK(prices_from_best(b, kLoc, Side::Buy) == Prices{10'000, 9'900, 9'800});
    CHECK(prices_from_best(b, kLoc, Side::Sell) == Prices{10'100, 10'200, 10'300});
    CHECK(book.level_from_best(Side::Buy, 2)->price == 9'800);
    CHECK(book.level_from_best(Side::Sell, 3) == nullptr);
    CHECK(book.depth(Side::Buy) == 3);
    CHECK_FALSE(book.crossed_or_locked());
    CHECK(book.check_invariants(b.pool()));

    // Other securities are untouched.
    CHECK(b.book(static_cast<std::uint16_t>(kLoc + 1)).empty());
}

TEST_CASE("book: orders at one price queue in arrival order", "[book]")
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Buy, 100, 10'000);
    b.add(kLoc, 2, Side::Buy, 200, 10'000);
    b.add(kLoc, 3, Side::Buy, 300, 10'000);

    CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{100, 200, 300});
    CHECK(b.book(kLoc).qty_at(Side::Buy, 10'000) == 600);
    CHECK(b.book(kLoc).best(Side::Buy)->order_count == 3);

    SECTION("removing the middle order keeps the others in place")
    {
        CHECK(b.remove(2));
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{100, 300});
        CHECK(b.book(kLoc).qty_at(Side::Buy, 10'000) == 400);
    }
    SECTION("removing the front order promotes the next")
    {
        CHECK(b.remove(1));
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{200, 300});
    }
    SECTION("removing the back order")
    {
        CHECK(b.remove(3));
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{100, 200});
        b.add(kLoc, 4, Side::Buy, 400, 10'000);
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{100, 200, 400});
    }
    SECTION("a partial execution or cancel keeps the order's place in the queue")
    {
        CHECK(b.execute(1, 40) == 40);
        CHECK(b.cancel(2, 50) == 50);
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{60, 150, 300});
        CHECK(b.book(kLoc).qty_at(Side::Buy, 10'000) == 510);
    }
    SECTION("a full execution removes the order")
    {
        CHECK(b.execute(1, 100) == 100);
        CHECK(b.find(1) == nullptr);
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{200, 300});
    }
    CHECK(b.book(kLoc).check_invariants(b.pool()));
}

TEST_CASE("book: a level disappears with its last order", "[book]")
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Sell, 100, 10'100);
    b.add(kLoc, 2, Side::Sell, 100, 10'200);

    CHECK(b.execute(1, 100) == 100);
    const OrderBook& book = b.book(kLoc);
    CHECK(book.find_level(Side::Sell, 10'100) == nullptr);
    CHECK(book.qty_at(Side::Sell, 10'100) == 0);
    REQUIRE(book.best(Side::Sell) != nullptr);
    CHECK(book.best(Side::Sell)->price == 10'200); // no phantom level left at the old touch
    CHECK(book.depth(Side::Sell) == 1);

    CHECK(b.remove(2));
    CHECK(book.best(Side::Sell) == nullptr);
    CHECK(book.empty());
    CHECK(b.live_orders() == 0);
    CHECK(book.check_invariants(b.pool()));
}

TEST_CASE("book: replace moves the order to the back of the new price's queue", "[book]")
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Buy, 100, 10'000);
    b.add(kLoc, 2, Side::Buy, 200, 10'000);
    b.add(kLoc, 3, Side::Buy, 300, 9'900);

    SECTION("same price: loses time priority")
    {
        CHECK(b.replace(1, 10, 150, 10'000));
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{200, 150});
        CHECK(b.find(1) == nullptr);
        REQUIRE(b.find(10) != nullptr);
        CHECK(b.find(10)->qty == 150);
        CHECK(b.find(10)->side == Side::Buy);
    }
    SECTION("different price: joins behind the orders already there")
    {
        CHECK(b.replace(1, 10, 50, 9'900));
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{200});
        CHECK(queue_at(b, kLoc, Side::Buy, 9'900) == Qtys{300, 50});
    }
    SECTION("to a new best price")
    {
        CHECK(b.replace(3, 10, 70, 10'050));
        CHECK(b.book(kLoc).best(Side::Buy)->price == 10'050);
        CHECK(b.book(kLoc).find_level(Side::Buy, 9'900) == nullptr);
    }
    CHECK(b.book(kLoc).check_invariants(b.pool()));
}

TEST_CASE("book: bad input is counted and never corrupts the book", "[book]")
{
    BookBuilder b;
    b.add(kLoc, 1, Side::Buy, 100, 10'000);

    SECTION("events for unknown orders")
    {
        CHECK(b.execute(99, 10) == 0);
        CHECK(b.cancel(99, 10) == 0);
        CHECK_FALSE(b.remove(99));
        CHECK_FALSE(b.replace(99, 100, 10, 10'000));
        CHECK(b.stats().unknown_refs == 4);
        CHECK(b.find(100) == nullptr); // a failed replace must not create the new order
    }
    SECTION("duplicate reference")
    {
        CHECK_FALSE(b.add(kLoc, 1, Side::Sell, 500, 20'000));
        CHECK(b.stats().duplicate_refs == 1);
        CHECK(b.find(1)->qty == 100);
        CHECK(b.find(1)->side == Side::Buy);
        CHECK(b.book(kLoc).best(Side::Sell) == nullptr);
    }
    SECTION("zero-share order is refused")
    {
        CHECK_FALSE(b.add(kLoc, 2, Side::Buy, 0, 10'000));
        CHECK(b.stats().zero_qty_adds == 1);
        CHECK(b.find(2) == nullptr);
        CHECK(queue_at(b, kLoc, Side::Buy, 10'000) == Qtys{100});
    }
    SECTION("replace to zero shares removes the original and adds nothing")
    {
        CHECK(b.replace(1, 2, 0, 10'000));
        CHECK(b.find(1) == nullptr);
        CHECK(b.find(2) == nullptr);
        CHECK(b.book(kLoc).empty());
    }
    SECTION("removing more shares than the order has is clamped")
    {
        CHECK(b.execute(1, 150) == 100);
        CHECK(b.stats().overfills == 1);
        CHECK(b.find(1) == nullptr);
        CHECK(b.book(kLoc).empty());
    }
    SECTION("zero-share execute is a no-op")
    {
        CHECK(b.execute(1, 0) == 0);
        CHECK(b.find(1)->qty == 100);
    }
    CHECK(b.book(kLoc).check_invariants(b.pool()));
    CHECK(b.live_orders() == b.pool().live());
}

TEST_CASE("book: many levels inserted out of order stay sorted", "[book]")
{
    // More levels than the linear probe window, so the binary search path and
    // mid-vector inserts are exercised.
    BookBuilder b;
    Rng rng(11);
    std::vector<std::uint32_t> bid_prices;
    std::vector<std::uint32_t> ask_prices;
    for (std::uint32_t i = 0; i < 300; ++i) {
        bid_prices.push_back(100'000 - i * 100);
        ask_prices.push_back(100'100 + i * 100);
    }
    // Fisher-Yates shuffle
    for (std::size_t i = bid_prices.size() - 1; i > 0; --i) {
        std::swap(bid_prices[i], bid_prices[rng.below(static_cast<std::uint32_t>(i + 1))]);
        std::swap(ask_prices[i], ask_prices[rng.below(static_cast<std::uint32_t>(i + 1))]);
    }

    std::uint64_t ref = 1;
    for (std::size_t i = 0; i < bid_prices.size(); ++i) {
        b.add(kLoc, ref++, Side::Buy, 10, bid_prices[i]);
        b.add(kLoc, ref++, Side::Sell, 10, ask_prices[i]);
    }

    const OrderBook& book = b.book(kLoc);
    REQUIRE(book.check_invariants(b.pool()));
    CHECK(book.depth(Side::Buy) == 300);
    CHECK(book.depth(Side::Sell) == 300);
    CHECK(book.best(Side::Buy)->price == 100'000);
    CHECK(book.best(Side::Sell)->price == 100'100);
    CHECK(book.levels(Side::Buy).front().price == 100'000 - 299 * 100);
    CHECK(book.levels(Side::Sell).front().price == 100'100 + 299 * 100);

    // Every level can be found, including the ones far from the touch.
    for (std::uint32_t i = 0; i < 300; ++i) {
        REQUIRE(book.qty_at(Side::Buy, 100'000 - i * 100) == 10);
        REQUIRE(book.qty_at(Side::Sell, 100'100 + i * 100) == 10);
    }
    CHECK(book.qty_at(Side::Buy, 100'050) == 0);
    CHECK(book.qty_at(Side::Sell, 100'150) == 0);
}

// ---------------------------------------------------------------------------
// Differential test against an obviously-correct reference
// ---------------------------------------------------------------------------

namespace {

/// Straightforward book: a sorted map of price -> list of orders. Slow, but
/// simple enough to be trusted.
class ReferenceBook {
public:
    struct Order {
        std::uint64_t ref;
        std::uint32_t qty;
    };
    using Queue = std::list<Order>;
    using Levels = std::map<std::uint32_t, Queue>;

    struct Where {
        std::uint16_t locate;
        Side side;
        std::uint32_t price;
        Queue::iterator it;
    };

    bool add(std::uint16_t locate, std::uint64_t ref, Side side, std::uint32_t qty, std::uint32_t price)
    {
        if (qty == 0 || where_.count(ref) != 0) {
            return false;
        }
        Queue& queue = levels(locate, side)[price];
        queue.push_back({ref, qty});
        where_[ref] = Where{locate, side, price, std::prev(queue.end())};
        return true;
    }

    std::uint32_t take(std::uint64_t ref, std::uint32_t qty)
    {
        const auto found = where_.find(ref);
        if (found == where_.end()) {
            return 0;
        }
        Where& w = found->second;
        if (qty < w.it->qty) {
            w.it->qty -= qty;
            return qty;
        }
        const std::uint32_t removed = w.it->qty;
        erase(found);
        return removed;
    }

    bool remove(std::uint64_t ref)
    {
        const auto found = where_.find(ref);
        if (found == where_.end()) {
            return false;
        }
        erase(found);
        return true;
    }

    bool replace(std::uint64_t old_ref, std::uint64_t new_ref, std::uint32_t qty, std::uint32_t price)
    {
        const auto found = where_.find(old_ref);
        if (found == where_.end()) {
            return false;
        }
        const std::uint16_t locate = found->second.locate;
        const Side side = found->second.side;
        erase(found);
        add(locate, new_ref, side, qty, price);
        return true;
    }

    [[nodiscard]] const Levels& levels(std::uint16_t locate, Side side) const
    {
        static const Levels empty;
        const auto it = books_.find(key(locate, side));
        return it == books_.end() ? empty : it->second;
    }

    [[nodiscard]] std::size_t live() const { return where_.size(); }
    [[nodiscard]] const std::unordered_map<std::uint64_t, Where>& orders() const { return where_; }

private:
    static std::uint32_t key(std::uint16_t locate, Side side)
    {
        return (static_cast<std::uint32_t>(locate) << 1) | static_cast<std::uint32_t>(side);
    }
    Levels& levels(std::uint16_t locate, Side side) { return books_[key(locate, side)]; }

    void erase(std::unordered_map<std::uint64_t, Where>::iterator found)
    {
        const Where w = found->second;
        Levels& lv = levels(w.locate, w.side);
        Queue& queue = lv[w.price];
        queue.erase(w.it);
        if (queue.empty()) {
            lv.erase(w.price);
        }
        where_.erase(found);
    }

    std::unordered_map<std::uint32_t, Levels> books_;
    std::unordered_map<std::uint64_t, Where> where_;
};

/// Compare one side of one security, level by level and order by order.
void require_same_side(const BookBuilder& b, const ReferenceBook& ref, std::uint16_t locate, Side side)
{
    const ReferenceBook::Levels& expected = ref.levels(locate, side);
    const auto actual = b.book(locate).levels(side); // worst -> best

    REQUIRE(actual.size() == expected.size());

    // The reference map is ascending by price. Bids are stored worst -> best
    // (ascending) and asks worst -> best (descending).
    std::size_t i = side == Side::Buy ? 0 : actual.size();
    for (const auto& [price, queue] : expected) {
        const Level& level = side == Side::Buy ? actual[i++] : actual[--i];
        REQUIRE(level.price == price);
        REQUIRE(level.order_count == queue.size());

        std::uint64_t total = 0;
        std::uint32_t idx = level.head;
        for (const ReferenceBook::Order& order : queue) {
            REQUIRE(idx != kNullIndex);
            const OrderNode& node = b.pool()[idx];
            REQUIRE(node.qty == order.qty);
            // The node at this queue position must be the same order.
            REQUIRE(b.find(order.ref) == &node);
            total += order.qty;
            idx = node.next;
        }
        REQUIRE(idx == kNullIndex);
        REQUIRE(level.qty == total);
    }
}

} // namespace

TEST_CASE("book: matches a reference implementation under random order flow", "[book][differential]")
{
    constexpr std::uint16_t kLocates = 3;
    constexpr int kOperations = 60'000;

    for (const std::uint64_t seed : {1ULL, 2ULL, 3ULL}) {
        CAPTURE(seed);
        // Start small so the pool, the index and the level vectors all have to grow.
        BookBuilder b(16);
        ReferenceBook ref;
        Rng rng(seed);
        std::vector<std::uint64_t> known; // every reference ever used (live or dead)
        std::uint64_t next_ref = 1;

        const auto random_ref = [&]() -> std::uint64_t {
            if (known.empty() || rng.below(20) == 0) {
                return 1'000'000'000ULL + rng.below(1000); // never issued
            }
            return known[rng.below(static_cast<std::uint32_t>(known.size()))];
        };
        // A narrow price band keeps levels busy: frequent level creation,
        // removal, and long queues.
        const auto random_price = [&]() { return 10'000 + 100 * rng.below(40); };

        for (int op = 0; op < kOperations; ++op) {
            const std::uint32_t action = rng.below(100);
            if (action < 45) {
                const auto locate = static_cast<std::uint16_t>(1 + rng.below(kLocates));
                const Side side = rng.below(2) == 0 ? Side::Buy : Side::Sell;
                const std::uint32_t qty = rng.below(50) == 0 ? 0 : rng.between(1, 500);
                const std::uint32_t price = random_price();
                // Occasionally reuse a reference to exercise duplicate handling.
                const std::uint64_t r = (rng.below(50) == 0 && !known.empty()) ? random_ref() : next_ref++;
                REQUIRE(b.add(locate, r, side, qty, price) == ref.add(locate, r, side, qty, price));
                known.push_back(r);
            } else if (action < 60) {
                const std::uint64_t r = random_ref();
                const std::uint32_t qty = rng.between(0, 600);
                REQUIRE(b.execute(r, qty) == ref.take(r, qty));
            } else if (action < 70) {
                const std::uint64_t r = random_ref();
                const std::uint32_t qty = rng.between(0, 600);
                REQUIRE(b.cancel(r, qty) == ref.take(r, qty));
            } else if (action < 88) {
                const std::uint64_t r = random_ref();
                REQUIRE(b.remove(r) == ref.remove(r));
            } else {
                const std::uint64_t old_ref = random_ref();
                const std::uint64_t new_ref = next_ref++;
                const std::uint32_t qty = rng.between(1, 500);
                const std::uint32_t price = random_price();
                REQUIRE(b.replace(old_ref, new_ref, qty, price) == ref.replace(old_ref, new_ref, qty, price));
                known.push_back(new_ref);
            }

            REQUIRE(b.live_orders() == ref.live());

            // Full comparison periodically (it is O(book size)).
            if (op % 250 == 0 || op == kOperations - 1) {
                for (std::uint16_t locate = 1; locate <= kLocates; ++locate) {
                    REQUIRE(b.book(locate).check_invariants(b.pool()));
                    require_same_side(b, ref, locate, Side::Buy);
                    require_same_side(b, ref, locate, Side::Sell);
                }
                REQUIRE(b.pool().live() == ref.live());
            }
        }

        // The run must actually have exercised the error paths.
        CHECK(b.stats().unknown_refs > 0);
        CHECK(b.stats().duplicate_refs > 0);
        CHECK(b.stats().zero_qty_adds > 0);
        CHECK(b.stats().overfills > 0);
    }
}
