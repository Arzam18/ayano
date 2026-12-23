// NNUE accumulators: the sum of the weights of the pieces on the board is updated incrementally,
// because a move only changes two to four inputs of the network. The computation is lazy: it is
// only done for the nodes that are actually evaluated.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "board/position.h"
#include "nnue/network.h"

namespace ayano::nnue {

struct alignas(64) Accumulator {
  std::array<std::array<std::int16_t, kHidden>, COLOR_NB> values;
};

// Last accumulator seen for a perspective, king bucket and flank, with the pieces it adds up. When
// the bucket changes, it is enough to correct the pieces that differ, instead of adding them all.
struct alignas(64) RefreshEntry {
  std::array<std::int16_t, kHidden> values;
  std::array<Bitboard, PIECE_NB> pieces;
};

// Full evaluation of a position, without incremental state.
Value evaluate_from_scratch(const Network& network, const Position& pos);

class AccumulatorStack {
 public:
  AccumulatorStack() : stack_(std::size_t(MAX_PLY + 2)) { reset(); }

  void reset() {
    computed_.fill(false);
    null_move_.fill(false);
    cache_ready_ = false;  // the active network may have changed between two searches
  }
  void on_move(int ply) {
    computed_[std::size_t(ply)] = false;
    null_move_[std::size_t(ply)] = false;
  }
  void on_null_move(int ply) {
    computed_[std::size_t(ply)] = false;
    null_move_[std::size_t(ply)] = true;
  }

  // `get_entry(ply)` must return something with the members `pos` and `move`.
  template <typename Getter>
  Value evaluate(const Network& network, int ply, Getter&& get_entry) {
    int base = ply;
    while (base > 0 && !computed_[std::size_t(base)]) --base;
    if (!computed_[std::size_t(base)]) {
      refresh(network, get_entry(base).pos, base);
      computed_[std::size_t(base)] = true;
    }
    for (int p = base + 1; p <= ply; ++p) {
      if (null_move_[std::size_t(p)]) {
        stack_[std::size_t(p)] = stack_[std::size_t(p - 1)];
      } else {
        const auto& parent = get_entry(p - 1);
        update(network, parent.pos, parent.move, get_entry(p).pos, p);
      }
      computed_[std::size_t(p)] = true;
    }
    return output(network, stack_[std::size_t(ply)], get_entry(ply).pos);
  }

 private:
  void prepare_cache(const Network& network);
  void refresh_perspective(const Network& network, const Position& pos, Color perspective,
                           std::array<std::int16_t, kHidden>& values);
  void refresh(const Network& network, const Position& pos, int ply);
  void update(const Network& network, const Position& parent, Move m, const Position& child,
              int ply);
  Value output(const Network& network, const Accumulator& accumulator, const Position& pos) const;

  using RefreshCache =
      std::array<std::array<std::array<RefreshEntry, 2>, kKingBuckets>, COLOR_NB>;

  std::vector<Accumulator> stack_;
  RefreshCache cache_;
  // Sum of the output weights of each bucket, which the NEON version of the output needs. It
  // depends only on the network, so it goes with the cache.
  std::array<std::int64_t, kOutputBuckets> output_weight_sums_{};
  bool cache_ready_ = false;
  std::array<bool, MAX_PLY + 2> computed_{};
  std::array<bool, MAX_PLY + 2> null_move_{};
};

}  // namespace ayano::nnue
