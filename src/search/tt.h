// Lockless transposition table shared by all the threads.
//
// Each entry is two 64-bit atomic integers: the data and (key XOR data). If two threads write at
// the same time and a read mixes halves, the XOR check fails and the entry is simply not used.
// The relaxed operations compile to normal instructions, so safety does not cost speed.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/types.h"

namespace ayano {

enum class Bound : std::uint8_t { None = 0, Upper = 1, Lower = 2, Exact = 3 };

constexpr bool has_bound(Bound value, Bound wanted) {
  return (std::uint8_t(value) & std::uint8_t(wanted)) != 0;
}

struct TTData {
  Move move;
  Value value;
  Value eval;
  int depth;
  Bound bound;
  bool pv;
};

class TranspositionTable {
 public:
  TranspositionTable();

  // Returns false if there is not enough memory; in that case it keeps the previous size.
  bool resize(std::size_t megabytes);
  void clear();
  void new_search() { generation_ = (generation_ + 1) & kGenerationMask; }

  bool probe(Key key, TTData& data) const;
  void store(Key key, Value value, Value eval, int depth, Bound bound, Move move, bool pv);
  void prefetch(Key key) const;
  int hashfull() const;  // occupancy in permille

 private:
  static constexpr int kBucketSize = 4;
  static constexpr unsigned kGenerationMask = 31;
  static constexpr int kDepthOffset = 8;

  struct Entry {
    std::atomic<std::uint64_t> key_xor_data;
    std::atomic<std::uint64_t> data;
  };

  struct alignas(64) Bucket {
    std::array<Entry, kBucketSize> entries;
  };

  Bucket& bucket_for(Key key) const;

  std::unique_ptr<Bucket[]> buckets_;
  std::size_t bucket_count_ = 0;
  unsigned generation_ = 0;
};

// Mate scores are stored relative to the position, not to the root.
constexpr Value value_to_tt(Value v, int ply) {
  if (v == VALUE_NONE) return v;
  if (v >= VALUE_MATE_IN_MAX_PLY) return v + ply;
  if (v <= VALUE_MATED_IN_MAX_PLY) return v - ply;
  return v;
}

constexpr Value value_from_tt(Value v, int ply) {
  if (v == VALUE_NONE) return v;
  if (v >= VALUE_MATE_IN_MAX_PLY) return v - ply;
  if (v <= VALUE_MATED_IN_MAX_PLY) return v + ply;
  return v;
}

}  // namespace ayano
