// Stop conditions of a search, as they arrive through UCI.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "core/types.h"

namespace ayano {

struct SearchLimits {
  std::array<std::int64_t, COLOR_NB> time_ms{};
  std::array<std::int64_t, COLOR_NB> increment_ms{};
  std::int64_t move_time_ms = 0;
  int moves_to_go = 0;
  int depth = 0;
  int mate = 0;
  std::uint64_t nodes = 0;       // strict limit
  std::uint64_t soft_nodes = 0;  // once exceeded, it stops after the current iteration
  bool infinite = false;
  bool ponder = false;
  std::vector<Move> search_moves;

  bool uses_clock() const { return time_ms[WHITE] > 0 || time_ms[BLACK] > 0; }
};

}  // namespace ayano
