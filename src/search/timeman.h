// Time management: decides how long to think about this move.
#pragma once

#include <chrono>
#include <cstdint>

#include "search/limits.h"

namespace ayano {

class TimeManager {
 public:
  void start(const SearchLimits& limits, Color us, int game_ply, int move_overhead_ms);

  std::int64_t elapsed_ms() const;
  // Approximate target: it is reviewed at the end of each iteration.
  std::int64_t optimum_ms() const { return optimum_ms_; }
  // Hard limit: the search is stopped even if it is halfway through an iteration.
  std::int64_t maximum_ms() const { return maximum_ms_; }
  bool has_limit() const { return maximum_ms_ > 0; }

 private:
  std::chrono::steady_clock::time_point start_time_{};
  std::int64_t optimum_ms_ = 0;
  std::int64_t maximum_ms_ = 0;
};

}  // namespace ayano
