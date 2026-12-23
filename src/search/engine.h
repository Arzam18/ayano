// Search facade: it manages the threads and exposes a simple API, both asynchronous (for UCI) and
// blocking (for data generation and for the tests).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "core/prng.h"
#include "search/search_thread.h"
#include "search/worker.h"

namespace ayano {

struct SearchResult {
  Move best = Move::none();
  Move ponder = Move::none();
  Value score = VALUE_ZERO;
  int depth = 0;
  std::uint64_t nodes = 0;
};

class Engine {
 public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Both return false if there is not enough memory; then the previous setup is kept.
  bool set_threads(int count);
  bool set_hash_mb(std::size_t megabytes);
  void set_multi_pv(int lines) { shared_.multi_pv = lines; }
  void set_skill_level(int level) { shared_.skill_level = level; }
  void set_move_overhead(int ms) { shared_.move_overhead_ms = ms; }
  void set_use_nnue(bool enabled) { shared_.use_nnue = enabled; }
  void set_listener(SearchListener* listener) { shared_.listener = listener; }
  void clear_hash() { shared_.tt.clear(); }
  void new_game();

  // Starts the search in another thread. `game_keys` are the keys of the positions before `root`,
  // needed to detect repetitions.
  void start(const Position& root, std::span<const Key> game_keys, const SearchLimits& limits);
  void stop();
  void ponder_hit();
  void wait();

  // Searches in the current thread and returns the result when it finishes.
  SearchResult search_blocking(const Position& root, std::span<const Key> game_keys,
                               const SearchLimits& limits);

  Value evaluate(const Position& pos);

 private:
  void configure(const Position& root, std::span<const Key> game_keys, const SearchLimits& limits);
  void run_threads();
  const Worker& pick_best_worker() const;
  Move pick_with_skill(const Worker& worker) const;
  SearchResult collect_result() const;

  SearchShared shared_;
  std::vector<std::unique_ptr<Worker>> workers_;
  SearchThread search_thread_;
  mutable Prng skill_rng_;
  Position root_;
  std::vector<Key> game_keys_;
};

}  // namespace ayano
