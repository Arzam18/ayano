// Internal state of a search node, shared by the files in src/search.
#pragma once

#include <algorithm>
#include <array>

#include "search/params.h"
#include "search/worker.h"

namespace ayano {

inline constexpr int kMaxTried = 32;

inline int history_bonus(int depth) {
  return std::min(params::kHistoryBonusScale * depth - params::kHistoryBonusOffset,
                  params::kHistoryBonusMax);
}

inline int history_malus(int depth) {
  return std::min(params::kHistoryMalusScale * depth - params::kHistoryMalusOffset,
                  params::kHistoryMalusMax);
}

// Squares attacked by the opponent of the side to move, for the main history. The idea of splitting
// the history by threats is in Reckless, Stormphrax, Berserk and others.
inline Bitboard history_threats(const Position& pos) {
  return pos.attacks_by(~pos.side_to_move());
}

// State of a node during its search. It lives on the stack of the `search` function.
struct Node {
  StackEntry* ss;
  const Position& pos;
  int ply;
  int depth;
  Value alpha;
  Value beta;
  bool pv_node;
  bool root_node;
  bool cut_node;

  bool in_check = false;
  bool improving = false;
  bool tt_hit = false;
  bool tt_capture = false;
  Key key = 0;
  TTData tt{};
  Value tt_value = VALUE_NONE;
  Move tt_move = Move::none();
  Move excluded = Move::none();
  Value raw_eval = VALUE_NONE;
  Value eval = VALUE_NONE;
  int complexity = 0;  // how much the correction moved the network's evaluation

  Value best_value = -VALUE_INFINITE;
  Move best_move = Move::none();
  int move_count = 0;
  Value early_return = VALUE_NONE;
  int quiet_count = 0;
  int capture_count = 0;
  std::array<Move, kMaxTried> quiets_tried{};
  std::array<Move, kMaxTried> captures_tried{};
};

// Data of the move being considered inside the loop.
struct Candidate {
  Move move;
  Piece piece;
  Square to;
  bool capture;
  bool gives_check;
  int new_depth;
};

}  // namespace ayano
