// Hands out the moves of a position in stages, from the most promising to the least. If the first
// one causes a cutoff, the rest are not even generated.
#pragma once

#include <array>

#include "board/movegen.h"
#include "search/history.h"

namespace ayano {

// Continuation references: 1, 2, 4 and 6 plies back.
using ContinuationRefs = std::array<const PieceToHistory*, 4>;

struct Refutations {
  Move killer1;
  Move killer2;
  Move counter;
};

class MovePicker {
 public:
  // Main search.
  // `threats` are the squares attacked by the opponent (see main_entry).
  MovePicker(const Position& pos, Move tt_move, const Histories& histories,
             const ContinuationRefs& continuation, const Refutations& refutations,
             Bitboard threats = 0);
  // Quiescence search: only captures (or evasions when in check).
  MovePicker(const Position& pos, Move tt_move, const Histories& histories,
             const ContinuationRefs& continuation, Bitboard threats = 0);
  // ProbCut: captures that exceed `threshold` according to SEE.
  MovePicker(const Position& pos, Move tt_move, Value threshold, const Histories& histories);

  // Returns Move::none() when there are no moves left.
  Move next(bool skip_quiets = false);

 private:
  enum class Stage {
    MainTT, CaptureInit, GoodCapture, Killer1, Killer2, Counter, QuietInit, Quiet, BadCapture,
    EvasionTT, EvasionInit, Evasion,
    ProbCutTT, ProbCutInit, ProbCut,
    QuiescenceTT, QuiescenceInit, Quiescence,
    Done
  };

  void advance_stage() { stage_ = Stage(int(stage_) + 1); }
  void score_captures();
  void score_quiets();
  void score_evasions();
  ExtMove pop_best();
  bool is_refutation(Move m) const;
  bool is_usable_refutation(Move m) const;
  Move next_good_capture();
  Move next_quiet();
  Move next_other_than_tt();
  Move next_probcut();

  const Position& pos_;
  const Histories& histories_;
  const ContinuationRefs* continuation_;
  Refutations refutations_;
  Move tt_move_;
  Value threshold_;
  Bitboard threats_;
  Stage stage_;

  ExtMove* cur_;
  ExtMove* end_;
  ExtMove* end_bad_;
  MoveList list_;
};

}  // namespace ayano
