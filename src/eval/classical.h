// Handwritten classical evaluation. It has two uses: generating the first training data for the
// NNUE network, and serving as a fallback if no network is available.
#pragma once

#include "board/position.h"

namespace ayano::classical {

inline constexpr int kMaxPhase = 24;
inline constexpr int kTempo = 12;

// Everything that does not come from the material and piece-square tables, as seen by White.
struct PositionalTerms {
  int mg = 0;
  int eg = 0;
};

PositionalTerms positional_terms(const Position& pos);

// Pieces left on the board: 0 in a pawn endgame, kMaxPhase with all of them.
int game_phase(const Position& pos);

// Value in centipawns from the point of view of the side to move.
Value evaluate(const Position& pos);

}  // namespace ayano::classical
