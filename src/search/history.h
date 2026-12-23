// History tables: they remember which moves produced cutoffs in previous searches, to order better
// and prune more wisely.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

#include "core/types.h"

namespace ayano {

using HistoryValue = std::int16_t;

// Update with "gravity": the closer a value is to the limit, the less it grows. It keeps the values
// bounded without having to rescale the tables.
template <int Limit>
inline void update_history(HistoryValue& entry, int bonus) {
  const int clamped = std::clamp(bonus, -Limit, Limit);
  entry = HistoryValue(entry + clamped - entry * std::abs(clamped) / Limit);
}

inline constexpr int kMainHistoryLimit = 7183;
inline constexpr int kCaptureHistoryLimit = 10692;
inline constexpr int kContinuationLimit = 29952;
inline constexpr int kPawnHistoryLimit = 8192;
inline constexpr int kCorrectionLimit = 1024;

inline constexpr std::size_t kPawnHistorySize = 1024;
inline constexpr std::size_t kCorrectionSize = 16384;

template <typename T, std::size_t N>
using Table = std::array<T, N>;

// Main history: [color][origin attacked][destination attacked][origin and destination]. Escaping
// from an attack or walking into one changes a lot what the same move is worth.
using MainHistory = Table<Table<Table<Table<HistoryValue, 4096>, 2>, 2>, COLOR_NB>;

// `threats` are the squares attacked by the opponent; with 0 the same subtable is always used.
template <typename History>
inline auto& main_entry(History& table, Color c, Bitboard threats, Move m) {
  return table[c][(threats >> int(m.from())) & 1][(threats >> int(m.to())) & 1][m.from_to()];
}

using PieceToHistory = Table<Table<HistoryValue, SQUARE_NB>, PIECE_NB>;
using ContinuationTable = Table<Table<PieceToHistory, SQUARE_NB>, PIECE_NB>;
using CorrectionTable = Table<Table<HistoryValue, kCorrectionSize>, COLOR_NB>;

struct Histories {
  MainHistory main;
  // The last index includes NO_PIECE_TYPE for promotions without a capture.
  Table<Table<Table<HistoryValue, PIECE_TYPE_NB + 1>, SQUARE_NB>, PIECE_NB> capture;
  Table<PieceToHistory, kPawnHistorySize> pawn;
  // Indexed by [was in check][was a capture].
  Table<Table<ContinuationTable, 2>, 2> continuation;
  Table<Table<Move, SQUARE_NB>, PIECE_NB> counter_moves;

  CorrectionTable pawn_correction;
  CorrectionTable minor_correction;
  Table<CorrectionTable, COLOR_NB> non_pawn_correction;
  // Correction for the last two moves: [piece and destination of the first][same for the second].
  Table<Table<PieceToHistory, SQUARE_NB>, PIECE_NB> continuation_correction;
  PieceToHistory sentinel;  // what the references before the first node point to
};

}  // namespace ayano
