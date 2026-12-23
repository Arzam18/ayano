// "Cuckoo" table of the reversible piece moves (all except those of pawns). Given the Zobrist key
// difference between two positions, it says whether a single one of those moves leads from one to
// the other: that way the search sees that a side can repeat a position before playing it. The
// technique is by Marcel van Kervinck, and almost all the strong open-source engines use it.
#pragma once

#include "core/types.h"

namespace ayano::cuckoo {

// Number of distinct piece moves on an empty board, counting both colors.
inline constexpr int kReversibleMoves = 3668;

// attacks::init() and zobrist::init() must be called first. Returns how many moves it stored: if
// there are not kReversibleMoves of them, the table is useless and find() will not find anything.
int init();

// Move whose key difference, including the change of turn, is `delta`; Move::none() if there is
// none. The move is stored with its origin on the lower square: it can go in either direction.
Move find(Key delta);

}  // namespace ayano::cuckoo
