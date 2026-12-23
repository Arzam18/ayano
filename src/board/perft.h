// Perft: counts the nodes of the tree of legal moves up to a given depth.
#pragma once

#include <cstdint>

#include "board/position.h"

namespace ayano {

std::uint64_t perft(const Position& pos, int depth);

// Prints the count for each root move and returns the total.
std::uint64_t perft_divide(const Position& pos, int depth);

}  // namespace ayano
