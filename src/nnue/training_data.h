// Format of the training data: 32 bytes per position, shared by the game generator and the trainer.
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "board/position.h"

namespace ayano::nnue {

enum class GameResult : std::uint8_t { Loss = 0, Draw = 1, Win = 2 };

struct PackedPosition {
  std::uint64_t occupancy;
  std::array<std::uint8_t, 16> pieces;  // one piece per nibble, in square order
  std::int16_t score;                   // from the point of view of the side to move
  std::uint8_t result;                  // GameResult, also relative to the side to move
  std::uint8_t side_to_move;
  std::array<std::uint8_t, 4> reserved;
};
static_assert(sizeof(PackedPosition) == 32);

PackedPosition pack_position(const Position& pos, Value score, GameResult result);

// An unpacked position, ready to compute the inputs of the network.
struct UnpackedPosition {
  std::array<Piece, 32> pieces;
  std::array<Square, 32> squares;
  int count = 0;
  Color side_to_move = WHITE;
  std::array<Square, COLOR_NB> kings{};
};

UnpackedPosition unpack_position(const PackedPosition& packed);

// FEN of the record, without castling rights or en passant, which the format does not store.
std::string to_fen(const PackedPosition& packed);

// Checks a record read from a file before using it to index the network.
bool is_valid(const PackedPosition& packed);

}  // namespace ayano::nnue
