// Staged generation of pseudo-legal moves. The search generates only what it needs (captures first)
// and checks legality right before playing.
#pragma once

#include <algorithm>
#include <array>
#include <string_view>

#include "board/position.h"

namespace ayano {

struct ExtMove {
  Move move;
  int value;
};

enum class GenType { Captures, Quiets, Evasions, NonEvasions };

class MoveList {
 public:
  MoveList() : size_(0) {}

  void push_back(Move m) { items_[size_++] = {m, 0}; }
  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  ExtMove& operator[](std::size_t i) { return items_[i]; }
  const ExtMove& operator[](std::size_t i) const { return items_[i]; }
  ExtMove* begin() { return items_.data(); }
  ExtMove* end() { return items_.data() + size_; }
  const ExtMove* begin() const { return items_.data(); }
  const ExtMove* end() const { return items_.data() + size_; }
  void resize_to(const ExtMove* end) { size_ = std::size_t(end - items_.data()); }

  bool contains(Move m) const {
    return std::any_of(begin(), end(), [m](const ExtMove& entry) { return entry.move == m; });
  }

 private:
  std::array<ExtMove, MAX_MOVES> items_;
  std::size_t size_;
};

// Writes the moves starting at `list` and returns the new end. Requirements: Evasions only when in
// check; Captures, Quiets and NonEvasions only when not in check.
template <GenType Type>
ExtMove* generate(const Position& pos, ExtMove* list);

MoveList generate_moves(const Position& pos, GenType type);
MoveList legal_moves(const Position& pos);

// Returns Move::none() if the text is not a legal move in this position.
Move parse_uci_move(const Position& pos, std::string_view text);

}  // namespace ayano
