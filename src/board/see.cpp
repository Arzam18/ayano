// Static exchange evaluation (SEE): decides whether a series of captures on a square wins at least
// `threshold`, without actually moving any piece.
#include "board/position.h"

namespace ayano {

namespace {

PieceType least_valuable(const Position& pos, Bitboard attackers) {
  for (const PieceType pt : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN}) {
    if (attackers & pos.pieces(pt)) return pt;
  }
  return KING;
}

}  // namespace

bool Position::see_ge(Move m, Value threshold) const {
  if (m.kind() != MoveKind::Normal) return threshold <= 0;

  const Square from = m.from();
  const Square to = m.to();

  // `balance` is the gain of the side that has just captured if everything ends here.
  Value balance = see_value(type_of(board_[to])) - threshold;
  if (balance < 0) return false;
  balance -= see_value(type_of(board_[from]));
  if (balance >= 0) return true;

  Bitboard occupied = (pieces() ^ square_bb(from)) | square_bb(to);
  Bitboard attackers = attackers_to(to, occupied) & occupied;
  const Bitboard diagonal_sliders = pieces(BISHOP, QUEEN);
  const Bitboard straight_sliders = pieces(ROOK, QUEEN);
  Color side = ~stm_;

  while (true) {
    // Approximation: a piece pinned to its king does not take part in the exchange.
    const Bitboard side_attackers = attackers & by_color_[side] & ~blockers_[side];
    if (!side_attackers) break;

    const PieceType attacker = least_valuable(*this, side_attackers);
    side = ~side;
    balance = -balance - 1 - see_value(attacker);

    if (balance >= 0) {
      // The king cannot capture if the square is still defended.
      if (attacker == KING && (attackers & by_color_[side])) side = ~side;
      break;
    }

    occupied ^= square_bb(lsb(side_attackers & pieces(attacker)));
    if (attacker == PAWN || attacker == BISHOP || attacker == QUEEN) {
      attackers |= attacks::bishop(to, occupied) & diagonal_sliders;
    }
    if (attacker == ROOK || attacker == QUEEN) {
      attackers |= attacks::rook(to, occupied) & straight_sliders;
    }
    attackers &= occupied;
  }

  return side != stm_;
}

}  // namespace ayano
