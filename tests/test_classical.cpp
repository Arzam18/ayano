#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

#include "board/position.h"
#include "eval/classical.h"
#include "eval/pst.h"
#include "test_framework.h"

using namespace ayano;

namespace {

int evaluate_fen(const std::string& fen) {
  const auto pos = Position::from_fen(fen);
  CHECK(pos.has_value());
  return pos ? int(classical::evaluate(*pos)) : 0;
}

// Flips the board and swaps the colors: for the side to move it is the same position.
std::string mirrored_board(const std::string& board) {
  std::vector<std::string> ranks(1);
  for (const char c : board) {
    if (c == '/') {
      ranks.emplace_back();
    } else {
      const auto letter = static_cast<unsigned char>(c);
      ranks.back() += char(std::isupper(letter) ? std::tolower(letter) : std::toupper(letter));
    }
  }
  std::reverse(ranks.begin(), ranks.end());
  std::string mirrored = ranks.front();
  for (std::size_t i = 1; i < ranks.size(); ++i) mirrored += "/" + ranks[i];
  return mirrored;
}

}  // namespace

TEST(classical_start_position_is_only_worth_the_tempo) {
  CHECK_EQ(int(classical::evaluate(Position::startpos())), classical::kTempo);
}

TEST(classical_positional_terms_cancel_out_in_the_start_position) {
  const classical::PositionalTerms terms = classical::positional_terms(Position::startpos());
  CHECK_EQ(terms.mg, 0);
  CHECK_EQ(terms.eg, 0);
}

TEST(classical_phase_goes_from_endgame_to_middlegame) {
  CHECK_EQ(classical::game_phase(Position::startpos()), classical::kMaxPhase);
  const auto ending = Position::from_fen("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1");
  CHECK(ending.has_value());
  if (ending) CHECK_EQ(classical::game_phase(*ending), 0);
}

TEST(classical_is_symmetric_when_colors_are_swapped) {
  const std::vector<std::string> boards = {
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R",
      "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8",
      "8/8/4k3/8/8/4K3/4P3/8",
  };
  for (const std::string& board : boards) {
    CHECK_EQ(evaluate_fen(board + " w - - 0 1"), evaluate_fen(mirrored_board(board) + " b - - 0 1"));
  }
}

TEST(classical_more_material_scores_higher) {
  const int queen = evaluate_fen("4k3/pppp4/8/8/8/8/PPPP4/3QK3 w - - 0 1");
  const int rook = evaluate_fen("4k3/pppp4/8/8/8/8/PPPP4/3RK3 w - - 0 1");
  const int knight = evaluate_fen("4k3/pppp4/8/8/8/8/PPPP4/3NK3 w - - 0 1");
  const int pawn = evaluate_fen("4k3/pppp4/8/8/8/8/PPPPP3/4K3 w - - 0 1");
  const int equal = evaluate_fen("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1");
  CHECK(queen > rook);
  CHECK(rook > knight);
  CHECK(knight > pawn);
  CHECK(pawn > equal);
}

TEST(classical_pawns_have_no_value_on_the_first_and_last_ranks) {
  for (std::size_t file = 0; file < 8; ++file) {
    CHECK_EQ(classical::kPstMg[PAWN][file], 0);
    CHECK_EQ(classical::kPstMg[PAWN][56 + file], 0);
    CHECK_EQ(classical::kPstEg[PAWN][file], 0);
    CHECK_EQ(classical::kPstEg[PAWN][56 + file], 0);
  }
}
