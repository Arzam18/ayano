#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "board/movegen.h"
#include "core/prng.h"
#include "nnue/accumulator.h"
#include "nnue/network.h"
#include "test_framework.h"

using namespace ayano;
using namespace ayano::nnue;

namespace {

std::unique_ptr<Network> random_network(std::uint64_t seed) {
  auto network = std::make_unique<Network>();
  network->eval_scale = 400;
  Prng rng(seed);
  const auto small = [&rng](int range) {
    return std::int16_t(int(rng.below(std::uint64_t(2 * range + 1))) - range);
  };
  for (auto& w : network->feature_weights) w = small(120);
  for (auto& b : network->feature_bias) b = small(200);
  for (auto& w : network->output_weights) w = small(100);
  for (auto& b : network->output_bias) b = small(2000);
  return network;
}

std::unique_ptr<Network> random_deep_network(std::uint64_t seed) {
  auto network = random_network(seed);
  network->head = Head::Deep;
  Prng rng(seed * 7919 + 1);
  const auto uniform = [&rng](float range) {
    return (float(rng.below(20001)) / 10000.0f - 1.0f) * range;
  };
  // Weights of the first layer over the whole int8 range, to cover the extremes of maddubs.
  for (auto& w : network->l1_weights) w = std::int8_t(int(rng.below(256)) - 128);
  for (auto& b : network->l1_bias) b = uniform(1.0f);
  for (auto& w : network->l2_weights) w = uniform(1.5f);
  for (auto& b : network->l2_bias) b = uniform(0.5f);
  for (auto& w : network->l3_weights) w = uniform(1.5f);
  for (auto& b : network->l3_bias) b = uniform(0.5f);
  return network;
}

using HiddenLayer = std::array<std::array<std::int32_t, kHidden>, COLOR_NB>;

// The hidden layer of both perspectives, adding the row of each piece one value at a time.
HiddenLayer reference_hidden_layer(const Network& network, const Position& pos) {
  HiddenLayer hidden{};
  for (const Color perspective : {WHITE, BLACK}) {
    auto& values = hidden[std::size_t(perspective)];
    for (int i = 0; i < kHidden; ++i) values[std::size_t(i)] = network.feature_bias[std::size_t(i)];
    Bitboard occupied = pos.pieces();
    while (occupied) {
      const Square s = pop_lsb(occupied);
      const int feature = feature_index(perspective, pos.king_square(perspective), pos.piece_on(s), s);
      for (int i = 0; i < kHidden; ++i) {
        values[std::size_t(i)] += network.feature_weights[std::size_t(feature) * kHidden + std::size_t(i)];
      }
    }
  }
  return hidden;
}

// The linear head computed in the most direct way, without accumulators or SIMD.
Value reference_linear_eval(const Network& network, const Position& pos) {
  const HiddenLayer hidden = reference_hidden_layer(network, pos);
  const std::size_t bucket = std::size_t(output_bucket(popcount(pos.pieces())));
  const Color order[2] = {pos.side_to_move(), ~pos.side_to_move()};
  std::int64_t sum = 0;
  for (std::size_t side = 0; side < 2; ++side) {
    const auto& values = hidden[std::size_t(order[side])];
    const std::int16_t* weights = network.output_weights.data() + (bucket * 2 + side) * kHidden;
    for (int i = 0; i < kHidden; ++i) {
      const std::int64_t x = std::clamp(values[std::size_t(i)], 0, kQuantActivation);
      sum += x * x * weights[i];
    }
  }
  const std::int64_t scaled = sum / kQuantActivation + network.output_bias[bucket];
  return Value(scaled * network.eval_scale / (kQuantActivation * kQuantWeight));
}

// The deep head computed in the most direct way, without accumulators or SIMD.
Value reference_deep_eval(const Network& network, const Position& pos) {
  const HiddenLayer hidden = reference_hidden_layer(network, pos);
  std::array<int, kDeepInputs> inputs{};
  const Color order[2] = {pos.side_to_move(), ~pos.side_to_move()};
  for (int side = 0; side < 2; ++side) {
    const auto& values = hidden[std::size_t(order[side])];
    for (int i = 0; i < kPairs; ++i) {
      const int a = std::clamp(values[std::size_t(i)], 0, kQuantActivation);
      const int b = std::clamp(values[std::size_t(i + kPairs)], 0, kQuantActivation);
      inputs[std::size_t(side * kPairs + i)] = (a * b) >> kPairShift;
    }
  }
  const std::size_t bucket = std::size_t(output_bucket(popcount(pos.pieces())));
  const auto screlu = [](float x) {
    const float c = std::clamp(x, 0.0f, 1.0f);
    return c * c;
  };
  std::array<float, kDeepL1> first{};
  for (std::size_t o = 0; o < first.size(); ++o) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      // [bucket][group of 4 inputs][neuron][input within the group]
      sum += inputs[i] * network.l1_weights[((bucket * kDeepInputs / 4 + i / 4) * kDeepL1 + o) * 4 + i % 4];
    }
    first[o] = screlu(float(sum) / float(kPairMax * kDeepWeightScale) + network.l1_bias[bucket * kDeepL1 + o]);
  }
  std::array<float, kDeepL2> second{};
  for (std::size_t k = 0; k < second.size(); ++k) {
    float sum = network.l2_bias[bucket * kDeepL2 + k];
    for (std::size_t o = 0; o < first.size(); ++o) {
      sum += network.l2_weights[(bucket * kDeepL1 + o) * kDeepL2 + k] * first[o];
    }
    second[k] = screlu(sum);
  }
  // Eight partial sums by remainder modulo 8, joined in pairs, and the bias at the end.
  std::array<float, 8> lanes{};
  for (std::size_t k = 0; k < second.size(); ++k) {
    lanes[k % 8] = lanes[k % 8] + network.l3_weights[bucket * kDeepL2 + k] * second[k];
  }
  const float sum = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
  const float output = network.l3_bias[bucket] + sum;
  return Value(static_cast<int>(output * float(network.eval_scale)));
}

struct Frame {
  Position pos;
  Move move;
};

const std::vector<std::string> kHeadTestFens = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/4k3/8/8/3K4/4P3/8 b - - 0 1",
};

}  // namespace

// The SIMD path of the linear head must give exactly the same as the direct computation.
TEST(linear_head_matches_the_direct_computation) {
  for (const std::uint64_t seed : {3u, 4u, 5u}) {
    const auto network = random_network(seed);
    // The output weights cover the whole valid range, and with this scale the last division does
    // not hide small differences.
    Prng rng(seed + 100);
    for (auto& w : network->output_weights) w = std::int16_t(int(rng.below(257)) - 128);
    network->eval_scale = kQuantActivation * kQuantWeight;
    for (const std::string& fen : kHeadTestFens) {
      const auto pos = Position::from_fen(fen);
      CHECK(pos.has_value());
      if (!pos) continue;
      CHECK_EQ(evaluate_from_scratch(*network, *pos), reference_linear_eval(*network, *pos));
    }
  }
}

// The SIMD path of the deep head must give exactly the same as the direct computation.
TEST(deep_head_matches_the_direct_computation) {
  for (const std::uint64_t seed : {3u, 4u, 5u}) {
    const auto network = random_deep_network(seed);
    for (const std::string& fen : kHeadTestFens) {
      const auto pos = Position::from_fen(fen);
      CHECK(pos.has_value());
      if (!pos) continue;
      CHECK_EQ(evaluate_from_scratch(*network, *pos), reference_deep_eval(*network, *pos));
    }
  }
}

TEST(incremental_deep_head_matches_recomputation) {
  const auto network = random_deep_network(17);
  std::mt19937 rng(5);
  auto stack = std::make_unique<AccumulatorStack>();
  for (int game = 0; game < 12; ++game) {
    std::vector<Frame> frames(1);
    frames[0] = {Position::startpos(), Move::none()};
    stack->reset();
    const auto get_entry = [&frames](int ply) -> const Frame& { return frames[std::size_t(ply)]; };
    for (int ply = 0; ply < 60; ++ply) {
      if (rng() % 2 == 0) {
        CHECK_EQ(stack->evaluate(*network, ply, get_entry),
                 evaluate_from_scratch(*network, frames[std::size_t(ply)].pos));
      }
      const MoveList moves = legal_moves(frames[std::size_t(ply)].pos);
      if (moves.empty()) break;
      const Move m = moves[rng() % moves.size()].move;
      frames[std::size_t(ply)].move = m;
      frames.push_back({frames[std::size_t(ply)].pos.after(m), Move::none()});
      stack->on_move(ply + 1);
    }
  }
}

TEST(deep_head_is_symmetric_when_colors_are_swapped) {
  const auto network = random_deep_network(23);
  const auto white = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
  const auto black = Position::from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3");
  CHECK(white && black);
  if (!white || !black) return;
  CHECK_EQ(evaluate_from_scratch(*network, *white), evaluate_from_scratch(*network, *black));
}

TEST(deep_head_is_saved_and_loaded_unchanged) {
  const auto original = random_deep_network(8);
  original->eval_scale = 155;
  const std::string path = "test_deep_network.nnue";
  std::string error;
  CHECK(save_network_file(*original, path, &error));
  CHECK(load_network_file(path, &error));
  const Network* loaded = active_network();
  CHECK(loaded != nullptr);
  if (loaded) {
    CHECK(loaded->head == Head::Deep);
    CHECK(loaded->feature_weights == original->feature_weights);
    CHECK(loaded->l1_weights == original->l1_weights);
    CHECK(loaded->l1_bias == original->l1_bias);
    CHECK(loaded->l2_weights == original->l2_weights);
    CHECK(loaded->l3_bias == original->l3_bias);
    CHECK_EQ(loaded->eval_scale, 155);
    CHECK_EQ(evaluate_from_scratch(*loaded, Position::startpos()),
             evaluate_from_scratch(*original, Position::startpos()));
  }
  std::remove(path.c_str());
  CHECK(init(&error));  // restores the embedded network for the rest of the tests
}

// A NaN or an outsized weight would give meaningless evaluations or an overflowed integer.
TEST(deep_head_with_invalid_values_is_rejected) {
  const std::string path = "test_invalid_deep_network.nnue";
  for (const float bad : {std::nanf(""), 1e30f, -20000.0f}) {
    auto network = random_deep_network(9);
    network->l2_weights[40] = bad;
    std::string error;
    CHECK(save_network_file(*network, path, &error));
    CHECK(!load_network_file(path, &error));
    CHECK(!error.empty());
  }
  std::remove(path.c_str());
}

// If the incremental path and the recomputation differed in a single bit, the network would
// evaluate differently depending on how the position was reached.
TEST(incremental_accumulator_matches_recomputation) {
  const auto network = random_network(7);
  const std::vector<std::string> fens = {
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      // With lone kings that move freely, almost every move changes their bucket or their flank.
      "8/8/3k4/8/8/4K3/8/8 w - - 0 1",
  };

  std::mt19937 rng(99);
  auto stack = std::make_unique<AccumulatorStack>();
  for (const std::string& fen : fens) {
    for (int game = 0; game < 20; ++game) {
      const auto start = Position::from_fen(fen);
      CHECK(start.has_value());
      if (!start) return;

      std::vector<Frame> frames(1);
      frames[0].pos = *start;
      frames[0].move = Move::none();
      stack->reset();

      const auto get_entry = [&frames](int ply) -> const Frame& {
        return frames[std::size_t(ply)];
      };

      for (int ply = 0; ply < 80; ++ply) {
        // It is only evaluated sometimes, to exercise the lazy computation over several plies.
        if (rng() % 3 == 0) {
          CHECK_EQ(stack->evaluate(*network, ply, get_entry),
                   evaluate_from_scratch(*network, frames[std::size_t(ply)].pos));
        }
        const MoveList moves = legal_moves(frames[std::size_t(ply)].pos);
        if (moves.empty()) break;
        const Move m = moves[rng() % moves.size()].move;
        frames[std::size_t(ply)].move = m;
        frames.push_back({frames[std::size_t(ply)].pos.after(m), Move::none()});
        stack->on_move(ply + 1);
      }
    }
  }
}

// The cache stores sums of a specific network: after changing networks it must not reuse them.
TEST(accumulator_cache_does_not_survive_another_network) {
  const auto first = random_network(31);
  const auto second = random_network(32);
  auto stack = std::make_unique<AccumulatorStack>();
  std::vector<Frame> frames(1);
  frames[0] = {Position::startpos(), Move::none()};
  const auto get_entry = [&frames](int ply) -> const Frame& { return frames[std::size_t(ply)]; };

  stack->reset();
  (void)stack->evaluate(*first, 0, get_entry);
  stack->reset();
  CHECK_EQ(stack->evaluate(*second, 0, get_entry), evaluate_from_scratch(*second, frames[0].pos));
}

TEST(null_move_keeps_the_accumulator) {
  const auto network = random_network(11);
  auto stack = std::make_unique<AccumulatorStack>();
  std::vector<Frame> frames(2);
  frames[0] = {Position::startpos(), Move::null()};
  frames[1] = {frames[0].pos.after_null(), Move::none()};
  const auto get_entry = [&frames](int ply) -> const Frame& { return frames[std::size_t(ply)]; };

  stack->reset();
  (void)stack->evaluate(*network, 0, get_entry);
  stack->on_null_move(1);
  CHECK_EQ(stack->evaluate(*network, 1, get_entry),
           evaluate_from_scratch(*network, frames[1].pos));
}

TEST(network_is_symmetric_when_colors_are_swapped) {
  const auto network = random_network(21);
  const auto white = Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3");
  const auto black = Position::from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3");
  CHECK(white && black);
  if (!white || !black) return;
  CHECK_EQ(evaluate_from_scratch(*network, *white), evaluate_from_scratch(*network, *black));
}

// With the whole layer saturated and the weights at their limit, the sum does not fit in 32 bits.
// The network file allows these weights, so the evaluation must still be exact.
TEST(network_output_does_not_overflow_with_extreme_weights) {
  auto network = std::make_unique<Network>();
  network->eval_scale = 1;
  for (const std::int16_t weight : {std::int16_t(128), std::int16_t(-128)}) {
    network->output_weights.fill(weight);
    network->feature_bias.fill(std::int16_t(kQuantActivation));
    CHECK_EQ(evaluate_from_scratch(*network, Position::startpos()), Value(kHidden * weight / 32));
    // With the whole layer switched off the weights do not count, but the NEON path adds them up.
    network->feature_bias.fill(0);
    CHECK_EQ(evaluate_from_scratch(*network, Position::startpos()), Value(0));
  }
}

TEST(feature_index_is_mirrored_when_the_king_crosses) {
  CHECK(!is_mirrored(D1));
  CHECK(is_mirrored(E1));
  // With the king on the kingside, a1 and h1 swap their indices.
  CHECK_EQ(feature_index(WHITE, E1, W_ROOK, A1), feature_index(WHITE, D1, W_ROOK, H1));
  // Same type of own piece from Black's perspective, with the board flipped.
  CHECK_EQ(feature_index(WHITE, A1, W_PAWN, E2), feature_index(BLACK, A8, B_PAWN, E7));
}

// It must match the trainer's layout: otherwise, the network would evaluate another position.
TEST(king_bucket_depends_on_its_relative_square) {
  CHECK_EQ(king_bucket(WHITE, A1), 0);
  CHECK_EQ(king_bucket(WHITE, D1), 3);
  CHECK_EQ(king_bucket(WHITE, A2), 4);
  CHECK_EQ(king_bucket(WHITE, D2), 5);
  CHECK_EQ(king_bucket(WHITE, A3), 6);
  CHECK_EQ(king_bucket(WHITE, D4), 6);
  CHECK_EQ(king_bucket(WHITE, A5), 7);
  CHECK_EQ(king_bucket(WHITE, D8), 7);
}

TEST(king_bucket_is_symmetric) {
  for (int rank = 0; rank < 8; ++rank) {
    for (int file = 0; file < 8; ++file) {
      const Square s = make_square(file, rank);
      const int bucket = king_bucket(WHITE, s);
      CHECK(bucket >= 0 && bucket < kKingBuckets);
      CHECK_EQ(bucket, king_bucket(WHITE, make_square(7 - file, rank)));
      CHECK_EQ(bucket, king_bucket(BLACK, make_square(file, 7 - rank)));
    }
  }
}

TEST(feature_index_depends_on_the_king_bucket) {
  const int base = feature_index(WHITE, A1, W_PAWN, E2);
  CHECK_EQ(feature_index(WHITE, D1, W_PAWN, E2), base + 3 * kPieceSquareInputs);
  CHECK_EQ(feature_index(WHITE, D8, W_PAWN, E2), base + 7 * kPieceSquareInputs);
  CHECK(feature_index(WHITE, D8, B_KING, H8) < kFeatures);
}

TEST(output_buckets_cover_all_the_material) {
  CHECK_EQ(output_bucket(2), 0);
  CHECK_EQ(output_bucket(32), 7);
  for (int pieces = 2; pieces <= 32; ++pieces) {
    CHECK(output_bucket(pieces) >= 0 && output_bucket(pieces) < kOutputBuckets);
  }
}

TEST(network_rejects_corrupt_files) {
  auto network = std::make_unique<Network>();
  std::string error;
  const std::vector<std::uint8_t> too_short(100, 0);
  CHECK(!parse_network(too_short, *network, &error));
  CHECK(!error.empty());
}

// With larger weights, the 16-bit multiplication of SCReLU would overflow silently.
TEST(network_with_out_of_range_output_weights_is_rejected) {
  auto network = random_network(9);
  network->output_weights[17] = 500;
  const std::string path = "test_out_of_range_network.nnue";
  std::string error;
  CHECK(save_network_file(*network, path, &error));
  CHECK(!load_network_file(path, &error));
  CHECK(!error.empty());
  std::remove(path.c_str());
}

// An invalid scale would produce meaningless evaluations without any other symptom.
TEST(network_with_out_of_range_scale_is_rejected) {
  auto network = random_network(9);
  const std::string path = "test_network_scale.nnue";
  for (const int scale : {0, -200, kMaxEvalScale + 1}) {
    network->eval_scale = scale;
    std::string error;
    CHECK(save_network_file(*network, path, &error));
    CHECK(!load_network_file(path, &error));
    CHECK(!error.empty());
  }
  std::remove(path.c_str());
}

TEST(network_in_the_old_format_is_rejected) {
  const auto network = random_network(9);
  const std::string path = "test_network_format.nnue";
  std::string error;
  CHECK(save_network_file(*network, path, &error));
  std::ifstream in(path, std::ios::binary);
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in),
                                  std::istreambuf_iterator<char>()};
  in.close();
  std::remove(path.c_str());
  CHECK(bytes.size() > 4);
  if (bytes.size() <= 4) return;

  bytes[3] = '1';  // ENQ2 -> ENQ1
  auto parsed = std::make_unique<Network>();
  CHECK(!parse_network(bytes, *parsed, &error));
  CHECK(!error.empty());
}

// If the embedded network does not fit, the engine would play with the classical evaluation.
TEST(embedded_network_is_valid) {
  const auto embedded = embedded_network();
  if (embedded.empty()) return;  // build without an embedded network
  auto network = std::make_unique<Network>();
  std::string error;
  CHECK(parse_network(embedded, *network, &error));
  CHECK(error.empty());
}

TEST(starting_with_the_embedded_network_gives_no_error) {
  std::string error;
  CHECK(init(&error));
  CHECK(error.empty());
}

TEST(saving_a_network_in_a_missing_folder_gives_an_error) {
  const auto network = random_network(9);
  std::string error;
  CHECK(!save_network_file(*network, "folder_that_does_not_exist/network.nnue", &error));
  CHECK(!error.empty());
}

TEST(missing_network_file_gives_an_error) {
  std::string error;
  CHECK(!load_network_file("this_network_does_not_exist.nnue", &error));
  CHECK(!error.empty());
}

TEST(network_is_saved_and_loaded_unchanged) {
  const auto original = random_network(5);
  const std::string path = "test_temporary_network.nnue";
  std::string error;
  CHECK(save_network_file(*original, path, &error));
  CHECK(load_network_file(path, &error));
  const Network* loaded = active_network();
  CHECK(loaded != nullptr);
  if (loaded) {
    CHECK(loaded->feature_weights == original->feature_weights);
    CHECK(loaded->output_weights == original->output_weights);
    CHECK(loaded->output_bias == original->output_bias);
    CHECK_EQ(loaded->eval_scale, original->eval_scale);
  }
  std::remove(path.c_str());
}
