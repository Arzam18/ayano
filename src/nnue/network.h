// NNUE network: 768 inputs per perspective (piece x square) for each bucket of its own king, a
// hidden layer and a head chosen by the pieces left. The board is mirrored so that the
// perspective's own king is always on the queenside.
//
// There are two heads, and each network file says which one it uses:
// - linear: SCReLU of the hidden layer and one output per bucket (ENQ2 format);
// - deep: pairwise product of the hidden layer and three layers per bucket, of 16, 32 and 1
//   neurons (ENQ3 format). It follows the idea of bullet's 4_multi_layer example (MIT).
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>

#include "board/position.h"

namespace ayano::nnue {

inline constexpr int kPieceSquareInputs = 768;
inline constexpr int kKingBuckets = 8;
inline constexpr int kFeatures = kPieceSquareInputs * kKingBuckets;
#ifndef AYANO_HIDDEN
#define AYANO_HIDDEN 1024
#endif
inline constexpr int kHidden = AYANO_HIDDEN;
static_assert(kHidden > 0 && kHidden % 16 == 0, "AVX2 procesa las neuronas de 16 en 16");
inline constexpr int kOutputBuckets = 8;
inline constexpr int kQuantActivation = 255;  // scale of the input layer (QA)
inline constexpr int kQuantWeight = 64;       // scale of the output layer (QB)
// Centipawns per output unit. Each network stores its own, because it depends on how it was
// trained: a low scale concentrates the precision on balanced positions.
inline constexpr int kDefaultEvalScale = 200;
inline constexpr int kMaxEvalScale = 2000;

// Deep head. Neuron i is multiplied by neuron i + kPairs, both clipped to [0, QA], and the product
// is taken to [0, 127] so that maddubs adds two u8 x i8 products without saturating.
inline constexpr int kPairs = kHidden / 2;
inline constexpr int kDeepInputs = 2 * kPairs;  // the pairs of both perspectives
inline constexpr int kDeepL1 = 16;
inline constexpr int kDeepL2 = 32;
inline constexpr int kPairShift = 9;
inline constexpr int kPairMax = (kQuantActivation * kQuantActivation) >> kPairShift;
inline constexpr int kDeepWeightScale = 64;  // scale of the int8 weights of the first layer
static_assert(kPairMax <= 127, "maddubs suma dos productos u8 x i8 en 16 bits con signo");
static_assert(kPairs % 32 == 0, "AVX2 procesa las parejas de 32 en 32");

enum class Head : std::uint8_t { Linear, Deep };

struct alignas(64) Network {
  std::array<std::int16_t, kFeatures * kHidden> feature_weights;  // [input][neuron]
  std::array<std::int16_t, kHidden> feature_bias;
  // Linear head: [bucket][side to move, side not to move][neuron]
  std::array<std::int16_t, kOutputBuckets * 2 * kHidden> output_weights;
  std::array<std::int16_t, kOutputBuckets> output_bias;
  // Deep head. First layer: [bucket][group of 4 inputs][neuron][input within the group], with the
  // inputs of the side to move first: that way each nonzero group adds its 4 inputs to the 16
  // neurons at once. Second: [bucket][input][neuron], to add several neurons at a time without
  // changing the order of the additions of each one.
  alignas(64) std::array<std::int8_t, kOutputBuckets * kDeepL1 * kDeepInputs> l1_weights;
  std::array<float, kOutputBuckets * kDeepL1> l1_bias;
  std::array<float, kOutputBuckets * kDeepL1 * kDeepL2> l2_weights;
  std::array<float, kOutputBuckets * kDeepL2> l2_bias;
  std::array<float, kOutputBuckets * kDeepL2> l3_weights;
  std::array<float, kOutputBuckets> l3_bias;
  std::int32_t eval_scale;
  Head head = Head::Linear;
};

// Mirrors the square if the king of that perspective is on files e-h.
constexpr bool is_mirrored(Square king) { return file_of(king) >= 4; }

// Bucket for the king's square, seen from its side and mirrored to the queenside: one row per rank
// and four columns. It is finer where the king spends most of the game. It must match the
// trainer's. The network file does not describe it: if it changes with the same number of buckets,
// change the `kMagic` constants too, so that the previous networks are rejected. It reduces the
// layout of bullet's example to 8 buckets, and matches Halogen's.
inline constexpr std::array<std::uint8_t, 32> kKingBucketLayout = {
    0, 1, 2, 3,  //
    4, 4, 5, 5,  //
    6, 6, 6, 6,  //
    6, 6, 6, 6,  //
    7, 7, 7, 7,  //
    7, 7, 7, 7,  //
    7, 7, 7, 7,  //
    7, 7, 7, 7,
};

constexpr int king_bucket(Color perspective, Square king) {
  const int square = king ^ (perspective == BLACK ? 56 : 0);
  const int file = square & 7;
  return kKingBucketLayout[std::size_t((square >> 3) * 4 + (file < 4 ? file : 7 - file))];
}

constexpr int feature_index(Color perspective, Square king, Piece pc, Square s) {
  int square = s ^ (perspective == BLACK ? 56 : 0);
  if (is_mirrored(king)) square ^= 7;
  const int side = color_of(pc) == perspective ? 0 : 6;
  return king_bucket(perspective, king) * kPieceSquareInputs + (side + type_of(pc)) * 64 + square;
}

// If the king changes flank or bucket, all the inputs of that perspective change.
constexpr bool needs_refresh(Color perspective, Square before, Square after) {
  return is_mirrored(before) != is_mirrored(after) ||
         king_bucket(perspective, before) != king_bucket(perspective, after);
}

constexpr int output_bucket(int piece_count) { return (piece_count - 2) / 4; }

// Network in use, or nullptr if there is only the classical evaluation.
const Network* active_network();

// Loads the network embedded in the executable, if there is one. Returns false if it exists but is
// not valid: the engine would keep working, although only with the classical evaluation.
bool init(std::string* error = nullptr);

bool load_network_file(const std::string& path, std::string* error);
bool save_network_file(const Network& network, const std::string& path, std::string* error);
bool parse_network(std::span<const std::uint8_t> bytes, Network& network, std::string* error);

// Data of the network embedded at compile time; empty if none was embedded.
std::span<const std::uint8_t> embedded_network();

}  // namespace ayano::nnue
