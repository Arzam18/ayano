// CPU trainer of the NNUE network. The input is sparse (about 30 of 768 inputs active per
// perspective), so backpropagation only touches a fraction of the weights, and a few threads are
// enough to train without a GPU.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "nnue/network.h"
#include "nnue/training_data.h"

namespace ayano::train {

// Floating-point weights, before quantizing.
struct FloatNetwork {
  std::vector<float> feature_weights;  // [input][neuron]
  std::vector<float> feature_bias;
  std::vector<float> output_weights;  // [bucket][2 * neuron]
  std::vector<float> output_bias;

  FloatNetwork();
  void randomize(std::uint64_t seed);
  std::size_t parameter_count() const;
};

struct TrainConfig {
  int epochs = 10;
  std::size_t batch_size = 4096;
  int threads = 4;
  float learning_rate = 0.001f;
  float final_learning_rate = 0.00002f;
  // 0: only the search evaluation, 1: only the game result. With few games 0 is better: many
  // positions share a single result and the network ends up memorizing noise.
  float wdl_weight = 0.0f;
  int eval_scale = nnue::kDefaultEvalScale;
  float weight_clip = 1.98f;
  std::uint64_t seed = 1;
  std::string output_prefix = "nets/run";
};

// Reason why it is not possible to train with this configuration, if there is one.
std::optional<std::string> config_error(const TrainConfig& config);

// Active inputs of a position for both perspectives.
struct Features {
  std::array<std::uint16_t, 32> own;
  std::array<std::uint16_t, 32> other;
  int count = 0;
  int bucket = 0;
};

Features extract_features(const nnue::PackedPosition& packed);

// Expected value that the network must predict, in the interval [0, 1].
float training_target(const nnue::PackedPosition& packed, float wdl_weight,
                      int eval_scale = nnue::kDefaultEvalScale);

// Output of the network: multiplied by the scale it gives centipawns.
float forward(const FloatNetwork& network, const Features& features);

// Mean squared error over `samples`.
double mean_loss(const FloatNetwork& network, std::span<const nnue::PackedPosition> samples,
                 float wdl_weight, int eval_scale = nnue::kDefaultEvalScale);

// Full gradient of the loss of one position, exposed so that the tests can check it numerically.
void accumulate_gradient(const FloatNetwork& network, const Features& features, float target,
                         FloatNetwork& gradient);

std::unique_ptr<nnue::Network> quantize(const FloatNetwork& network,
                                        int eval_scale = nnue::kDefaultEvalScale);

// Trains and writes `<prefix>-<epoch>.nnue` after each epoch. Returns false as soon as a network
// cannot be saved: going on would only waste hours of computation.
bool train(FloatNetwork& network, std::vector<nnue::PackedPosition>& samples,
           const TrainConfig& config, std::string* error = nullptr);

}  // namespace ayano::train
