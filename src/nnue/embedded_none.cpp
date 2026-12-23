// Default version: no embedded network. When nets/default.nnue exists, CMake compiles instead a
// file generated with the network's data.
#include "nnue/network.h"

#ifndef AYANO_HAS_EMBEDDED_NET

namespace ayano::nnue {

std::span<const std::uint8_t> embedded_network() { return {}; }

}  // namespace ayano::nnue

#endif
