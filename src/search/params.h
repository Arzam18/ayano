// Numeric parameters of the search. They are gathered here so that they can be tuned with test
// games without touching the logic. In the normal build they are constants; with AYANO_TUNE they
// become variables that can be changed through UCI options. scripts/spsa.py tunes them by playing
// games, without leaving the minimum and maximum of each one.
#pragma once

#include <array>
#include <string_view>

// X(name, value, minimum, maximum)
#define AYANO_SEARCH_PARAMS(X)         \
  /* Aspiration window */                \
  X(kAspirationDelta, 13, 5, 40)         \
  /* Pruning before generating moves */  \
  X(kRazorMaxDepth, 4, 1, 8)             \
  X(kRazorMargin, 328, 100, 700)         \
  X(kRfpMaxDepth, 8, 4, 14)              \
  X(kRfpMargin, 59, 30, 160)             \
  X(kRfpImprovingBonus, 54, 0, 140)      \
  X(kNullMoveMinDepth, 3, 1, 6)          \
  X(kNullMoveBase, 4, 2, 6)              \
  X(kNullMoveDepthDivisor, 3, 2, 6)      \
  X(kNullMoveEvalDivisor, 194, 80, 400)  \
  X(kNullMoveMaxEvalReduction, 3, 1, 6)  \
  X(kNullMoveVerifyDepth, 14, 8, 24)     \
  X(kProbCutMinDepth, 5, 3, 9)           \
  X(kProbCutMargin, 191, 80, 400)        \
  X(kProbCutImprovingBonus, 51, 0, 120)  \
  X(kIirMinDepth, 4, 2, 8)               \
  /* Depth corrected in hindsight: minimum parent reduction to extend or to reduce, and the */ \
  /* evaluation margin to reduce. A minimum reduction of 20 disables that adjustment. */ \
  X(kHindsightExtendReduction, 3, 1, 20) \
  X(kHindsightReduceReduction, 2, 1, 20) \
  X(kHindsightMargin, 94, 20, 300)      \
  /* Clear cutoff that counts as one ply deeper, and weight of the correction in reductions */ \
  X(kHistoryBoostMargin, 77, 30, 300)    \
  X(kComplexityLmrDivisor, 133, 40, 400) \
  /* Pruning inside the move loop */     \
  X(kLmpBase, 3, 1, 8)                   \
  X(kFutilityMaxDepth, 9, 4, 14)         \
  X(kFutilityBase, 60, 20, 220)          \
  X(kFutilityPerDepth, 88, 40, 220)      \
  X(kCaptureFutilityMaxDepth, 7, 3, 12)  \
  X(kCaptureFutilityBase, 232, 60, 400)  \
  X(kCaptureFutilityPerDepth, 271, 60, 400) \
  X(kCaptureHistoryDivisor, 7, 3, 16)    \
  X(kSeeCaptureMargin, 89, 30, 220)      \
  X(kSeeQuietMargin, 25, 8, 80)          \
  X(kHistoryPruneMaxDepth, 5, 2, 9)      \
  X(kHistoryPruneMargin, 2861, 800, 8000) \
  X(kHistoryToLmrDepth, 6099, 2000, 16000) \
  /* Extensions */                       \
  X(kSingularMinDepth, 6, 4, 10)         \
  X(kSingularTtDepthMargin, 3, 1, 5)     \
  X(kDoubleExtensionMargin, 23, 4, 60)   \
  X(kTripleExtensionMargin, 91, 30, 240) \
  /* Late move reductions (hundredths) */ \
  X(kLmrBase, 72, 20, 140)               \
  X(kLmrDivisor, 236, 150, 340)          \
  X(kLmrStatScoreDivisor, 13051, 4000, 24000) \
  X(kLmrDeeperMargin, 38, 10, 100)       \
  X(kLmrShallowerMargin, 12, 2, 40)      \
  /* Quiescence search */                \
  X(kQsFutilityMargin, 164, 60, 400)     \
  X(kQsSeeMargin, -75, -200, 0)          \
  /* History */                          \
  X(kHistoryBonusScale, 133, 60, 400)    \
  X(kHistoryBonusOffset, 97, 0, 300)    \
  X(kHistoryBonusMax, 1870, 600, 4000)   \
  X(kHistoryMalusScale, 263, 60, 500)    \
  X(kHistoryMalusOffset, 69, 0, 300)     \
  X(kHistoryMalusMax, 748, 600, 4000)    \
  /* Evaluation correction */            \
  X(kCorrectionScale, 233, 64, 512)      \
  X(kCorrectionPawnWeight, 66, 0, 160)   \
  X(kCorrectionMinorWeight, 37, 0, 160)  \
  X(kCorrectionNonPawnWeight, 64, 0, 160) \
  X(kCorrectionContinuationWeight, 50, 0, 160) \
  X(kCorrectionDivisor, 504, 128, 1024)

namespace ayano::params {

#ifdef AYANO_TUNE
#define AYANO_DECLARE_PARAM(name, value, low, high) inline int name = value;
#else
#define AYANO_DECLARE_PARAM(name, value, low, high) inline constexpr int name = value;
#endif

AYANO_SEARCH_PARAMS(AYANO_DECLARE_PARAM)

#undef AYANO_DECLARE_PARAM

// Depth below which the aspiration window is not used.
inline constexpr int kAspirationMinDepth = 4;

#ifdef AYANO_TUNE
struct TunableParam {
  std::string_view name;
  int* value;
  int low;
  int high;
};

#define AYANO_LIST_PARAM(name, value, low, high) TunableParam{#name, &name, low, high},
inline const auto kTunableParams = std::array{AYANO_SEARCH_PARAMS(AYANO_LIST_PARAM)};
#undef AYANO_LIST_PARAM
#endif

}  // namespace ayano::params
