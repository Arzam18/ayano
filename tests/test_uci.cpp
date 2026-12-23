#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#include "board/movegen.h"
#include "board/position.h"
#include "nnue/network.h"
#include "search/timeman.h"
#include "test_framework.h"
#include "uci/uci.h"

using namespace ayano;

namespace {

// Runs UCI commands and captures what the engine writes to the standard output.
class UciSession {
 public:
  UciSession() : saved_(std::cout.rdbuf(buffer_.rdbuf())) {}
  ~UciSession() {
    // With the search stopped, nobody writes anymore to the buffer that is being removed.
    uci_.execute("stop");
    uci_.execute("wait");
    std::cout.rdbuf(saved_);
  }
  UciSession(const UciSession&) = delete;
  UciSession& operator=(const UciSession&) = delete;

  std::string run(const std::string& line) {
    buffer_.str("");
    uci_.execute(line);
    return buffer_.str();
  }

  // Sends a command without touching the buffer: it can be used with a search in progress.
  void send(const std::string& line) { uci_.execute(line); }

  // Starts a search without reading the output: its thread is already writing to the buffer.
  void start(const std::string& go_line) {
    buffer_.str("");
    uci_.execute(go_line);
  }

  // Sends `line` to the search in progress and waits for it to finish. The buffer is only touched
  // once the thread has finished: emptying it earlier could erase the `bestmove`.
  std::string finish(const std::string& line) {
    uci_.execute(line);
    uci_.execute("wait");
    return buffer_.str();
  }

  // Sends `go` and waits for the search to finish.
  std::string search(const std::string& go_line) {
    start(go_line);
    return finish("wait");
  }

 private:
  std::ostringstream buffer_;
  std::streambuf* saved_;
  Uci uci_;
};

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

int count_lines(const std::string& text, const std::string& start) {
  std::istringstream lines(text);
  int count = 0;
  for (std::string line; std::getline(lines, line);) count += line.starts_with(start);
  return count;
}

constexpr const char* kStartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// A GUI converts each PV to algebraic notation and complains about the first illegal move.
void expect_legal_pvs(const std::string& fen, int depth) {
  const auto root = Position::from_fen(fen);
  CHECK(root.has_value());
  if (!root) return;

  UciSession session;
  session.run("setoption name Use NNUE value false");  // the tree does not depend on the network
  session.run("position fen " + fen);
  std::istringstream reply(session.search("go depth " + std::to_string(depth)));
  int lines = 0;
  for (std::string line; std::getline(reply, line);) {
    const std::size_t start = line.find(" pv ");
    if (start == std::string::npos) continue;
    ++lines;
    Position pos = *root;
    std::istringstream moves(line.substr(start + 4));
    for (std::string text; moves >> text;) {
      const Move move = parse_uci_move(pos, text);
      CHECK(move != Move::none());
      if (move == Move::none()) break;
      pos = pos.after(move);
    }
  }
  CHECK(lines > 0);
}

// How much clock is left after `moves` moves without increment. The search usually goes over the
// target, so twice the target is counted, without exceeding the maximum.
std::int64_t clock_after_game(std::int64_t start, int moves, std::int64_t latency_ms) {
  constexpr int kOverhead = 10;
  std::int64_t clock = start;
  for (int move = 0; move < moves && clock > 0; ++move) {
    SearchLimits limits;
    limits.time_ms[WHITE] = clock;
    TimeManager time;
    time.start(limits, WHITE, 2 * move, kOverhead);
    clock -= std::min(2 * time.optimum_ms(), time.maximum_ms()) + latency_ms;
  }
  return clock;
}

}  // namespace

TEST(uci_identifies_itself_and_declares_options) {
  UciSession session;
  const std::string reply = session.run("uci");
  CHECK(contains(reply, "id name Ayano"));
  CHECK(contains(reply, "id author"));
  CHECK(contains(reply, "option name Hash"));
  CHECK(contains(reply, "option name Threads"));
  CHECK(contains(reply, "uciok"));
  CHECK(contains(session.run("isready"), "readyok"));
}

TEST(uci_applies_moves_to_the_position) {
  UciSession session;
  session.run("position startpos moves e2e4 e7e5 g1f3");
  CHECK(contains(session.run("d"),
                 "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"));
}

TEST(uci_accepts_a_fen_with_moves) {
  UciSession session;
  session.run("position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0 1 moves e2e4");
  CHECK(contains(session.run("d"), "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1"));
}

TEST(uci_rejects_an_invalid_fen_and_keeps_the_position) {
  UciSession session;
  session.run("position startpos");
  CHECK(contains(session.run("position fen this/is/not/a/fen w - - 0 1"), "error"));
  CHECK(contains(session.run("d"), kStartFen));
}

TEST(uci_rejects_an_illegal_move_and_keeps_the_position) {
  UciSession session;
  session.run("position startpos");
  CHECK(contains(session.run("position startpos moves e2e4 e2e5"), "error"));
  CHECK(contains(session.run("d"), kStartFen));
}

TEST(uci_position_without_arguments_is_an_error) {
  UciSession session;
  CHECK(contains(session.run("position"), "error"));
  CHECK(contains(session.run("position something"), "error"));
}

TEST(uci_go_returns_a_move) {
  UciSession session;
  session.run("position startpos");
  const std::string reply = session.search("go depth 4");
  CHECK(contains(reply, "info depth"));
  CHECK(contains(reply, "bestmove"));
  CHECK(!contains(reply, "bestmove 0000"));
}

TEST(uci_go_with_a_clock_answers_quickly) {
  UciSession session;
  session.run("position startpos");
  const std::string reply = session.search("go wtime 200 btime 200 winc 10 binc 10");
  CHECK(contains(reply, "bestmove"));
}

// If the GUI waits in vain for `bestmove`, the engine loses on time, so it must always answer.
TEST(uci_go_with_invalid_values_warns_and_still_answers) {
  UciSession session;
  session.run("position startpos");
  const std::string reply = session.search("go depth many");
  CHECK(contains(reply, "error"));
  CHECK(contains(reply, "bestmove"));
  CHECK(!contains(reply, "bestmove 0000"));
}

TEST(uci_searchmoves_allows_more_parameters_after_it) {
  UciSession session;
  session.run("position startpos");
  const std::string reply = session.search("go searchmoves a2a3 h2h3 depth 3");
  CHECK(!contains(reply, "error"));
  CHECK(contains(reply, "bestmove a2a3") || contains(reply, "bestmove h2h3"));
}

TEST(uci_without_legal_moves_answers_0000) {
  UciSession session;
  session.run("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
  CHECK(contains(session.search("go depth 3"), "bestmove 0000"));
}

TEST(uci_mate_distance_is_reported_in_moves) {
  UciSession session;
  session.run("position fen 6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
  const std::string reply = session.search("go depth 6");
  CHECK(contains(reply, "score mate 1"));
  CHECK(contains(reply, "bestmove a1a8"));
}

TEST(uci_stop_ends_an_infinite_search) {
  UciSession session;
  session.run("position startpos");
  session.start("go infinite");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(contains(session.finish("stop"), "bestmove"));
}

// A GUI may cancel right after `go`: it deserves a valid move too.
TEST(uci_immediate_stop_answers_too) {
  UciSession session;
  session.run("position startpos");
  for (int cycle = 0; cycle < 50; ++cycle) {
    session.start("go infinite");
    const std::string reply = session.finish("stop");
    CHECK(contains(reply, "bestmove"));
    CHECK(!contains(reply, "bestmove 0000"));
  }
}

// UCI forbids answering while pondering: `readyok` must arrive before `bestmove`.
TEST(uci_ponderhit_releases_the_answer) {
  UciSession session;
  session.run("position startpos");
  session.start("go ponder depth 2");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  session.send("isready");
  const std::string reply = session.finish("ponderhit");
  const std::size_t ready = reply.find("readyok");
  const std::size_t best = reply.find("bestmove");
  CHECK(ready != std::string::npos);
  CHECK(best != std::string::npos);
  CHECK(ready < best);
}

TEST(uci_validates_the_options) {
  UciSession session;
  CHECK(contains(session.run("setoption name Hash value 0"), "error"));
  CHECK(contains(session.run("setoption name Hash value plenty"), "error"));
  CHECK(contains(session.run("setoption name Threads value 100000"), "error"));
  CHECK(contains(session.run("setoption name Invented value 1"), "error"));
  CHECK(!contains(session.run("setoption name Hash value 8"), "error"));
  CHECK(!contains(session.run("setoption name Threads value 2"), "error"));
  CHECK(!contains(session.run("setoption name Move Overhead value 50"), "error"));
  CHECK(contains(session.run("setoption name EvalFile value does_not_exist.nnue"), "error"));
}

TEST(uci_small_hash_allows_searching) {
  UciSession session;
  session.run("setoption name Hash value 8");
  session.run("position startpos");
  CHECK(contains(session.search("go depth 3"), "bestmove"));
}

// What was learned with one network is not valid for another: if the new one evaluates everything
// as 0, any other value would come from the hash table or the corrections of the previous one.
TEST(uci_loading_a_network_forgets_what_was_learned) {
  const std::string path = "test_uci_network.nnue";
  const auto blank = std::make_unique<nnue::Network>();
  blank->eval_scale = 400;
  std::string error;
  CHECK(nnue::save_network_file(*blank, path, &error));

  UciSession session;
  session.run("position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w Qkq - 0 1");
  (void)session.search("go depth 8");
  CHECK(contains(session.run("setoption name EvalFile value " + path), "network loaded"));
  CHECK(contains(session.search("go depth 1"), "score cp 0 "));

  std::remove(path.c_str());
  CHECK(nnue::init(&error));  // the following tests must not keep this network
}

TEST(uci_unknown_command_breaks_nothing) {
  UciSession session;
  CHECK(contains(session.run("foobar"), "error"));
  CHECK(session.run("").empty());
  CHECK(contains(session.run("isready"), "readyok"));
}

TEST(uci_accepts_debug_and_register_without_complaining) {
  UciSession session;
  CHECK_EQ(session.run("debug on"), std::string());
  CHECK_EQ(session.run("debug off"), std::string());
  CHECK_EQ(session.run("register later"), std::string());
  CHECK(contains(session.run("isready"), "readyok"));
}

// If the null window cuts off in a PV node, the search is not repeated: it happens above all after
// a mate, because mate distance pruning lowers beta. The line must not inherit another's leftovers.
TEST(uci_pvs_are_legal) {
  expect_legal_pvs("4R3/1k6/4P3/8/1pbP4/2n3P1/1KP4P/5r2 w - - 3 43", 14);
}

// With a very low clock the GUI takes longer to read the lines than the engine takes to write them,
// and that delay is deducted from the clock: only the final result is reported.
TEST(uci_with_a_low_clock_only_reports_the_final_result) {
  UciSession session;
  session.run("position startpos");
  const std::string reply = session.search("go wtime 50 btime 50");
  CHECK_EQ(count_lines(reply, "info depth"), 1);
  CHECK_EQ(count_lines(reply, "bestmove"), 1);
}

// While pondering, the engine's clock does not run: the GUI can read without hurry. The wait is
// generous because on a busy machine 30 ms were not always enough for two iterations.
TEST(uci_reports_while_pondering_even_with_a_low_clock) {
  UciSession session;
  session.run("position startpos");
  session.start("go ponder wtime 50 btime 50");
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  CHECK(count_lines(session.finish("stop"), "info depth") > 1);
}

TEST(uci_reports_every_iteration_when_there_is_time) {
  UciSession session;
  session.run("position startpos");
  CHECK(count_lines(session.search("go movetime 150"), "info depth") > 1);
  CHECK(count_lines(session.search("go depth 6"), "info depth") >= 6);
}

TEST(uci_perft_validates_the_depth) {
  UciSession session;
  CHECK(contains(session.run("perft 0"), "error"));
  CHECK(contains(session.run("perft x"), "error"));
  session.run("position startpos");
  CHECK(contains(session.run("perft 3"), "8902"));
}

TEST(uci_multipv_reports_several_lines) {
  UciSession session;
  session.run("setoption name MultiPV value 3");
  session.run("position startpos");
  const std::string reply = session.search("go depth 5");
  CHECK(contains(reply, "multipv 1"));
  CHECK(contains(reply, "multipv 3"));
}

TEST(time_the_maximum_never_exceeds_the_clock) {
  for (const std::int64_t remaining : {1LL, 5LL, 50LL, 1000LL, 60000LL, 3600000LL}) {
    for (const std::int64_t increment : {0LL, 10LL, 1000LL}) {
      SearchLimits limits;
      limits.time_ms[WHITE] = remaining;
      limits.increment_ms[WHITE] = increment;
      TimeManager time;
      time.start(limits, WHITE, 20, 10);
      CHECK(time.optimum_ms() >= 1);
      CHECK(time.optimum_ms() <= time.maximum_ms());
      CHECK(time.maximum_ms() <= std::max<std::int64_t>(remaining, 1));
    }
  }
}

// Windows can delay a thread by a 15.6 ms tick or more: an excess of 16 ms over the limit was
// measured with 86 ms on the clock. With a low clock, that pause must not cost the game.
TEST(time_leaves_a_cushion_with_a_low_clock) {
  constexpr int kOverhead = 10;
  for (const std::int64_t remaining : {24LL, 50LL, 86LL, 120LL, 200LL, 500LL}) {
    for (const std::int64_t increment : {0LL, 10LL, 50LL, 100LL}) {
      SearchLimits limits;
      limits.time_ms[WHITE] = remaining;
      limits.increment_ms[WHITE] = increment;
      TimeManager time;
      time.start(limits, WHITE, 200, kOverhead);
      CHECK(remaining - time.maximum_ms() >= 2 * kOverhead);
      CHECK(time.maximum_ms() * 10 <= remaining * 7);
    }
  }
}

// Every move costs clock time even without thinking: with Cute Chess, 3 to 6 ms were measured
// between `go` and `bestmove`. Without increment, the clock must last a long game.
TEST(time_without_increment_lasts_a_long_game) {
  constexpr int kMoves = 120;
  constexpr std::int64_t kLatencyMs = 4;
  for (const std::int64_t start : {2000LL, 5000LL, 60000LL, 300000LL}) {
    CHECK(clock_after_game(start, kMoves, kLatencyMs) > 0);
  }
}

TEST(time_without_increment_moves_at_once_with_a_low_clock) {
  SearchLimits limits;
  limits.time_ms[WHITE] = 400;
  TimeManager time;
  time.start(limits, WHITE, 200, 10);
  CHECK_EQ(time.optimum_ms(), std::int64_t(1));
  CHECK_EQ(time.maximum_ms(), std::int64_t(1));
}

// A large overhead is usually a precaution: the reserve must still leave the engine time to think.
TEST(time_a_large_overhead_does_not_take_the_whole_clock) {
  SearchLimits limits;
  limits.time_ms[WHITE] = 5000;
  TimeManager time;
  time.start(limits, WHITE, 20, 100);
  CHECK(time.optimum_ms() > 50);
}

// With an increment or a moves-to-go control, the allocation must still be the measured one.
TEST(time_the_reserve_does_not_touch_the_measured_allocation) {
  SearchLimits long_game;
  long_game.time_ms[WHITE] = 60000;
  long_game.increment_ms[WHITE] = 1000;
  TimeManager with_increment;
  with_increment.start(long_game, WHITE, 20, 10);
  CHECK_EQ(with_increment.optimum_ms(), std::int64_t(2139));
  CHECK_EQ(with_increment.maximum_ms(), std::int64_t(12228));

  SearchLimits small_increment;
  small_increment.time_ms[WHITE] = 1000;
  small_increment.increment_ms[WHITE] = 10;
  TimeManager same_as_overhead;
  same_as_overhead.start(small_increment, WHITE, 200, 10);
  CHECK_EQ(same_as_overhead.optimum_ms(), std::int64_t(53));
  CHECK_EQ(same_as_overhead.maximum_ms(), std::int64_t(308));

  SearchLimits moves_control;
  moves_control.time_ms[WHITE] = 1000;
  moves_control.moves_to_go = 10;
  TimeManager with_moves;
  with_moves.start(moves_control, WHITE, 40, 10);
  CHECK_EQ(with_moves.optimum_ms(), std::int64_t(69));
  CHECK_EQ(with_moves.maximum_ms(), std::int64_t(396));
}

TEST(time_movetime_is_exact_minus_the_overhead) {
  SearchLimits limits;
  limits.move_time_ms = 1000;
  TimeManager time;
  time.start(limits, WHITE, 0, 10);
  CHECK_EQ(time.maximum_ms(), std::int64_t(990));
  CHECK_EQ(time.optimum_ms(), std::int64_t(990));
}

TEST(time_without_a_clock_there_is_no_limit) {
  TimeManager time;
  time.start(SearchLimits{}, WHITE, 0, 10);
  CHECK(!time.has_limit());
}

TEST(time_movestogo_splits_the_clock) {
  SearchLimits limits;
  limits.time_ms[BLACK] = 60000;
  limits.moves_to_go = 10;
  TimeManager few_moves;
  few_moves.start(limits, BLACK, 30, 0);
  limits.moves_to_go = 40;
  TimeManager many_moves;
  many_moves.start(limits, BLACK, 30, 0);
  CHECK(few_moves.optimum_ms() > many_moves.optimum_ms());
}
