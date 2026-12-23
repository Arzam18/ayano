// Search thread with its own stack size. std::thread uses the system default: 8 MB on desktop
// Linux, but 128 KB with musl and less than 1 MB on Android. A deep search needs more, and the
// engine would crash without warning in the middle of a game.
#pragma once

#if defined(_WIN32)

#include <thread>

namespace ayano {

// On Windows the linker sets the stack size of every thread (/STACK in CMakeLists.txt).
using SearchThread = std::thread;

}  // namespace ayano

#else

#include <pthread.h>

#include <functional>

namespace ayano {

// Used like std::thread: it throws std::system_error if the thread cannot be created, and `join`
// must be called before destroying it or assigning another one to it.
class SearchThread {
 public:
  SearchThread() = default;
  explicit SearchThread(std::function<void()> task);
  ~SearchThread();
  SearchThread(SearchThread&& other) noexcept;
  SearchThread& operator=(SearchThread&& other) noexcept;
  SearchThread(const SearchThread&) = delete;
  SearchThread& operator=(const SearchThread&) = delete;

  bool joinable() const { return joinable_; }
  void join();

 private:
  pthread_t handle_{};
  bool joinable_ = false;
};

}  // namespace ayano

#endif
