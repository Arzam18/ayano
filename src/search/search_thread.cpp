#include "search/search_thread.h"

#if !defined(_WIN32)

#include <cerrno>
#include <cstddef>
#include <exception>
#include <memory>
#include <system_error>
#include <utility>

namespace ayano {

namespace {

// An endgame used about 7 KB per ply, so MAX_PLY plies take less than 2 MB. It asks for 8 MB, as
// on desktop Linux, because only the memory that is actually touched gets used.
constexpr std::size_t kStackBytes = 8 * 1024 * 1024;

using Task = std::function<void()>;

void throw_if_failed(int error, const char* operation) {
  if (error != 0) throw std::system_error(error, std::generic_category(), operation);
}

// With noexcept, an exception that escapes the task ends the program, as in std::thread.
void* run_task(void* argument) noexcept {
  const std::unique_ptr<Task> task(static_cast<Task*>(argument));
  (*task)();
  return nullptr;
}

}  // namespace

SearchThread::SearchThread(std::function<void()> task) {
  auto owned = std::make_unique<Task>(std::move(task));
  pthread_attr_t attributes;
  throw_if_failed(pthread_attr_init(&attributes), "pthread_attr_init");
  int error = pthread_attr_setstacksize(&attributes, kStackBytes);
  if (error == 0) error = pthread_create(&handle_, &attributes, run_task, owned.get());
  pthread_attr_destroy(&attributes);
  throw_if_failed(error, "could not create the search thread");
  owned.release();  // run_task owns the task from here on
  joinable_ = true;
}

SearchThread::~SearchThread() {
  if (joinable_) std::terminate();
}

SearchThread::SearchThread(SearchThread&& other) noexcept
    : handle_(other.handle_), joinable_(std::exchange(other.joinable_, false)) {}

SearchThread& SearchThread::operator=(SearchThread&& other) noexcept {
  if (joinable_) std::terminate();
  handle_ = other.handle_;
  joinable_ = std::exchange(other.joinable_, false);
  return *this;
}

void SearchThread::join() {
  throw_if_failed(joinable_ ? pthread_join(handle_, nullptr) : EINVAL, "pthread_join");
  joinable_ = false;
}

}  // namespace ayano

#endif
