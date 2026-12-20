#pragma once

#include "duckdb/common/exception.hpp"

namespace duckdb {

template <class CONTEXT> int32_t LanceIsInterrupted(void *context) noexcept {
  // Also covers `max_execution_time`. The hook is called from Rust and must
  // not let an exception cross the FFI boundary.
  try {
    static_cast<CONTEXT *>(context)->BlockingInterruptCheck();
  } catch (const InterruptException &) {
    return 1;
  }
  return 0;
}

} // namespace duckdb
