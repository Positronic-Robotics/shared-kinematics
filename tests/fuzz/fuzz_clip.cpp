// libFuzzer target T1: Guard::clip on the FR3, checked by the oracles O1 and O2 of oracle.hpp.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "oracle.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  for (const clip_fuzz::Finding& f : clip_fuzz::run(clip_fuzz::decode(data, size))) {
    std::cerr << clip_fuzz::name(f.oracle) << ": " << f.what << "\n";
    std::abort();
  }
  return 0;
}
