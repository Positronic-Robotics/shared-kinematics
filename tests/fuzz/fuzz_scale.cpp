// libFuzzer target T2: Guard::speed_scale, distances and capsules_at on the FR3, checked by scale_oracle.hpp. It
// reads the input codec of the clip target, so the clip seeds seed it too.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "scale_oracle.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  for (const scale_fuzz::Finding& f : scale_fuzz::run(clip_fuzz::decode(data, size))) {
    std::cerr << f.property << ": " << f.what << "\n";
    std::abort();
  }
  return 0;
}
