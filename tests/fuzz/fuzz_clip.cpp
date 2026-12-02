// libFuzzer target T1: Guard::clip on the FR3, checked by the oracles O1 and O2 of oracle.hpp.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>

#include "oracle.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  static std::set<std::string> logged;
  for (const clip_fuzz::Finding& f : clip_fuzz::run(clip_fuzz::decode(data, size))) {
    if (f.known) {
      if (logged.insert(clip_fuzz::name(f.oracle) + f.what.substr(0, f.what.find(':'))).second)
        std::cerr << "known " << clip_fuzz::name(f.oracle) << ": " << f.what << "\n";
      continue;
    }
    std::cerr << clip_fuzz::name(f.oracle) << ": " << f.what << "\n";
    std::abort();
  }
  return 0;
}
