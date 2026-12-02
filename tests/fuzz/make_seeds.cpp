// Writes the seed corpus of the clip fuzz target into the directory of its argument, one file per seed.

#include <fstream>
#include <iostream>
#include <string>

#include "seeds.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: make_seeds <directory>\n";
    return 2;
  }
  for (const auto& [name, c] : clip_fuzz::seed_cases()) {
    const auto bytes = clip_fuzz::encode(c);
    std::ofstream(std::string(argv[1]) + "/" + name, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  std::cout << clip_fuzz::seed_cases().size() << " seeds\n";
  return 0;
}
