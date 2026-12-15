// Loads two libraries that each bring their own copy of libomp, as mlpack and
// xgboost do in one Racket process, and runs a team in each, alternately.
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

using team_size = int (*)(int);

namespace {

team_size load(const char* path) {
  void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::fprintf(stderr, "%s\n", dlerror());
    std::exit(1);
  }
  return reinterpret_cast<team_size>(dlsym(library, "team_size"));
}

}  // namespace

int main(int, char** argv) {
  const team_size first = load(argv[1]);
  const team_size second = load(argv[2]);
  for (int round = 0; round < 100; ++round) {
    if (first(3) != 3 || second(4) != 4) {
      std::puts("a team lost a thread");
      return 1;
    }
  }
  std::puts("both copies ran");
  return 0;
}
