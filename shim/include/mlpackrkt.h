#ifndef MLPACKRKT_H
#define MLPACKRKT_H

#include <stdint.h>

#define MLPACKRKT_API __attribute__((visibility("default")))

// mlpack/core/private/native.rkt holds the same two numbers and the layout of
// mlpackrkt_call. Raise the version with any change to an existing entry.
#define MLPACKRKT_ABI_VERSION 1
#define MLPACKRKT_MESSAGE_SIZE 1024

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlpackrkt_call {
  int64_t threads;
  char message[MLPACKRKT_MESSAGE_SIZE];
} mlpackrkt_call;

MLPACKRKT_API int64_t mlpackrkt_abi_version(void);
MLPACKRKT_API int64_t mlpackrkt_default_threads(void);
MLPACKRKT_API const char* mlpackrkt_mlpack_version(void);

// The number of threads the call runs on, which the tests compare with the
// number it asks for.
MLPACKRKT_API int mlpackrkt_team_size(mlpackrkt_call* call, int64_t* size);

#ifdef __cplusplus
}
#endif

#endif
