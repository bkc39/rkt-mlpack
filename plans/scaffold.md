# Scaffold proposal

The scaffold is leg 1 of `layout.md`. When it is done, a plain Racket on Linux
x86-64 or macOS arm64 installs the package without Nix and runs k-means:

```racket
(require mlpack/core mlpack/cluster)

(define X
  (list*->host-matrix '((0 0) (0 2) (2 0) (2 2) (10 10) (10 12) (12 10) (12 12))))

(match-define (kmeans-result centroids labels inertia n-iter)
  (kmeans-fit X #:n-clusters 2 #:random-state 1))
(host-vector->list labels)
(host-matrix->list* (kmeans-transform centroids X))
```

Every later leg then adds one C++ file, one Racket module, a manual section and
tests, and touches nothing shared.

## Four pull requests

Each is usable on its own and stacks on the one before.

| PR | Adds | Done when |
|---|---|---|
| S1 Core | `shim/`, `mlpack/core`, the Racket gates | Arrays round-trip, errors and long calls work, on both platforms |
| S2 k-means | `mlpack/cluster` with `kmeans-fit`, `-predict`, `-transform`, `-score` | The scikit-learn twin agrees |
| S3 Manual | `mlpack-doc`: guide and reference for what exists | Every example runs as a test |
| S4 Native packages | Portable builds, release archives, install tests | A plain Racket installs and runs k-means on both platforms |

## Files

```
shim/
  CMakeLists.txt
  include/mlpackrkt.h        every entry
  common/                    guarded entries, input checks, seeding
  src/kmeans.cpp             one file per algorithm
  tests/                     GoogleTest, also run under ASan and UBSan
mlpack-lib/mlpack/
  main.rkt                   re-exports core and every family
  core.rkt                   host arrays, exn:fail:mlpack, current-thread-count
  core/private/
    array.rkt                host-matrix, host-vector and their conversions
    native.rkt               loads the library, checks its version, long calls
    native-package.rkt       names the platform's package
    native-location.rkt      finds the library in it
    exn.rkt  print.rkt
    define-who.rkt  hyperparameters.rkt  scalars.rkt      with k-means
  cluster.rkt
  cluster/private/kmeans.rkt
mlpack-doc/mlpack/scribblings/
mlpack-test/mlpack/tests/    laws, twins, and python/ for the scikit-learn side
mlpack-x86_64-linux/  mlpack-aarch64-macosx/
mlpack/                      meta package
scripts/release/             builds, checks, packs and install-tests the library
```

## The C++ side

One shared library, `libmlpackrkt`, built by CMake. Every entry returns a
status and takes a `call`, which carries the thread count in and the error
message out:

```cpp
MLPACKRKT_API int mlpackrkt_kmeans_fit(mlpackrkt_call* call,
                                       const mlpackrkt_kmeans_options* options,
                                       const double* x, double* centroids,
                                       int64_t* labels, double* inertia,
                                       int64_t* n_iter);
```

- `guarded` wraps each body. It catches every C++ exception, since one that
  crosses into Racket ends the process.
- Inputs are checked before mlpack runs: finite values, shapes and counts.
- Options travel in a struct, so no entry passes more than eight integer or
  pointer arguments. Racket and Apple's arm64 convention disagree about
  by-value integers on the stack.
- Entries allocate nothing that Racket must free. Native model handles come
  with the neighbours leg, which needs them first.

## The Racket side

Each call copies nothing in: `host-matrix` memory is made so that it does not
move (`layout.md`, "Core"), and mlpack reads it in place. `call-native` runs the
entry in a parallel thread, waits for it, and raises `exn:fail:mlpack` with the
calling procedure's name. A break that arrives during a fit is delivered when
the fit returns.

## k-means

The surface is rkt-cuml's, less what mlpack lacks (`#:sample-weight`) and what
only a GPU needs (batches, resources, `#:oversampling-factor`).

| Parameter | Default | Values |
|---|---|---|
| `#:n-clusters` | 8 | |
| `#:init` | `'k-means++` | also `'random` or a `host-matrix` |
| `#:n-init` | `'auto` | 1 for k-means++ or given centres, 10 for random |
| `#:max-iter` | 300 | |
| `#:tol` | 1e-4 | scaled by the mean column variance, as scikit-learn does |
| `#:algorithm` | `'lloyd` | also `'elkan`, `'pelleg-moore` |
| `#:random-state` | 0 | |

mlpack hides its tolerance, iteration count and inertia, so the shim runs the
loop itself. `'elkan` and `'pelleg-moore` step with mlpack's public `Iterate`.
`'lloyd` and the starting centres are our own, because mlpack's are wrong in the
ways `layout.md` lists. An empty cluster takes the point farthest from its
centre, as in scikit-learn. A seed repeats a fit exactly, except `'elkan` on
several threads, which repeats up to rounding.

A prototype started from the same
centres as scikit-learn on four datasets, two tolerances and ten seeds:

| Data | Same labels | Same iteration count |
|---|---|---|
| iris, wine, 20,000 × 10 blobs | 60 of 60 | 60 of 60 |
| digits | 18 of 20 | 17 of 20 |
| digits with 1e-6 noise added | 20 of 20 | 20 of 20 |

All three algorithms gave these same results. Since a little noise removes
every miss, the cause is points exactly as far from two centres, which the two
libraries assign differently. The twin therefore uses data without ties.

## Tests

- **Twins** against scikit-learn from the same starting centres.
- **Laws:** one seed gives one result, also from four fits at once; predicting
  the training rows returns their labels; inertia equals the summed squared
  distances of `kmeans-transform`; refused input raises and leaves Racket
  running.
- **Responsiveness:** the main thread keeps running during a long fit.
- **Beside other libraries:** glmnet, xgboost and mlpack fit in one process.

## Native packages

| | Linux x86-64 | macOS arm64 |
|---|---|---|
| BLAS | OpenBLAS, linked statically with hidden symbols | Accelerate, part of macOS |
| OpenMP | libgomp, shipped beside the library under a name of its own | none: mlpack's own loops use one thread |
| Built in | a manylinux container, for an old glibc | Nix |

OpenBLAS is built for Nehalem, Haswell, Zen and Skylake-X only (nixpkgs' build
for every x86 CPU is 34 MB). LAPACK comes from OpenBLAS's translation to C:
the container's gfortran runtime cannot go into a shared library. With k-means
alone the archive was 0.5 MB; it is now 2 MB, and macOS's 0.4 MB.

The archives go on GitHub releases, as rkt-raft's do, rather than into git as
glmnet's do.

The first CI run already compiled mlpack on macOS arm64 and passed the
toolchain checks with both OpenBLAS and Accelerate.

**libomp on macOS:** two copies in one process abort it (`OMP: Error #15`), and
with `KMP_DUPLICATE_LIB_OK=TRUE` they crash it. Tested on 2026-12-15 on macOS
arm64, with two libraries that each brought their own copy of LLVM 21's. So the
macOS library has no OpenMP. Fits in separate Racket threads still run side by
side.

## Settled on the proposal (2026-12-15)

- `#:random-state` defaults to 0, so results repeat from run to run.
- Functionality first: each leg copies from rkt-cuml only the macros it needs.
  Sharing them in a package comes later, with other refactoring.
