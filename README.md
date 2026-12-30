# rkt-mlpack

Racket bindings to the classical machine learning algorithms of
[mlpack](https://www.mlpack.org) 4.9.0, on the CPU:

- **Clustering:** k-means, DBSCAN, mean shift and single linkage.
- **Decomposition:** PCA, truncated SVD, NMF, kernel PCA, Nystroem features and
  RADICAL.
- **Neighbours and density:** nearest neighbours, with a classifier and a
  regressor, and kernel density.
- **Trees:** decision trees, random forests and extra trees for classes and
  targets, and AdaBoost for two classes.
- **Mixtures:** Gaussian, with full or diagonal covariances.
- **Hidden Markov models:** Gaussian, Gaussian mixture or categorical states.
- **Naive Bayes:** Gaussian, from all rows at once or batch by batch.
- **Also:** scalers, matrices from tables, and saving and loading models.

Linear models, metric learning and recommenders are planned.

## Install

```bash
raco pkg install mlpack        # the library, mlpack/extras and the manual
raco pkg install mlpack-lib    # the library alone
```

It needs Racket 9.3 or later, on one of:

- **Linux x86-64** with glibc 2.17 or later and a processor with SSE4.2
  (x86-64-v2).
- **Linux aarch64** with glibc 2.17 or later.
- **macOS arm64**, 14 or later. mlpack's own loops use one thread there, and
  Accelerate, macOS's BLAS, may use more.

The library comes compiled, in a package per platform. On any other platform
`mlpack-lib` installs, and `(require mlpack)` raises

```
mlpack: libmlpackrkt is not installed
  mlpack has none for riscv64-linux; to use your own, set MLPACK_NATIVE_LIB_PATH to a directory whose lib/ holds it
```

To use another platform, compile `libmlpackrkt` from `shim/` with CMake.

## Use

```racket
(require mlpack racket/match)

(define X
  (list*->host-matrix '((0 0) (0 2) (2 0) (2 2) (10 10) (10 12) (12 10) (12 12))))

(define fit (kmeans-fit X #:n-clusters 2))
(kmeans-result-labels fit)                             ; one cluster's number per row
(kmeans-predict (kmeans-result-centroids fit) X)       ; the same for any rows
(match-define (kmeans-result #:centroids #:inertia) fit)   ; or take the fit apart by keyword

(dbscan-result-labels (dbscan-fit X #:eps 3 #:min-samples 3))   ; -1 for noise

(define model (kneighbors-classifier-fit X '(a a a a b b b b) #:n-neighbors 3))
(kneighbors-classifier-predict model (list*->host-matrix '((1 1) (9 9))))   ; '(a b)
```

The manual is at [docs.racket-lang.org/mlpack](https://docs.racket-lang.org/mlpack/).

## Development

```bash
nix develop                               # Racket, mlpack, a C++ toolchain, scikit-learn and SciPy
nix fmt                                   # format everything
nix run .#copy-native-libs                # build libmlpackrkt and stage it
raco pkg install --auto --link --no-docs ./mlpack-{lib,extras,test,x86_64-linux}   # or aarch64-macosx
raco test mlpack-test
nix build .#docs                          # the manual, in result/mlpack/
nix flake check --max-jobs 1 --cores 4    # what CI runs
```

Nix development covers x86-64 Linux and arm64 macOS: on aarch64 Linux, build the
library with `scripts/release/build-linux.sh`.

[`plans/layout.md`](plans/layout.md) has the design. `scripts/release/` builds
the native packages for computers without Nix. mlpack and ensmallen are not in
nixpkgs, so `nix/` packages them.
`nix/toolchain.cpp` checks on each platform that mlpack compiles, that OpenMP
and BLAS work, and that a seed gives a repeatable random forest.

## License

Apache-2.0. The native packages also hold code under other licenses, which their
`NOTICE` files list: mlpack and cereal (BSD), base64 (zlib), Armadillo
(Apache-2.0), and on Linux OpenBLAS and LAPACK (BSD) and GCC's runtime libraries
(GPL-3.0 or later with the GCC Runtime Library Exception).

This repository was created with the use of AI tools.
