# rkt-mlpack

Racket bindings to the classical machine learning algorithms of
[mlpack](https://www.mlpack.org) 4.8.0, on the CPU: clustering, decomposition,
nearest neighbours, density estimation, mixtures and hidden Markov models,
naive Bayes, trees and ensembles, linear models, metric learning and
recommenders.

**Status:** early. It has k-means, DBSCAN, mean shift and single linkage; PCA,
truncated SVD, NMF, kernel PCA and RADICAL; scalers; nearest neighbours, with a
classifier and a regressor; kernel density; and decision trees, random forests and extra trees for classes
and targets, and AdaBoost for two classes:

```racket
(require mlpack)

(define X
  (list*->host-matrix '((0 0) (0 2) (2 0) (2 2) (10 10) (10 12) (12 10) (12 12))))

(define fit (kmeans-fit X #:n-clusters 2))
(kmeans-result-labels fit)                             ; one cluster's number per row
(kmeans-predict (kmeans-result-centroids fit) X)       ; the same for any rows

(dbscan-result-labels (dbscan-fit X #:eps 3 #:min-samples 3))   ; -1 for noise

(define model (kneighbors-classifier-fit X '(a a a a b b b b) #:n-neighbors 3))
(kneighbors-classifier-predict model (list*->host-matrix '((1 1) (9 9))))   ; '(a b)
```

[`plans/layout.md`](plans/layout.md) has the design and
[`plans/scaffold.md`](plans/scaffold.md) the current work.

## Development

```bash
nix develop                               # Racket, mlpack, a C++ toolchain, scikit-learn and SciPy
nix fmt                                   # format everything
nix run .#copy-native-libs                # build libmlpackrkt and stage it
raco pkg install --auto --link --no-docs ./mlpack-{lib,test,x86_64-linux}   # or aarch64-macosx
raco test mlpack-test
nix build .#docs                          # the manual, in result/mlpack/
nix flake check --max-jobs 1 --cores 4    # what CI runs
```

Linux x86-64 and macOS arm64 are supported. Each has a package with the native
library, which `scripts/release/` builds for computers without Nix. mlpack and ensmallen are not in
nixpkgs, so `nix/` packages them.
`nix/toolchain.cpp` checks on each platform that mlpack compiles, that OpenMP
and BLAS work, and that a seed gives a repeatable random forest.

## License

Apache-2.0. mlpack and ensmallen are under the 3-clause BSD license.

This repository was created with the use of AI tools.
