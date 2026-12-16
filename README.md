# rkt-mlpack

Racket bindings to the classical machine learning algorithms of
[mlpack](https://www.mlpack.org) 4.8.0, on the CPU: clustering, decomposition,
nearest neighbours, density estimation, mixtures and hidden Markov models,
naive Bayes, trees and ensembles, linear models, metric learning and
recommenders.

**Status:** early. `mlpack/core` has the arrays every algorithm will use; no
algorithm is bound yet. [`plans/layout.md`](plans/layout.md) has the design and
[`plans/scaffold.md`](plans/scaffold.md) the current work.

## Development

```bash
nix develop                               # Racket, mlpack, a C++ toolchain, scikit-learn and SciPy
nix fmt                                   # format everything
nix run .#copy-native-libs                # build libmlpackrkt and stage it
raco pkg install --link --no-docs ./mlpack-lib ./mlpack-test
raco test mlpack-test
nix flake check --max-jobs 1 --cores 4    # what CI runs
```

Linux x86-64 and macOS arm64 are supported. mlpack and ensmallen are not in
nixpkgs, so `nix/` packages them.
`nix/toolchain.cpp` checks on each platform that mlpack compiles, that OpenMP
and BLAS work, and that a seed gives a repeatable random forest.

## License

Apache-2.0. mlpack and ensmallen are under the 3-clause BSD license.

This repository was created with the use of AI tools.
