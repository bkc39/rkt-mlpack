# rkt-mlpack

Racket bindings to the classical machine learning algorithms of
[mlpack](https://www.mlpack.org) 4.8.0, on the CPU: clustering, decomposition,
nearest neighbours, density estimation, mixtures and hidden Markov models,
naive Bayes, trees and ensembles, linear models, metric learning and
recommenders.

**Status:** the Nix toolchain is in place; there is no Racket package yet.
[`plans/layout.md`](plans/layout.md) has the design.

## Development

```bash
nix develop                               # Racket, mlpack, a C++ toolchain, scikit-learn and SciPy
nix fmt                                   # format everything
nix flake check --max-jobs 1 --cores 4    # what CI runs
```

Linux x86-64 and macOS arm64 are supported. mlpack and ensmallen are not in
nixpkgs, so `nix/` packages them.
`nix/toolchain.cpp` checks on each platform that mlpack compiles, that OpenMP
and BLAS work, and that a seed gives a repeatable random forest.

## License

Apache-2.0. mlpack and ensmallen are under the 3-clause BSD license.

This repository was created with the use of AI tools.
