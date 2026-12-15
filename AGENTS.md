# AGENTS.md

Agent guidance for rkt-mlpack. Keep it current in the same change as the code.

## Project overview

Racket bindings to mlpack's classical algorithms, as plain procedures in the
style of [rkt-cuml](https://github.com/bkc39/rkt-cuml)'s family modules.
`plans/layout.md` holds the owner's decisions and the order of work.

## Layout

| Path | Holds |
|---|---|
| `flake.nix` | the platforms, checks and dev shell |
| `nix/mlpack.nix`, `nix/ensmallen.nix` | the two header-only libraries nixpkgs lacks |
| `nix/toolchain.cpp` | the program behind the `toolchain-*` checks |
| `nix/racket-tools.nix`, `nix/treefmt.nix` | raco fmt, raco review and the formatters |
| `plans/` | the design |

## Gates

`nix fmt`, then `nix flake check --max-jobs 1 --cores 4`. Keep the limits: the
development host is shared, and a file that includes mlpack can need about a
gigabyte to compile. Nix reads the git-tracked tree, so stage new files first.

## Building against mlpack

- Compile with `-DARMA_DONT_USE_WRAPPER` and link BLAS directly. OpenBLAS must
  be the LP64 build (`openblasCompat`): with nixpkgs' plain `openblas`, the SVD
  fails.
- Use `double` only. Eleven algorithms do not compile for `float`.
- `mlpack::RandomSeed` seeds only the thread that calls it. Call it in a
  `#pragma omp parallel` region.
- Never pass mlpack non-finite input: k-means aborts the process on a NaN.

## Rules

The racket-dev plugin's `style-rules` skill is the full list. C++ and Racket
files hold at most 500 lines. Usage documentation lives in Scribble, not in
comments. Work on a branch and open a pull request.
