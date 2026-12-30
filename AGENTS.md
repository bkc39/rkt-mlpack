# AGENTS.md

Agent guidance for rkt-mlpack. Keep it current in the same change as the code.

## Project overview

Racket bindings to mlpack's classical algorithms, as plain procedures in the
style of [rkt-cuml](https://github.com/bkc39/rkt-cuml)'s family modules.
`plans/layout.md` holds the owner's decisions and the order of work.

## Layout

| Path | Holds |
|---|---|
| `shim/` | the C++ library `libmlpackrkt`, its header and GoogleTests |
| `mlpack-lib/` | the Racket library |
| `mlpack-extras/` | what is written in Racket alone, on the results of `mlpack-lib`; `(require mlpack)` does not have it |
| `mlpack-test/` | the Racket tests |
| `mlpack-x86_64-linux/`, `mlpack-aarch64-linux/`, `mlpack-aarch64-macosx/` | a package per platform for the native library, which is not in git |
| `mlpack/` | the meta package that users install |
| `mlpack-doc/` | the manual: a guide, and a reference with a file per family |
| `lint/` | `raco review` rules for the repository's macros: add a macro that binds names. `lint/tests/` holds declarations and, in `.out`, the warnings they must give |
| `flake.nix` | the platforms, checks and dev shell |
| `nix/mlpack.nix`, `nix/ensmallen.nix` | the two header-only libraries nixpkgs lacks |
| `nix/datasets.nix` | the `datasets-core` package, which `mlpack-lib` depends on |
| `nix/toolchain.cpp` | the program behind the `toolchain-*` checks |
| `nix/shim.nix`, `nix/racket.nix` | the two builds that run the tests |
| `nix/docs.nix`, `nix/docs-check.rkt` | the build that checks the manual and the README |
| `nix/racket-tools.nix`, `nix/treefmt.nix` | raco fmt, raco review and the formatters |
| `scripts/release/` | builds, checks, packs and tests the packages for a release |
| `plans/` | the design |

## Gates

`nix fmt`, then `nix flake check --max-jobs 1 --cores 4`. Keep the limits: the
development host is shared, and a file that includes mlpack can need about a
gigabyte to compile. Nix reads the git-tracked tree, so stage new files first.

## Building against mlpack

- Compile with `-DARMA_DONT_USE_WRAPPER` and link BLAS directly. OpenBLAS must
  be the LP64 build (`openblasCompat`): with nixpkgs' plain `openblas`, the SVD
  fails.
- Compile with `-DMLPACK_DISABLE_HTTPLIB`: from 4.9.0, mlpack otherwise builds
  its HTTP client into the library. `check-library.sh` refuses a library that
  imports a network function.
- Use `double` only. Eleven algorithms do not compile for `float`.
- Seed with `seed_every_thread`, never `mlpack::RandomSeed`.
- Size the team with `threads_for`. A wide team on a small step is many times
  slower than one thread when the machine is busy.
- Add in an order that depends only on the data, so that a seed repeats a result
  on any number of threads. mlpack's own OpenMP reductions do not.
- Grow mlpack's decision trees inside `on_stack` and keep its search trees in a
  `tree_on_stack` (`shim/common/big_stack.hpp`, `tree_on_stack.hpp`): they
  recurse once per level, and a tree can be as deep as its rows. An mlpack
  algorithm that builds its tree inside itself, as `DualTreeBoruvka` does, runs
  inside `on_stack`.
- Never pass mlpack non-finite input: k-means aborts the process on a NaN.
  Check it with `require_finite`.
- A fault found in mlpack gets a row under "Upstream problems" in
  `plans/layout.md`, with the rule the shim follows and a test, and a row in
  #160, which holds what is reported to mlpack.

- Reach OpenMP's functions through `shim/common/threads.hpp`. The macOS library
  has no OpenMP: a second copy of LLVM's runtime in a process, such as another
  package's, aborts it.
- Keep to C++17 as GCC 10 has it, which builds the Linux packages.

## Native packages

`mlpack-lib` depends on the platform's package and loads the library from it. A
new platform goes in `native-package.rkt` and in `mlpack-lib/info.rkt`.
`MLPACK_NATIVE_LIB_PATH` names another directory, whose `lib/` is used instead,
each time Racket starts. To try what a user gets:

```bash
package=mlpack-$(uname -m)-linux                # mlpack-aarch64-macosx on macOS
scripts/release/build-linux.sh built            # for this architecture; needs Docker; build-macos.sh on macOS
scripts/release/package.sh "$package" built archives
scripts/release/install-test.sh "archives/$package.zip"
scripts/release/server-racket.sh racket.sh      # the build server's Racket
scripts/release/pkg-build-test.sh archives/mlpack-x86_64-linux.zip racket.sh   # x86-64 only; needs Docker
```

`pkg-build-test.sh` installs and tests the last commit's packages as the package
catalog's build server does: with its Racket, no network, and a failure for any
output on stderr. Each platform's `NOTICE` names what the library contains and
every file of `licenses/`: `package.sh` fails when they differ, or when the
library is for another platform. Keep `license` in its `info.rkt` in step.

`.github/workflows/release.yml` runs these for each pull request that changes
more than `plans/`, by hand, and for a `v*` tag. Its `pkg-build` job needs the
build server's catalog and logs, download.racket-lang.org, and Docker's
`racket/pkg-build:deps-x86_64`, whose contents can change: when one of them is
down or has changed, a red `pkg-build` is not the change's fault.

## Releases

A release needs the owner's word. It is one of two kinds:

- Everything: a change to what the native packages are made from
  (`native_sources` in `scripts/release/native-sources.sh`) raises
  `native-version` and the `version` of all eight packages. The list errs on the
  safe side: `flake.nix`, all of `nix/`, the lock file, even for a formatter
  alone, and `shim/tests/` are in it.
- The Racket packages: any other change raises the `version` of `mlpack`,
  `mlpack-lib`, `mlpack-extras`, `mlpack-doc` and `mlpack-test`, and the native
  ones stay at the release that built them.

In order:

1. Set those versions, and the ones in the `deps` of `mlpack/info.rkt` and
   `mlpack-extras/info.rkt`, to the release's. `native-version` is in
   `mlpack-lib/info.rkt`. `check-tag.sh` fails the tag's run for anything else.
2. Run the workflow by hand on `master`. When it is green, tag the commit `vX`
   and push the tag: it runs again and drafts a GitHub release with all three
   archives, or with a link to the published release that has them.
3. Write its notes and publish it. The catalog cannot read a draft's archives.
4. Give https://pkgs.racket-lang.org the packages' sources, dependencies first.
   The three native entries move only in a release of everything:

   | Package | Source |
   |---|---|
   | `mlpack-x86_64-linux` | `https://github.com/bkc39/rkt-mlpack/releases/download/vX/mlpack-x86_64-linux.zip` |
   | `mlpack-aarch64-linux` | `https://github.com/bkc39/rkt-mlpack/releases/download/vX/mlpack-aarch64-linux.zip` |
   | `mlpack-aarch64-macosx` | `https://github.com/bkc39/rkt-mlpack/releases/download/vX/mlpack-aarch64-macosx.zip` |
   | `mlpack-lib` | `https://github.com/bkc39/rkt-mlpack.git?path=mlpack-lib#vX` |
   | `mlpack-extras` | `https://github.com/bkc39/rkt-mlpack.git?path=mlpack-extras#vX` |
   | `mlpack-doc` | `https://github.com/bkc39/rkt-mlpack.git?path=mlpack-doc#vX` |
   | `mlpack-test` | `https://github.com/bkc39/rkt-mlpack.git?path=mlpack-test#vX` |
   | `mlpack` | `https://github.com/bkc39/rkt-mlpack.git?path=mlpack#vX` |

## Adding an entry

1. Declare it in `shim/include/mlpackrkt.h`, or in a header of its family that
   that one includes. It takes a `mlpackrkt_call*` first, returns `int`, and has
   at most eight integer or pointer arguments: put the rest in an options
   struct. Changing an existing entry raises `MLPACKRKT_ABI_VERSION`, and
   `abi-version` in `native.rkt`.
2. Wrap the body in `guarded`. Throw before any OpenMP region, since an
   exception inside one ends the process, or use `for_blocks`.
3. Bind it with `define-native` and `#:blocking? #t`, and run it through
   `call-native`, which keeps Racket's other threads running.
4. A model that stays in mlpack's memory is made by `fit-native-model` and has an
   entry that frees it. Its other entries take it as `const`, since threads share
   it.
5. Use the arrays inside the procedure passed to `call-native`, which keeps them
   from being collected until the entry returns. Take an array that mlpack
   reads or writes from `blank-matrix` or `blank-vector`, and keep any other
   `'atomic-interior` block under 1 MiB: a bare one of about 2 MiB or more can
   move (#87).
6. Document every export in `mlpack-doc/`, with an example. The `docs` check
   fails on one that is missing, on an example that raises, and on a dead link.
7. A new result is declared with `define-result`, and gets a row in
   `result-patterns-test.rkt` and, if it has private fields, a `defpattern` in its
   chapter. It also gets a kind, `define-model-kind` in a `(module+ model …)`
   beside the declaration, an entry in `model/private/kinds.rkt`, a probe in
   `mlpack-test/mlpack/tests/private/model-probes.rkt`, and a committed file
   written by `mlpack-test/mlpack/tests/models/write.rkt`. Never rewrite a
   model file that a release has: a change of format then adds `models/v2/`.
8. If a private result's fields can be wrong, one procedure says how, and
   `define-model-kind` takes it as `#:problem`. `define-result` takes it too when
   it is cheap beside a fit, and the fit then runs it first with `check-fields`,
   so that a refusal names the fit. A `flat-tree` refuses in its own name inside a
   fit too, which only a fault in the native copy could reach. The two
   k-neighbours results check on loading only, since theirs looks at every row.
9. A procedure that needs no entry point goes into `mlpack-extras/`. It may use
   `mlpack-lib`'s private modules, since one tag releases both, so a change to one
   of those can break it: the `racket` check runs both. Its manual entry is in
   `extras.scrbl` and its tests are in `mlpack-test/`.

## Tests

- Laws in `<algorithm>-test.rkt`, and agreement with scikit-learn in
  `<algorithm>-twin-test.rkt`, whose Python side is `python/<algorithm>.py`.
- Twins run when `MLPACK_TWIN_PYTHON` names a Python with scikit-learn, as the
  Nix check and shell set it, and are skipped otherwise.
- Nothing compares results with scikit-learn on aarch64 Linux: `nix flake check`
  runs the twins on x86-64 Linux and arm64 macOS only, and the release workflow
  skips them.

## Rules

The racket-dev plugin's `style-rules` skill is the full list. C++ and Racket
files hold at most 500 lines. Usage documentation lives in Scribble, not in
comments. Work on a branch and open a pull request.

Raise with `raise-mlpack`, and make any other text that shows a caller's value
with `bounded-format`, never `format`: a `~e` then costs no more for a longer
list, vector, box, hash, set, string, symbol, number, structure or host array.
Syntax objects, compiled code, ephemeron hashes, paths, a value's own printer
and non-default `print-` parameters still cost what they do in Racket, and a
structure costs more for each field and for a longer type name.

What is too large is cut before it is printed, and a custom
`error-value->string-handler` sees the cut value: a list of 512 for one of 2000.
In a cut list, a structure with a printer of its own reads as it does by itself:
`(bag 1 2)`, not `#<bag: 1 2>`.
