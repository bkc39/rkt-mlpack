# Layout and design

rkt-mlpack binds the classical algorithms of mlpack 4.9.0 for the CPU. The
numbers below come from a survey of mlpack 4.8.0 on 2026-12-15 that built 39
algorithms and compared them with scikit-learn, SciPy or a known answer.

## Owner decisions (2026-12-15)

- **Bindings first.** Plain procedures only. A scikit-learn-style wrapper over
  mlpack, cuML, glmnet and xgboost is a later, separate package.
- **One library package**, `mlpack-lib`, with a module per family, and one
  native library. All 39 algorithms strip to about 5 MB and share the same
  dependencies, so a package per family would save little.
- **Procedure names match rkt-cuml** where the algorithm is the same, and
  scikit-learn otherwise. A program that loads both uses `prefix-in`.
- **Defaults and scaling follow scikit-learn** wherever mlpack differs.
- **Linear models are ported, but late**, since glmnet covers most of them.

## Owner decisions (2026-12-16)

- **Bind what mlpack has.** No algorithms of our own in C++ for now, even where
  mlpack's is slower or does less than scikit-learn's. The shim checks input,
  converts layouts and calls mlpack. Issues record what that leaves out.
- `mlpack-lib` depends on `datasets-core`, for `mlpack/table`.

## Proposed (2026-12-28)

- **What is written in Racket alone is a package of its own**, `mlpack-extras`, in
  this repository and with the tag's version (#108). Its name waits for the owner. A
  wrapper for any engine stays a later, separate package.

## Families

| Module | Algorithms | Racket on the CPU today |
|---|---|---|
| `mlpack/cluster` | k-means, DBSCAN, mean shift, single linkage | none |
| `mlpack/decomposition` | PCA, truncated SVD, NMF, kernel PCA, Nystroem, ICA; later sparse coding | none |
| `mlpack/preprocessing` | standard, min-max and max-abs scaling; later PCA and ZCA whitening | none |
| `mlpack/naive-bayes` | Gaussian; in batches in `mlpack/extras` | none |
| `mlpack/mixture` | Gaussian mixtures (full, diagonal) and hidden Markov models (Gaussian, Gaussian mixture, categorical) | none |
| `mlpack/metric-learning` | NCA, LMNN | none |
| `mlpack/recommend` | collaborative filtering, matrix completion | none |
| `mlpack/neighbors` | nearest, furthest and range search, and votes and averages of neighbours; later kernel search | `rml-knn`, a small classifier |
| `mlpack/density` | KDE; later density trees | `plot/utils`, one dimension |
| `mlpack/tree` | decision trees, random forest, extra trees, AdaBoost, Hoeffding trees | xgboost; `rml-decisiontrees`, a small classifier |
| `mlpack/linear-model` | least squares, ridge, lasso, elastic net, Bayesian ridge, logistic, softmax, linear SVM, perceptron | glmnet for most |

Not ported: neural networks, reinforcement learning, image, audio and text
processing, file loading, the approximate searches (RANN, approximate furthest
neighbours) and QUIC-SVD. LSH is not ported yet, as its default width misses most
neighbours (#41). Cross-validation, scores, imputation, one-hot encoding and data
splits belong to the wrapper, in Racket.

## API

- Each algorithm has `<name>-params`, `<name>-fit` and `<name>-result`, then
  `-predict`, `-predict-proba`, `-decision-function`, `-transform`,
  `-inverse-transform` or `-partial-fit` as it applies.
- Bare names such as `kmeans` are reserved for the wrapper.
- Fits are functional: nothing mutates a result.
- A family module depends on `mlpack/core` and never on another family.
- `mlpack/table` turns a `datasets/core` table into a matrix.
- `mlpack/model` saves and loads the results of every family, so it depends on
  them all. It is not a family, and the rule above does not bind it.

## Core

- **Data:** `host-matrix` and `host-vector`, row-major and named after raft's
  device arrays. Memory comes from `(malloc 'atomic-interior)`: collected,
  and read by mlpack without a copy or transpose. It must not move, and on
  Racket CS 9.3 a fresh block of about 2 MiB or more can, so a large array
  also makes a small block, which stops that (#87). Racket 9.4 moved none, so
  the tests in `array-test.rkt` can fail only on 9.3, which the dev shell and CI
  run.
- **Element types:** `double` for data and `int64` for labels. Eleven
  algorithms do not compile for `float`.
- **Long calls:** a `#:blocking? #t` foreign call in a parallel thread
  (`thread #:pool 'own`). On Racket 9.3 a one-second forest fit paused the main
  thread for at most 8 ms. A running fit cannot be interrupted.
- **Seeds:** `#:random-state` seeds every OpenMP thread and defaults to 0. 24
  forest fits, four at a time, each matched their sequential result without a
  lock. Other
  algorithms are untested. Results can depend on the number of threads.
- **Labels:** integers, strings or symbols, encoded to 0 … k−1.
- **Models:** plain structs of arrays where the model is small, and for decision
  trees and forests, which are copied out of mlpack into scikit-learn's arrays of
  nodes (`flat-tree.rkt`), as are AdaBoost's; a native handle with a finalizer for
  search trees (`native-model.rkt`). A `flat-tree`, and the results of trees,
  forests, AdaBoost, naive Bayes, nearest neighbours and kernel density, check
  their fields where they are made, by a fit, a load or a caller, so a prediction
  does not (#86). The two k-neighbours results check theirs on loading only: a
  look at every row's terms took 2 to 12% of a fit of 100 rows or more.
  Phantom bytes tell the collector its size: without them, all 1,500 of a run of
  4 MB models were alive at once, and with them 2.
- **Save and load:** `mlpack/model` has `save-model`, `load-model`,
  `model->bytes` and `bytes->model`. The format is ours, driven by each kind's
  fields, and lives in `model/private/format.rkt` as its reader: a header with a
  version and a SHA-256, the kind's name, mlpack's version, then the fields. Each
  result struct declares its kind beside it, in a `model` submodule, with
  `define-model-kind`.
- **Errors:** every failure is `exn:fail:mlpack`, named after the procedure.

## Upstream problems

Each is a rule for the shim, with a test. All were found in mlpack 4.8.0; #160
says which were read again since.

| mlpack | Rule |
|---|---|
| k-means aborts the process on NaN; kNN and DBSCAN accept it | Refuse non-finite input |
| `RandomSeed` seeds one thread, by a position fixed at its first draw, and keeps a cached normal draw | Seed every thread's generators directly |
| A wrong column count at prediction returns garbage | Check the shape against the model |
| More clusters than rows returns silently | Refuse it |
| Softmax accepts labels out of range | Encode labels in Racket |
| Hamerly k-means has a data race | Offer Lloyd, Elkan and Pelleg-Moore only |
| Naive and Elkan k-means add the threads' sums in the order they finish, so a run does not repeat exactly, and with a tolerance of 0 it may not stop | Run our own Lloyd step, which repeats on any number of threads, and stop Elkan within rounding |
| Elkan k-means clears the bits of one `vector<bool>` from several threads, a data race | Accept it: a lost write repeats a distance and changes no result |
| k-means++ draws every centre after the first from the first eighth of the rows | Use our own, after scikit-learn's |
| Mean shift climbs on one thread, drops the seeds that reach the iteration limit and keeps centroids in row order, not by density | Climb ourselves, after scikit-learn |
| Pelleg-Moore assigns no point when its tree is a single leaf (20 rows or fewer, or equal rows) | Run the Lloyd step there |
| OpenBLAS 0.3.33 keeps one thread count and one set of buffers for the process, and changes them while other calls run: with mixed counts, one truncated SVD in nine was wrong and some never returned | Calls with different counts take turns (`turns.hpp`) |
| NMF starts each component from the average of five rows by default. Where all five are 0, the multiplicative updates keep the component at 0 | Start from uniform random numbers |
| NMF stops when the size of `W * H` stands still, not the error: on the wines after 16 to 33 iterations, with up to 2.4 times the error of 200 | Stop by scikit-learn's rule, through mlpack's hook for one |
| NMF adds 1e-15 to what it divides by, so it fitted data of that size with zeros | Scale the data by a power of two first |
| `NystroemKernelRule` centres the wrong matrix, so its kernel PCA is wrong even when it keeps every row: the first of 40 random rows' components had 0.94 of the variance's 5.63 | Do not bind it: `pca-fit` on the features of `NystroemMethod` is right |
| `NystroemMethod` multiplies by `V` where the formula has its transpose, which turns the features without changing their inner products | Compute the features of fitted and new rows the same way, on one thread |
| Its random selection can draw a row twice | Draw different rows |
| RADICAL runs one sweep per row by default | Pass the sweep count, columns − 1 |
| RADICAL never turns its unmixing matrix, so it returns the whitening matrix instead | Solve for the matrix that gives the sources, which are right |
| RADICAL divides by 0 when the columns are linearly dependent | Refuse them |
| LMNN's default optimizer can make the metric worse | Use L-BFGS |
| Ridge penalizes the intercept | Centre the data first |
| The lasso penalty is not divided by the row count | Pass rows × alpha |
| KDE allows 5% relative error by default | Default to exact |
| `NeighborSearch`, `RangeSearch` and `KDE` run on one thread and write to themselves during a search | Give each block of rows mlpack's rules of its own, which only read the tree |
| A kd-tree raises Chebyshev distances to the power `INT_MAX` in its boxes, and so misses near rows | Use a ball tree for that distance |
| A search for the furthest rows ranks boxes by 1 over their distance: it returns no row at a distance of 0, and wrong ones below 5.6e-309 | Rank them by the negative distance |
| `KDERules` takes the triangular kernel as (1 − distance) / bandwidth | Give the rules our own kernels, which also keep far rows' densities from rounding to 0 |
| LSH takes the root of a distance for its default width, which found 0.4% of the digits' neighbours | Do not bind it (#41) |
| DBSCAN marks core samples as noise when border samples they share leave their cluster with fewer than `min-samples`: 4 of 300 random sets | Label the clusters ourselves, after scikit-learn |
| Range search holds every pair of neighbours in memory, and a searcher cannot be shared between threads | Search mlpack's kd-tree ourselves (`radius_search.hpp`) |
| The spanning tree's distances can differ from scikit-learn's in the last bit, which moved 10 of 110 single-linkage cuts on iris | Give its tree our own distance, added up in column order |
| A decision tree never tries the last place to split a column that `min-samples-leaf` allows | Split with our own rule (`best_split.hpp`), through mlpack's hook for one |
| A decision tree splits a node only when the split lowers the criterion, so it cannot learn that exactly one of two columns is 1 | Make a node a leaf only when it is pure, as scikit-learn does |
| A split must beat the column before it by the minimum gain, so a negative one, the only way to split without a gain, lets a worse column win, and of equal ones the last wins | Keep the best split so far in our rule's own state; the first tried wins, so ties follow the draw |
| `DecisionTreeRegressor` keeps its split's threshold private | Read it from our rule's state, which the node inherits |
| `MultipleRandomDimensionSelect` draws from mlpack's generator, turns a count above the columns into their square root, and gives up on a node when the columns drawn are constant | Draw with our own generator, seeded by the tree, one column at a time in the order tried, also when all are, going on until one varies, as scikit-learn does; refuse such a count |
| Growing a tree recurses once per level, and each level keeps an array of its rows: a chain of 10,000 rows took 0.4 GB | Grow on a thread whose stack fits the depth (`big_stack.hpp`); the memory is a known limit |
| kd-trees and ball trees are as deep as a chain of powers of two allows, and build, search and free by recursion | Build, search and free deep ones on a stack that fits (`tree_on_stack.hpp`); the build reserves address space by the row, up to 1 GiB, a known limit |
| `MADGain` measures the absolute error from the mean, not the median | Do not bind `'absolute-error` |
| `MSEGain` takes the variance as the mean square less the squared mean, which cancels for targets far from 0 | Centre the targets |
| Rows of weight 0 still count towards `min-samples-leaf` and place thresholds | Leave them out before the fit |
| AdaBoost uses the two-class weight for any number of classes: with three or more, a tree right on fewer than half the rows gets a negative weight, and the fit stops after two | Refuse more than two classes until mlpack is fixed |
| AdaBoost keeps a tree no better than chance, with weight 0; if every tree is one, its probabilities are 0/0 | Refuse a fit in which the weights add up to nothing |
| 0 rounds give an empty model that predicts NaN | Refuse them |
| The tolerance compares a tree's weighted accuracy with the one before | Pass 0 |
| The constructor that takes a tolerance leaves the number of rounds unset | Always pass it to `Train` |
| A tree right on every row gets the weight 1, which is 2 on scikit-learn's scale, and ends the fit, but only where the rows' weights add up to exactly 1; a rounding step below, it gets about 18.7 and the fit goes on until a round's weights add up to exactly 1 or the rounds run out. scikit-learn gives such a tree 1 on its own scale and ends the fit | Accept it. Where the first tree is such a tree the predictions are scikit-learn's. After other trees the vote differs, and a twin pins how |
| Trees recurse once per level to be grown and destroyed, and a loaded AdaBoost cannot be checked | Grow on a stack that fits the depth, keep the trees as flat arrays, and vote over them as mlpack does |
| Extra trees (`ExtraTreesSplit`) keep the last column that splits, not the best, and ignore `min-samples-leaf` when they draw a threshold | Draw thresholds with our own rule (`best_split.hpp`), which keeps the best column and gives no split when a side has too few rows |
| `RandomForest` draws its trees on threads in any order, from mlpack's one generator, so the forest depends on the threads | Grow the trees ourselves, each seeded by its number, and join them in order |
| mlpack has no forest of regression trees | Grow `DecisionTreeRegressor`s in the same loop |
| A tree copies the node's weights for every column it tries | Accept it: extra trees take 2–3 times scikit-learn's time (#67) |
| Naive Bayes divides a class's variance by one less than its rows, and adds an absolute 1e-10 | Scale by (n - 1) / n, and add scikit-learn's share of the largest variance |
| A second batch of its incremental training gives wrong variances and priors that add up to more than 1 | Never train incrementally: `mlpack/extras` merges the counts, means and variances |
| It gives NaN for a class with a variance of 0, and for a row far from every class | Refuse both |
| It multiplies by a dense matrix where a diagonal is meant, so a prediction takes time in the square of the columns | Accept it; report upstream |
| A mixture's fit starts with covariances that also hold the squares of the means | Start from our k-means, and let EM continue from that |
| It takes one step fewer than its limit, and stops a step before scikit-learn | Ask for one more, and take one after it converges |
| It holds the tolerance against the total log-likelihood | Multiply `tol` by the rows |
| A diagonal fit goes to Armadillo's, which ignores the tolerance, hides failures and depends on the threads | Call the overload that weighs rows, with ones |
| Its shares of a row do not add up to 1 where the row's log density is so large that it rounds by about 1, nor then do a step's weights | Divide the fitted weights by their sum, and a prediction's shares by theirs. From such a far start a fit can still take one step more than scikit-learn's |
| The density of a full Gaussian is NaN where terms of both signs overflow, or infinite where BLAS fuses a product with its sum. One such component hides every other, and stops EM before its first step | Take either for a density of 0, inside EM too |
| It caps a covariance's condition number at 1e5 | A policy of ours that adds `reg-covar` |
| `Classify` gives ties to the last component, and underflows for diagonal covariances | Take the first largest of the log densities |
| `DiscreteDistribution` draws its last value, however unlikely, where the running sum of its probabilities rounds to more than 1: with 0.3, 0.1, 0.6 and 0 the component of weight 0 was drawn most often | Scale the weights just below a sum of 1 before drawing |
| Each step computes the densities twice, and a diagonal covariance through a dense product | Accept it; report upstream |
| A hidden Markov model's fit has a fixed limit of 1,000 steps, and stops a step before hmmlearn | An emission type of ours counts the steps and sets the tolerance; take one more after it converges |
| Its first comparison is with a log-likelihood of 0 | The same emission type: a tolerance of 0 until the first step |
| Its diagonal Gaussian, with shares, divides by 1 - Σw² and not by their sum | The same emission type takes one step of mlpack's EM with one component |
| `Generate` begins in state 0, whatever the initial probabilities | Draw the first state from them |
| With known states, a state never left keeps a row of zeros | Make it uniform |
| Each step starts a mixture emission again from k-means, which can lower the likelihood: by 45.8 in one step on wine, with 3 states of 2 full components | An emission type of ours goes on from the mixture it has, by one step of mlpack's EM |
| That step makes the weights of a state that no row can be in NaN | Skip the step: the state keeps its mixture |
| A step makes the transitions of a state that no row leaves equally likely, those of probability 0 in the start too. hmmlearn leaves a row of zeros there and refuses its own model afterwards | Accept it, and say so in the manual; upstream could keep the row it had |
| A step gives a state that no row can be in equal probabilities for all symbols, those that the data lacks too. hmmlearn leaves a row of zeros there | Accept it, and say so in the manual |
| A step's transitions from a state all but never left do not add up to 1, as they are shares of a number whose logarithm rounds | Divide them by their sum. What is lost stays lost: see the known limits |
| Each step computes the densities twice, a row at a time | Accept it; report upstream |
| Linear SVM "probabilities" are raw scores, which its documentation says from 4.9.0 | Expose a decision function only |
| `det::Trainer` is declared and defined with different parameters | Call the overload that takes the timers; report upstream |
| From 4.9.0, mlpack compiles its HTTP client into whatever includes it, unless told not to | Define `MLPACK_DISABLE_HTTPLIB`; `check-library.sh` refuses a library that imports a network function |

## Known limits

- **Wide data:** DBSCAN and single linkage search a kd-tree, which saves little
  above about 15 columns. On the digits (1,797 × 64) with one thread, DBSCAN took
  213 ms against scikit-learn's 7, and single linkage 521 against 78. Comparing
  every pair of rows there, as scikit-learn does, is still to come. The nearest
  neighbours of the digits took 100 ms against 18 (#38).
- **PCA of wide data:** with more columns than rows, mlpack's exact SVD finds a
  component per column and drops most of them. 100 × 3,000 took 3.6 s against
  scikit-learn's 0.06 on two threads. `tsvd-fit` on centred rows took 0.03.

- **Kernel PCA:** mlpack finds every component of the full kernel matrix. On the
  digits it took 7 s against scikit-learn's 3 on two threads. `nystroem-fit` and
  `pca-fit` took 0.2.

- **Deep trees:** a decision tree as deep as its rows needs memory in their
  square, 0.4 GB for 10,000, and time too: 3.8 s.

- **Extra trees** take 2.2 to 2.7 times scikit-learn's time on one thread,
  as a tree copies its weights for each column tried: 4.1 s against 1.9 on
  15,000 × 20, 2.3 against 0.85 for the regressor on Friedman #1 (#67). Random
  forests are within 1.4 times either way.

- **Forest memory:** each tree being grown copies its rows of weight above 0, so
  a team of T threads holds T copies of the data: 6.5 GB for 10⁶ × 100 on 8
  threads.

- **Near-constant columns:** scikit-learn compares a node's values in float32 and
  takes a column whose values there differ by at most 1e-7 as constant; ours splits
  it, so trees can differ deep down.

- **Naive Bayes on wide data:** a prediction takes time and memory in the square of
  the columns. For 1,000 rows and 10 classes on one thread it took 22 ms of
  processor time against scikit-learn's 7 at 100 columns, 1.4 s against 0.1 to 0.5
  at 1,000 and 30 s against 0.46 at 5,000, where it held 0.4 GB, or 1.6 on 8
  threads.

- **Naive Bayes far from 0:** `epsilon` is within 1e-12 of its exact value, and
  scikit-learn's is not. Over 20 draws of 600 × 3 normal values around 1.7e9 the
  two differed by up to 6e-6 of it at a deviation of 1e-3, and 1e-2 at 1e-6. On a
  draw at 1e-3 the labels were the same and the probabilities within 1.1e-12.

- **Naive Bayes in batches:** a result holds each mean as two doubles, `theta` and
  the part of the mean that it rounds off, in a private field. A merge moves the
  mean and the variance from the heavier side, by the lighter one's share of the
  distance between the two means, so the roundings of a mean do not add up over the
  batches (#141). The largest relative error of a variance over ten streams of
  20,000 rows of one class, against exact arithmetic, beside scikit-learn's
  `partial_fit` on the same rows:

  | Rows | κ | Batches of | Ours | scikit-learn |
  |---|---|---|---|---|
  | Normal noise | 10⁶ | 1 | 1.2e-14 | 6.7e-11 |
  | Normal noise | 10⁶ | 10 | 3.2e-15 | 2.0e-11 |
  | In order | 10⁶ | 1 | 5.3e-16 | 1.3e-9 |
  | In order | 10⁶ | 10 | 4.7e-16 | 3.9e-10 |
  | Normal noise | 1.7 × 10⁹ | 1 | 8.9e-15 | 2.4e-7 |
  | Normal noise | 1.7 × 10⁹ | 10 | 1.7e-15 | 9.6e-8 |
  | In order | 1.7 × 10⁹ | 1 | 2.3e-16 | 1.1e-5 |
  | In order | 1.7 × 10⁹ | 10 | 3.4e-16 | 1.7e-6 |

  κ is a column's mean over its deviation. A million rows in order, one by one at a κ
  of 10⁶, were 7.3e-16 off, and a million of noise at a mean of 0 9.2e-15. A column of
  two neighbouring doubles keeps its variance to 4.5e-15 over 20,000 single rows.

  Four things cost digits:

  - **Large batches:** the squares of a batch are a plain sum, as in
    `gaussian-nb-fit`, and equal terms round the same way. A million rows of 0 and 1
    were 2.1e-11 off in one batch or one fit, and under 2e-15 in batches of 1,000.
  - **Fractional weights:** a class's count is a plain sum of its weights. 500,000
    single rows in order, each of weight 0.1, left the variance 1.4e-12 off and the
    mean 4.6e-12 deviations.
  - **Heavy rows first:** the variance is one double, so where the rows so far weigh
    1e14 or more times a batch, every batch can round it by half a last place the
    same way. The loss is in proportion to the batches, at most about 1.1e-16 for
    each: 20,000 single rows after four of weight 3e15 left up to 7.9e-13, with the
    mean within 1e-20 deviations.
  - **A start from `gaussian-nb-fit`:** it gives a mean as one double, and a fit that
    goes on from its result keeps that rounding. 1,000 rows in one call and 1,000 one
    by one, the second thousand a deviation higher, left a variance up to 5.4e-10 off
    at 10⁶ and 9.0e-7 at 1.7 × 10⁹, where from `#f` they left 7.0e-15 at most.

- **Naive Bayes on values a few last places apart:** `gaussian-nb-fit` gives the
  variance of mlpack's one pass, and scikit-learn's `fit` the same: 1, 1 and 1 + 2⁻⁵¹
  give 4.93e-32, where 4.38e-32 is exact. `gaussian-nb-partial-fit` from `#f` gives
  the exact one.

- **Gaussian mixtures:** a fit runs on one thread, since more gave other last bits
  and cost 2 to 36 times the processor time at 20,000 × 50. Ten steps there with 10
  components took 5.6 s with diagonal covariances against scikit-learn's 0.36, and
  6.5 s with full ones against 3.6. A fit of 100 full components of 500 columns
  held 0.9 GB. Probabilities at that size, the least of 25 runs, took 56 ms with
  diagonal covariances against 29 on one thread and 20 against 24 on eight, and
  with full ones 166 against 199 and 43 against 143. A component whose weight
  falls to 0 in a step keeps what mlpack's M-step gave it, which can be a mean far
  outside the rows: 36 for rows of 0 to 12, from a start at 1e10. Nothing reads it
  again. A diagonal start of variance 1e300 and mean 1e200 is refused as too far
  by a fit, though the predictions accept its rows: mlpack squares the distance
  before it divides. A covariance made by hand within a few rounding steps of
  singular, such as a correlation of 1 − 2⁻⁵², gives densities that mean nothing;
  only those that are not finite are caught.

- **Hidden Markov models:** everything after the k-means runs on one thread. Ten
  steps on one sequence of 20,000 × 10 with 10 states took 3.9 s with diagonal
  covariances and 5.8 s with full ones, against hmmlearn's 1.5 and 2.4, or 0.5 and
  1.4 with `implementation="scaling"`. On 200 sequences of 100 rows they took 4.3
  and 4.5 against 2.4 and 6.3. Only full and diagonal covariances; no priors.
  States of 3 components, 5 of them, took 2.0 s and 2.3 s on one sequence of that
  size against 1.3 and 1.8, and 1.4 and 1.8 on 200 against 4.5 and 9.4. On a
  busy machine, with the runs in turn, they took 3.1 and 3.6 against 1.7 and 2.9,
  and 2.3 and 2.8 against 6.8 and 13.9. A fit held 11 MB beside its rows. A
  component whose weight falls to 0 can have a mean far outside the rows, as in a
  Gaussian mixture.

- **Hidden Markov models, rows far off:** the transitions of a state that is all
  but never left come from the logarithm of how often it is. Against exact
  arithmetic, one step's were within 3e-9 where that was 10^-2e7, 3e-6 at 10^-2e11
  and 2e-3 at 10^-2e13. At 10^-2e15 they mean nothing. mlpack squares a distance
  before it divides by a diagonal variance, except for the first row of a path: a
  row 1.4e154 away is out of reach, but as a first row `hmm-predict` and
  `hmm-decode` answer it where `hmm-predict-proba` refuses it and `hmm-score` gives
  `-inf.0`. A path can also score above its sequence, by rounding, where a full
  covariance is all but singular, and by more the larger the values. The most
  measured, as a share of the score, was 3.2e-8 for 3 rows of 4 columns with values
  up to 100, 3.6e-4 for 2 of 3 up to 10,000, 7.4e-4 for 3 to 6 of 8 up to 15,000 and
  1.1e-2 for 2 of 4 up to 150,000. For 50 rows of 4 and 200 of 10 it was about 1e-15
  at every size. Asking for every row by itself ends both, but took 1.1 to 1.5 times
  as long for diagonal scores and probabilities, and up to 3.2 times for paths.

- **Hidden Markov models, a fit in parts:** k steps and then j more can end elsewhere
  than k + j at once. Where a state's probability falls below the smallest double, a
  result holds 0 for it, so the next fit makes its transitions equally likely, while
  one long fit still has the logarithm. Of 323 fits to random rows, with up to 3
  states of 3 components, 2 steps and then 3 gave the bits of 5 in 249, and were
  within 1e-12 of them in 46. In the other 28 the transitions alone differed.
  `gaussian-hmm-fit` does the same.

- **Categorical hidden Markov models:** a table of probabilities may take 1 GiB. A
  fit holds about four times that: with one state it took 258 MB for a table of 64,
  and 1,025 for one of 256, so a fit at the limit needs 4 GiB.

- **Mixtures as states:** a table of covariances may take 1 GiB too, and a fit at that
  limit holds 7.5 GB and more: 16 states of 32 full components of 512 columns peaked
  at 7,542 MiB, and 128 components of 1,024 columns ran out of memory under a limit of
  12 GB. A component costs 1.2 to 1.6 KB beside its numbers, so a fit may have 524,288
  in all. At that limit, on one column, it peaked at 756 MiB with diagonal covariances
  and 948 with full ones. The working memory of a step grows as rows × `n-mix` and has
  no limit, as in `gaussian-mixture-fit`: 2.4 GB for one state of 10,000 components on
  10,000 rows of one column. `gaussian-hmm-fit` and `gaussian-mixture-fit` have no
  limit on their covariances yet: 900 full ones of 1,500 columns end the process.

- **RADICAL** sorts every copy of the rows for each angle on one thread: 5.5 s for
  1,000 × 3. FastICA is to come (#26).

## Order of work

1. Scaffold and core, with k-means end to end.
2. Clustering: DBSCAN, mean shift, single linkage, each a pull request. Euclidean
   distance only: rkt-cuml's cosine and precomputed distances are still to come.
3. Tables, scaling and decomposition (#27).
4. Neighbours and density (#42).
5. Trees, with save and load. Release 0.1.
6. Naive Bayes, mixtures and hidden Markov models.
7. Linear models.
8. Metric learning, recommenders, sparse coding, kernel search, density trees.

Legs 2 to 8 depend only on the first.
