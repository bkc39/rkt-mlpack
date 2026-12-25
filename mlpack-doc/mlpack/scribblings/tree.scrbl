#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "tree"]{Decision trees}

@defmodule[mlpack/tree #:no-declare]
@declare-exporting[mlpack/tree mlpack]

@(define ev (make-mlpack-eval))

@defproc[(decision-tree-classifier-fit
          [X host-matrix?]
          [y (or/c host-vector? (listof exact-integer?) (listof string?) (listof symbol?))]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         decision-tree-classifier-result?]{

Grows a tree that splits the rows of @racket[X] in two, and each part again, by
whether one column is at most a threshold, to predict the classes @racket[y]. A
host-vector of classes holds @racket['int64].

Each split is the one that most lowers the @racket[criterion]: @racket['gini], the
chance that two rows of a node differ in class, or @racket['entropy], the entropy of
the classes in bits. A node is split until it holds one class, is at
@racket[max-depth] (the root is at 0), or would leave fewer than
@racket[min-samples-leaf] rows on a side. A fraction @racket[min-samples-leaf] is
that share of the rows, rounded up. A split that lowers nothing is still made, so a
tree can learn that exactly one of two columns is 1.

Each node tries @racket[max-features] columns: all, their square root or base-2
logarithm, a number of them (@racket[1] is one column), or a share (@racket[1.0] is
all of them), rounded down but at least 1, and more until one of them varies in the
node. @racket[random-state] draws the order in which it tries them. Of equally good
splits the first tried wins, so the seed settles ties. A threshold is halfway
between the two values it separates. scikit-learn rounds @racket[X] to 32 bits
first, so its thresholds can differ after about the seventh digit.

@racket[sample-weight] weighs each row in the criterion and in the shares at the
leaves, but not in @racket[min-samples-leaf]. Its values are at least 0, with a sum
of more than 0, and rows of weight 0 are left out.

A tree as deep as its rows, such as one of alternating classes in sorted order, needs
memory in the square of its rows: 0.4 GB for 10,000.

@examples[#:eval ev #:label #f
(define fruit (list*->host-matrix '((150 7) (170 8) (140 7) (110 19) (120 18))))
(define sorts (decision-tree-classifier-fit fruit '(apple apple apple banana banana)))
]}

@defproc[(decision-tree-classifier-params
          [params (or/c #f hash?) #f]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[decision-tree-classifier-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[decision-tree-classifier-result
                          #:classes #:n-features-in #:depth #:n-leaves #:feature-importances]
              @defproc[(decision-tree-classifier-result? [v any/c]) boolean?]
              @defproc[(decision-tree-classifier-result-classes
                        [result decision-tree-classifier-result?])
                       list?]
              @defproc[(decision-tree-classifier-result-n-features-in
                        [result decision-tree-classifier-result?])
                       exact-positive-integer?]
              @defproc[(decision-tree-classifier-result-depth
                        [result decision-tree-classifier-result?])
                       exact-nonnegative-integer?]
              @defproc[(decision-tree-classifier-result-n-leaves
                        [result decision-tree-classifier-result?])
                       exact-positive-integer?])]{

A fit, its classes in increasing order, the number of columns of its rows, the depth
of its tree, and its number of leaves.

@examples[#:eval ev #:label #f
(decision-tree-classifier-result-depth sorts)
(decision-tree-classifier-result-n-leaves sorts)
]

Its name is a pattern that takes these values and the feature importances
@seclink["matching-results"]{by keyword}, as this chapter's other results do.

@examples[#:eval ev #:label #f
(match-define (decision-tree-classifier-result #:depth #:n-leaves) sorts)
(list depth n-leaves)
]}

@defproc[(decision-tree-classifier-predict [result decision-tree-classifier-result?]
                                           [X host-matrix?])
         (or/c host-vector? list?)]{

The class of each row of @racket[X]: the one with the largest share in the leaf the
row reaches. If classes tie, the first in
@racket[decision-tree-classifier-result-classes] wins. The result is a host-vector if
the fit was given one, and otherwise a list.

@examples[#:eval ev #:label #f
(decision-tree-classifier-predict sorts (list*->host-matrix '((160 9) (115 15))))
]}

@defproc[(decision-tree-classifier-predict-proba [result decision-tree-classifier-result?]
                                                 [X host-matrix?])
         host-matrix?]{

Each class's share of the weight of the fitted rows in the leaf each row of
@racket[X] reaches, with a row per row of @racket[X] and a column per class.

@examples[#:eval ev #:label #f
(decision-tree-classifier-predict-proba sorts (list*->host-matrix '((135 10))))
]}

@defproc[(decision-tree-regressor-fit
          [X host-matrix?]
          [y host-vector?]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f]
          [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         decision-tree-regressor-result?]{

Grows a tree as @racket[decision-tree-classifier-fit] does, to predict the targets
@racket[y]. Each split most lowers the weighted variance of the targets, and a leaf
predicts their weighted mean. A node whose variance is at most 2.2e-16 is a leaf, as
in scikit-learn, so targets that small should be scaled first.

@examples[#:eval ev #:label #f
(define days (list*->host-matrix '((1) (2) (3) (10))))
(define warmth
  (decision-tree-regressor-fit days (list->host-vector '(14 16 21 5)) #:max-depth 1))
]}

@defproc[(decision-tree-regressor-params
          [params (or/c #f hash?) #f]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) #f]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:max-features max-features
           (or/c #f 'sqrt 'log2 exact-positive-integer? (and/c real? (>/c 0) (<=/c 1)))
           #f]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[decision-tree-regressor-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[decision-tree-regressor-result
                          #:n-features-in #:depth #:n-leaves #:feature-importances]
              @defproc[(decision-tree-regressor-result? [v any/c]) boolean?]
              @defproc[(decision-tree-regressor-result-n-features-in
                        [result decision-tree-regressor-result?])
                       exact-positive-integer?]
              @defproc[(decision-tree-regressor-result-depth
                        [result decision-tree-regressor-result?])
                       exact-nonnegative-integer?]
              @defproc[(decision-tree-regressor-result-n-leaves
                        [result decision-tree-regressor-result?])
                       exact-positive-integer?])]{

A fit, the number of columns of its rows, the depth of its tree, and its number of
leaves.}

@defproc[(decision-tree-regressor-predict [result decision-tree-regressor-result?]
                                          [X host-matrix?])
         host-vector?]{

The target of each row of @racket[X], in a float64 host-vector.

@examples[#:eval ev #:label #f
(decision-tree-regressor-predict warmth (list*->host-matrix '((2.8) (9))))
]}

@deftogether[(@defproc[(decision-tree-classifier-result-feature-importances
                        [result decision-tree-classifier-result?])
                       host-vector?]
              @defproc[(decision-tree-regressor-result-feature-importances
                        [result decision-tree-regressor-result?])
                       host-vector?])]{

The importance of each column of the rows the tree was fitted on, in a float64
host-vector, as in scikit-learn. Each node that splits on a column adds to it the
weight of its rows times its impurity, less the same for each of its two parts; the
sums are divided by the weight of the root, then each is taken as a share of their
total. A column the tree never splits on, such as a constant one, gets 0. A tree that
is a single leaf gives zeros, as does one whose total is not more than 0. Where the
splits lower the impurity by rounding error alone, the shares are of that error, and
can be less than 0 or more than 1, as in scikit-learn.

@examples[#:eval ev #:label #f
(decision-tree-classifier-result-feature-importances sorts)
]}

@(close-eval ev)
