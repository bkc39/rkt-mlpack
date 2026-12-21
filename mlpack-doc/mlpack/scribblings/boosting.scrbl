#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base))

@title[#:tag "boosting"]{Boosted trees}

@declare-exporting[mlpack/tree mlpack]

@(define ev (make-mlpack-eval))

@defproc[(adaboost-classifier-fit
          [X host-matrix?]
          [y (or/c host-vector? (listof exact-integer?) (listof string?) (listof symbol?))]
          [#:n-estimators n-estimators exact-positive-integer? 50]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) 1]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:random-state random-state exact-nonnegative-integer? 0]
          [#:params params (or/c #f hash?) #f])
         adaboost-classifier-result?]{

Grows up to @racket[n-estimators] trees in turn, each as
@racket[decision-tree-classifier-fit] grows one, to predict one or two classes
@racket[y]. More classes are refused. The rows start with equal weights. A tree whose
weighted share of wrong rows is @italic{e} gets the weight
ln((1 − @italic{e})/@italic{e}) in the vote, and the weights of the rows it got wrong
are then multiplied by (1 − @italic{e})/@italic{e}. If no tree is better than chance,
as none of depth 1 is on XOR, the fit fails. @racket[random-state] draws the order in
which a node tries the columns, which settles ties. The fit runs on one thread.

@examples[#:eval ev #:label #f
(define days (list*->host-matrix '((0) (1) (2) (3) (4) (5))))
(define weather (adaboost-classifier-fit days '(dry dry dry wet wet dry) #:n-estimators 2))
]}

@defproc[(adaboost-classifier-params
          [params (or/c #f hash?) #f]
          [#:n-estimators n-estimators exact-positive-integer? 50]
          [#:criterion criterion (or/c 'gini 'entropy) 'gini]
          [#:max-depth max-depth (or/c #f exact-positive-integer?) 1]
          [#:min-samples-leaf min-samples-leaf
           (or/c exact-positive-integer? (and/c real? (>/c 0) (</c 1)))
           1]
          [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[adaboost-classifier-fit], as @racket[kmeans-params] makes
those of @racket[kmeans-fit].}

@deftogether[(@defproc[(adaboost-classifier-result? [v any/c]) boolean?]
              @defproc[(adaboost-classifier-result-classes
                        [result adaboost-classifier-result?])
                       list?]
              @defproc[(adaboost-classifier-result-n-features-in
                        [result adaboost-classifier-result?])
                       exact-positive-integer?]
              @defproc[(adaboost-classifier-result-estimator-weights
                        [result adaboost-classifier-result?])
                       host-vector?])]{

A fit, its classes in increasing order, the number of columns of its rows, and the
weight of each of its trees in the vote, in a float64 host-vector with an element per
tree.

@examples[#:eval ev #:label #f
(adaboost-classifier-result-estimator-weights weather)
]}

@defproc[(adaboost-classifier-predict-proba [result adaboost-classifier-result?]
                                            [X host-matrix?])
         host-matrix?]{

For each row of @racket[X], the probability of each class, as scikit-learn takes it
from the vote. Where @italic{s}₀ and @italic{s}₁ are the shares of the trees' weight
that vote for each class, the second has 1/(1 + exp(−2(@italic{s}₁ − @italic{s}₀))),
so every probability is between 0.12 and 0.88. With one class it is 1.

@examples[#:eval ev #:label #f
(adaboost-classifier-predict-proba weather (list*->host-matrix '((1) (4))))
]}

@defproc[(adaboost-classifier-predict [result adaboost-classifier-result?]
                                      [X host-matrix?])
         (or/c host-vector? list?)]{

The class of each row of @racket[X] with the larger share of the trees' weight; of
equal shares, the first in @racket[adaboost-classifier-result-classes]. A host-vector
if the fit was given one, and otherwise a list.

@examples[#:eval ev #:label #f
(adaboost-classifier-predict weather (list*->host-matrix '((1) (4))))
]}

@(close-eval ev)
