#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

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
@racket[y]. More classes are refused. Each tree counts the rows that the trees before
it got wrong for more, and the trees then vote, each with its weight. A fit in which
no tree is better than chance fails. @racket[random-state] settles ties.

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

@deftogether[(@defpattern[adaboost-classifier-result
                          #:classes #:n-features-in #:estimator-weights]
              @defproc[(adaboost-classifier-result? [v any/c]) boolean?]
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
weight of each tree in the vote, in a float64 host-vector. A tree that is right on
every row weighs 2 or more, where scikit-learn gives it 1.

@examples[#:eval ev #:label #f
(adaboost-classifier-result-estimator-weights weather)
]

Its name is a pattern that takes the values above
@seclink["matching-results"]{by keyword}.

@examples[#:eval ev #:label #f
(match-define (adaboost-classifier-result #:classes) weather)
classes
]}

@defproc[(adaboost-classifier-predict-proba [result adaboost-classifier-result?]
                                            [X host-matrix?])
         host-matrix?]{

For each row of @racket[X], the probability of each class, as scikit-learn takes it
from the trees' vote: between 0.119 and 0.881 with two classes, and 1 with one.

@examples[#:eval ev #:label #f
(adaboost-classifier-predict-proba weather (list*->host-matrix '((1) (4))))
]}

@defproc[(adaboost-classifier-predict [result adaboost-classifier-result?]
                                      [X host-matrix?])
         (or/c host-vector? list?)]{

The class of each row of @racket[X] with the larger share of the trees' weight; a tie
goes to the first class. The result is a host-vector if the fit was given one, and
otherwise a list.

@examples[#:eval ev #:label #f
(adaboost-classifier-predict weather (list*->host-matrix '((1) (4))))
]}

@(close-eval ev)
