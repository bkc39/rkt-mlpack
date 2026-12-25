#lang scribble/manual
@(require scribble/example
          "defpattern.rkt"
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

@title[#:tag "neighbors"]{Nearest neighbours}

@defmodule[mlpack/neighbors #:no-declare]
@declare-exporting[mlpack/neighbors mlpack]

@(define ev (make-mlpack-eval))

@defproc[(nearest-neighbors-fit [X host-matrix?]
                                [#:n-neighbors n-neighbors exact-positive-integer? 5]
                                [#:radius radius (and/c (>=/c 0) (</c +inf.0)) 1.0]
                                [#:metric metric (or/c 'euclidean 'manhattan 'chebyshev 'cosine)
                                 'euclidean]
                                [#:params params (or/c #f hash?) #f])
         nearest-neighbors-result?]{

Copies the rows of @racket[X] into a search tree, which any number of threads can
search at once. The tree is in mlpack's memory, and is freed when nothing refers to
the result.

The distance between two rows is, by @racket[metric]:
@itemlist[
 @item{@racket['euclidean], the length of their difference;}
 @item{@racket['manhattan], the sum of their columns' differences;}
 @item{@racket['chebyshev], the largest of their columns' differences;}
 @item{@racket['cosine], 1 less the cosine of the angle between them. Rows of zeros
       are not allowed.}]

@examples[#:eval ev #:label #f
(define X (list*->host-matrix '((0 0) (3 0) (0 4) (6 8))))
(define fitted (nearest-neighbors-fit X #:n-neighbors 2))
]

A search is fast in few columns, where the tree rules out most rows. With more than
about 15 columns it visits nearly all of them, and scikit-learn is faster.}

@defproc[(nearest-neighbors-params [params (or/c #f hash?) #f]
                                   [#:n-neighbors n-neighbors exact-positive-integer? 5]
                                   [#:radius radius (and/c (>=/c 0) (</c +inf.0)) 1.0]
                                   [#:metric metric (or/c 'euclidean 'manhattan 'chebyshev 'cosine)
                                    'euclidean])
         (hash/c symbol? any/c)]{

The parameters for @racket[nearest-neighbors-fit], as @racket[kmeans-params] makes
those of @racket[kmeans-fit].}

@deftogether[(@defpattern[nearest-neighbors-result #:n-samples-fit #:n-features-in]
              @defproc[(nearest-neighbors-result? [v any/c]) boolean?]
              @defproc[(nearest-neighbors-result-n-samples-fit [result nearest-neighbors-result?])
                       exact-positive-integer?]
              @defproc[(nearest-neighbors-result-n-features-in [result nearest-neighbors-result?])
                       exact-positive-integer?])]{

A fit, and the number of its rows and of their columns.

Its name is a pattern that takes the values above
@seclink["matching-results"]{by keyword}, as this chapter's other results do.

@examples[#:eval ev #:label #f
(match-define (nearest-neighbors-result #:n-samples-fit n) fitted)
n
]}

@defproc[(nearest-neighbors-kneighbors [result nearest-neighbors-result?]
                                       [X (or/c #f host-matrix?) #f]
                                       [#:n-neighbors n-neighbors (or/c #f exact-positive-integer?)
                                        #f])
         (values host-matrix? host-matrix?)]{

The distances to the nearest fitted rows of each row of @racket[X], nearest first,
and the indices of those rows. Both have a row per row of @racket[X] and
@racket[n-neighbors] columns, by default as many as the fit was given.

@examples[#:eval ev #:label #f
(nearest-neighbors-kneighbors fitted (list*->host-matrix '((6 4))))
]

Without @racket[X], the neighbours of each fitted row, which leave out the row
itself:

@examples[#:eval ev #:label #f
(define-values (distances indices)
  (nearest-neighbors-kneighbors fitted #:n-neighbors 1))
indices
(eval:error (nearest-neighbors-kneighbors fitted #:n-neighbors 4))
]

The order of rows at the same distance is not specified, nor is which of them are
left out when there are too many.}

@defproc[(nearest-neighbors-kfurthest [result nearest-neighbors-result?]
                                      [X (or/c #f host-matrix?) #f]
                                      [#:n-neighbors n-neighbors (or/c #f exact-positive-integer?)
                                       #f])
         (values host-matrix? host-matrix?)]{

Like @racket[nearest-neighbors-kneighbors], but the furthest fitted rows, furthest
first.

@examples[#:eval ev #:label #f
(nearest-neighbors-kfurthest fitted #:n-neighbors 1)
]}

@defproc[(nearest-neighbors-radius-neighbors [result nearest-neighbors-result?]
                                             [X (or/c #f host-matrix?) #f]
                                             [#:radius radius
                                              (or/c #f (and/c (>=/c 0) (</c +inf.0))) #f])
         (values (vectorof host-vector?) (vectorof host-vector?))]{

The distances to every fitted row at most @racket[radius] from each row of
@racket[X], nearest first, and the indices of those rows. Both have a vector per
row of @racket[X], and it can be empty. The @racket[radius] is by default the one
that the fit was given. Without @racket[X], the neighbours of each fitted row,
which leave out the row itself.

@examples[#:eval ev #:label #f
(define-values (near-distances near)
  (nearest-neighbors-radius-neighbors fitted #:radius 4))
near
]

A row whose distance differs from the @racket[radius] only by rounding may be in or
out.}

@defproc[(kneighbors-classifier-fit [X host-matrix?]
                                    [y (or/c host-vector?
                                             (listof exact-integer?)
                                             (listof string?)
                                             (listof symbol?))]
                                    [#:n-neighbors n-neighbors exact-positive-integer? 5]
                                    [#:weights weights (or/c 'uniform 'distance) 'uniform]
                                    [#:metric metric
                                     (or/c 'euclidean 'manhattan 'chebyshev 'cosine)
                                     'euclidean]
                                    [#:params params (or/c #f hash?) #f])
         kneighbors-classifier-result?]{

Keeps the rows of @racket[X] with their classes @racket[y], to predict a row's
class from those of the fitted rows nearest it. A host-vector of classes holds
@racket['int64].

With the @racket[weights] @racket['uniform], each of the @racket[n-neighbors]
neighbours has one vote. With @racket['distance], a vote counts as 1 over the
distance, and if any neighbours are at a distance of 0, only they vote. The
@racket[metric] is that of @racket[nearest-neighbors-fit].

@examples[#:eval ev #:label #f
(define fruit (list*->host-matrix '((150 7) (170 8) (140 7) (110 19) (120 18))))
(define sorts
  (kneighbors-classifier-fit fruit
                             '(apple apple apple banana banana)
                             #:n-neighbors 3))
]}

@defproc[(kneighbors-classifier-params
          [params (or/c #f hash?) #f]
          [#:n-neighbors n-neighbors exact-positive-integer? 5]
          [#:weights weights (or/c 'uniform 'distance) 'uniform]
          [#:metric metric (or/c 'euclidean 'manhattan 'chebyshev 'cosine) 'euclidean])
         (hash/c symbol? any/c)]{

The parameters for @racket[kneighbors-classifier-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[kneighbors-classifier-result
                          #:classes #:n-samples-fit #:n-features-in]
              @defproc[(kneighbors-classifier-result? [v any/c]) boolean?]
              @defproc[(kneighbors-classifier-result-classes
                        [result kneighbors-classifier-result?])
                       list?]
              @defproc[(kneighbors-classifier-result-n-samples-fit
                        [result kneighbors-classifier-result?])
                       exact-positive-integer?]
              @defproc[(kneighbors-classifier-result-n-features-in
                        [result kneighbors-classifier-result?])
                       exact-positive-integer?])]{

A fit, its classes in increasing order, and the number of its rows and of their
columns.}

@defproc[(kneighbors-classifier-predict [result kneighbors-classifier-result?]
                                        [X (or/c #f host-matrix?) #f])
         (or/c host-vector? list?)]{

The class with the most votes for each row of @racket[X]. If classes tie, the first
in @racket[kneighbors-classifier-result-classes] wins. The result is a host-vector if
the fit was given one, and otherwise a list. Without @racket[X], the class of each
fitted row, by the votes of the others.

@examples[#:eval ev #:label #f
(kneighbors-classifier-predict sorts (list*->host-matrix '((160 9) (115 15))))
]}

@defproc[(kneighbors-classifier-predict-proba [result kneighbors-classifier-result?]
                                              [X (or/c #f host-matrix?) #f])
         host-matrix?]{

Each class's share of the votes, with a row per row of @racket[X] and a column per
class.

@examples[#:eval ev #:label #f
(kneighbors-classifier-result-classes sorts)
(kneighbors-classifier-predict-proba sorts (list*->host-matrix '((160 9) (115 15))))
]}

@defproc[(kneighbors-regressor-fit [X host-matrix?]
                                   [y (or/c host-vector? host-matrix?)]
                                   [#:n-neighbors n-neighbors exact-positive-integer? 5]
                                   [#:weights weights (or/c 'uniform 'distance) 'uniform]
                                   [#:metric metric
                                    (or/c 'euclidean 'manhattan 'chebyshev 'cosine)
                                    'euclidean]
                                   [#:params params (or/c #f hash?) #f])
         kneighbors-regressor-result?]{

Keeps the rows of @racket[X] with their targets @racket[y], to predict a row's
target as the average of those of the fitted rows nearest it. A host-vector has one
target per row, and a host-matrix a row of them. The other parameters are those of
@racket[kneighbors-classifier-fit], whose @racket[weights] here weigh the average.}

@defproc[(kneighbors-regressor-params
          [params (or/c #f hash?) #f]
          [#:n-neighbors n-neighbors exact-positive-integer? 5]
          [#:weights weights (or/c 'uniform 'distance) 'uniform]
          [#:metric metric (or/c 'euclidean 'manhattan 'chebyshev 'cosine) 'euclidean])
         (hash/c symbol? any/c)]{

The parameters for @racket[kneighbors-regressor-fit], as @racket[kmeans-params]
makes those of @racket[kmeans-fit].}

@deftogether[(@defpattern[kneighbors-regressor-result #:n-samples-fit #:n-features-in]
              @defproc[(kneighbors-regressor-result? [v any/c]) boolean?]
              @defproc[(kneighbors-regressor-result-n-samples-fit
                        [result kneighbors-regressor-result?])
                       exact-positive-integer?]
              @defproc[(kneighbors-regressor-result-n-features-in
                        [result kneighbors-regressor-result?])
                       exact-positive-integer?])]{

A fit, and the number of its rows and of their columns.}

@defproc[(kneighbors-regressor-predict [result kneighbors-regressor-result?]
                                       [X (or/c #f host-matrix?) #f])
         (or/c host-vector? host-matrix?)]{

The target of each row of @racket[X], in a host-vector if the fit was given one, and
otherwise in a host-matrix. Without @racket[X], the target of each fitted row, as the
others predict it.

@examples[#:eval ev #:label #f
(define days (list*->host-matrix '((1) (2) (3) (10))))
(define warmth
  (kneighbors-regressor-fit days (list->host-vector '(14 16 21 5)) #:n-neighbors 2))
(kneighbors-regressor-predict warmth (list*->host-matrix '((2.8) (9))))
]}

@(close-eval ev)
