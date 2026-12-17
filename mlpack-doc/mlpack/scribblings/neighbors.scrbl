#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base))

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

@deftogether[(@defproc[(nearest-neighbors-result? [v any/c]) boolean?]
              @defproc[(nearest-neighbors-result-n-samples-fit [result nearest-neighbors-result?])
                       exact-positive-integer?]
              @defproc[(nearest-neighbors-result-n-features-in [result nearest-neighbors-result?])
                       exact-positive-integer?])]{

A fit, and the number of its rows and of their columns.}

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

@(close-eval ev)
