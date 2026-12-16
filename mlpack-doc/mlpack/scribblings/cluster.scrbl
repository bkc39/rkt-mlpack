#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base))

@title[#:tag "clustering"]{Clustering}

@defmodule[mlpack/cluster #:no-declare]
@declare-exporting[mlpack/cluster mlpack]

@(define ev (make-mlpack-eval))

@section[#:tag "kmeans"]{k-means}

k-means places centroids and gives each sample the nearest one, by Euclidean
distance. Every feature counts in its own units, so scale features that are not
comparable.

@defproc[(kmeans-fit [X host-matrix?]
                     [#:init init (or/c 'k-means++ 'random host-matrix?) 'k-means++]
                     [#:n-clusters n-clusters exact-positive-integer?
                      (if (host-matrix? init) (host-matrix-rows init) 8)]
                     [#:n-init n-init (or/c 'auto exact-positive-integer?) 'auto]
                     [#:max-iter max-iter exact-positive-integer? 300]
                     [#:tol tol (>=/c 0) 1e-4]
                     [#:algorithm algorithm (or/c 'lloyd 'elkan 'pelleg-moore) 'lloyd]
                     [#:random-state random-state exact-nonnegative-integer? 0]
                     [#:params params (or/c #f hash?) #f])
         kmeans-result?]{

Clusters the rows of @racket[X] into @racket[n-clusters], at most one per row.

@examples[#:eval ev #:label #f
(define X
  (list*->host-matrix '((0 0) (0 2) (2 0) (2 2) (10 10) (10 12) (12 10) (12 12))))
(define fit (kmeans-fit X #:n-clusters 2))
(kmeans-result-labels fit)
(kmeans-result-centroids fit)
]

The centroids start at @racket[init]:
@itemlist[
 @item{@racket['k-means++] draws rows of @racket[X] that are far apart;}
 @item{@racket['random] draws any rows of @racket[X];}
 @item{a matrix gives the centroids, one per row.}]

The fit runs @racket[n-init] times and keeps the run of lowest @tech{inertia}.
@racket['auto] is 10 runs for @racket['random] and 1 otherwise, and a matrix
always runs once. @racket[random-state] seeds the draws.

A run stops after @racket[max-iter] iterations, or when the summed squared
movement of the centroids is at most @racket[tol] times the mean variance of
@racket[X]'s columns. A centroid that loses all its samples moves to the sample
farthest from its own centroid, or to the largest cluster's centroid when every
sample is on a centroid.

The @racket[algorithm]s differ in how they find the nearest centroid and give the
same clusters. @racket['elkan] skips distances that cannot matter, at the cost of
memory for one number per row and cluster; @racket['pelleg-moore] searches a tree,
and suits few columns. A seed repeats a result exactly, except that
@racket['elkan] on several threads repeats it up to rounding.

@examples[#:eval ev #:label #f
(define start (list*->host-matrix '((0 0) (12 12))))
(kmeans-result-n-iter (kmeans-fit X #:init start #:algorithm 'elkan))
(eval:error (kmeans-fit X #:n-clusters 9))
]}

@defproc[(kmeans-params [params (or/c #f hash?) #f]
                        [#:init init (or/c 'k-means++ 'random host-matrix?) 'k-means++]
                        [#:n-clusters n-clusters exact-positive-integer?
                         (if (host-matrix? init) (host-matrix-rows init) 8)]
                        [#:n-init n-init (or/c 'auto exact-positive-integer?) 'auto]
                        [#:max-iter max-iter exact-positive-integer? 300]
                        [#:tol tol (>=/c 0) 1e-4]
                        [#:algorithm algorithm (or/c 'lloyd 'elkan 'pelleg-moore) 'lloyd]
                        [#:random-state random-state exact-nonnegative-integer? 0])
         (hash/c symbol? any/c)]{

The parameters for @racket[#:params]: those of @racket[params], or the defaults,
with the given keywords' values. Nothing else in @racket[params] changes, so a new
@racket[init] matrix may need @racket[n-clusters] too. The fit checks the values.

@examples[#:eval ev #:label #f
(define tight (kmeans-params #:tol 1e-6))
(hash-ref tight 'max-iter)
(hash-ref (kmeans-params tight #:max-iter 10) 'tol)
]}

@defstruct*[kmeans-result ([centroids host-matrix?]
                           [labels host-vector?]
                           [inertia flonum?]
                           [n-iter exact-positive-integer?])]{

A fit: a centroid per row of @racket[centroids]; in @racket[labels], the row of
each sample's nearest centroid; the @tech{inertia}; and the iterations of the run
that was kept.}

@defproc[(kmeans-predict [centroids host-matrix?] [X host-matrix?]) host-vector?]{

The row of the nearest centroid to each row of @racket[X].

@examples[#:eval ev #:label #f
(define centroids (kmeans-result-centroids (kmeans-fit X #:init start)))
(kmeans-predict centroids (list*->host-matrix '((1 2) (9 9))))
]}

@defproc[(kmeans-transform [centroids host-matrix?] [X host-matrix?]) host-matrix?]{

The Euclidean distance from each row of @racket[X] to each centroid, one column
per centroid.

@examples[#:eval ev #:label #f
(kmeans-transform centroids (list*->host-matrix '((1 1) (4 5))))
]}

@defproc[(kmeans-score [centroids host-matrix?] [X host-matrix?]) flonum?]{

The negated @tech{inertia} of @racket[X], so that a better fit scores higher.

@examples[#:eval ev #:label #f
(kmeans-score centroids X)
]}

@(close-eval ev)
