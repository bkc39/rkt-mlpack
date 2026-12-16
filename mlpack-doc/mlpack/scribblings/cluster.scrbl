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

Distances are Euclidean and every feature counts in its own units, so scale
features that are not comparable. A distance within rounding of a limit such as
@racket[#:eps] can fall on either side of it.

@section[#:tag "kmeans"]{k-means}

k-means places centroids and gives each sample the nearest one.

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

@section[#:tag "dbscan"]{DBSCAN}

DBSCAN finds regions dense with samples, of any shape, and leaves the samples
between them out as noise. It has no centroids, so it labels only the samples it
was given.

@defproc[(dbscan-fit [X host-matrix?]
                     [#:eps eps (and/c (>/c 0) (</c +inf.0)) 0.5]
                     [#:min-samples min-samples exact-positive-integer? 5]
                     [#:params params (or/c #f hash?) #f]
                     [#:sample-weight sample-weight (or/c #f host-vector?) #f])
         dbscan-result?]{

Clusters the rows of @racket[X]. A sample is @deftech[#:key "core sample"]{core}
when at least @racket[min-samples] samples, itself included, are at most
@racket[eps] from it. Core samples that close to each other share a cluster. A
sample that is not core joins the first cluster with a core sample that close, or
is noise.

@examples[#:eval ev #:label #f
(define line (list*->host-matrix '((0) (1) (2) (4) (6) (7) (8) (20))))
(define regions (dbscan-fit line #:eps 2 #:min-samples 4))
(dbscan-result-labels regions)
(dbscan-result-core-sample-indices regions)
]

@racket[sample-weight] has a number per row, and a sample is core when the
weights near it add up to @racket[min-samples]. Fractions add up with rounding, so
a sum that should equal @racket[min-samples] can fall short. A weight of 3 stands
for three copies of the row:

@examples[#:eval ev #:label #f
(dbscan-result-labels
 (dbscan-fit line
             #:eps 2
             #:min-samples 4
             #:sample-weight (list->host-vector '(1 1 1 1 1 1 1 4))))
(eval:error (dbscan-fit line #:eps 0))
]}

@defproc[(dbscan-params [params (or/c #f hash?) #f]
                        [#:eps eps (and/c (>/c 0) (</c +inf.0)) 0.5]
                        [#:min-samples min-samples exact-positive-integer? 5])
         (hash/c symbol? any/c)]{

The parameters for @racket[dbscan-fit], as @racket[kmeans-params] makes those of
@racket[kmeans-fit].

@examples[#:eval ev #:label #f
(define dense (dbscan-params #:eps 2 #:min-samples 4))
(dbscan-result-labels (dbscan-fit line #:params dense))
]}

@defstruct*[dbscan-result ([labels host-vector?]
                           [core-sample-indices host-vector?])]{

A fit: in @racket[labels], each sample's cluster, or -1 for noise, with the
clusters numbered from 0 by their first @tech{core sample}; and the rows of the
core samples, in order.}

@(close-eval ev)
