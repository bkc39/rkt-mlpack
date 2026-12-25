#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     racket/base
                     racket/contract/base
                     racket/match))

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
that was kept.

It matches by position, or @seclink["matching-results"]{by keyword}, as this chapter's
other results do.

@examples[#:eval ev #:label #f
(match-define (kmeans-result #:centroids #:n-iter) fit)
n-iter
]}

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

@section[#:tag "mean-shift"]{Mean shift}

Mean shift places a centroid at each peak in the density of the samples, and
finds the number of peaks itself. Its one choice is the @deftech{bandwidth}, the
radius within which samples count as neighbours.

@defproc[(mean-shift-fit [X host-matrix?]
                         [#:bandwidth bandwidth (or/c #f (and/c (>/c 0) (</c +inf.0))) #f]
                         [#:seeds seeds (or/c #f host-matrix?) #f]
                         [#:bin-seeding bin-seeding any/c #f]
                         [#:min-bin-freq min-bin-freq exact-positive-integer? 1]
                         [#:cluster-all cluster-all any/c #t]
                         [#:max-iter max-iter exact-nonnegative-integer? 300]
                         [#:params params (or/c #f hash?) #f])
         mean-shift-result?]{

Clusters the rows of @racket[X]. Each starting point, or seed, moves to the mean of
the samples within @racket[bandwidth] of it, and then again from there. It stops
once a move is at most a thousandth of @racket[bandwidth], or after
@racket[max-iter] moves beyond the first.

Seeds that reach the same peak stop close together. Where several stop within
@racket[bandwidth] of each other, the one with the most samples near it becomes the
centroid.

@examples[#:eval ev #:label #f
(define samples
  (list*->host-matrix '((0) (1) (2) (10) (11) (12) (13) (30))))
(define peaks (mean-shift-fit samples #:bandwidth 4))
(mean-shift-result-centroids peaks)
(mean-shift-result-labels peaks)
]

Without a @racket[bandwidth], the fit uses @racket[(estimate-bandwidth X)].

Every row of @racket[X] is a seed unless @racket[seeds] gives them, one per row.
The time grows with the seeds, so for many samples use @racket[bin-seeding], which
rounds the samples to a grid of cells as wide as @racket[bandwidth] and puts a seed
in each cell that holds @racket[min-bin-freq] samples or more.

Each sample is in the cluster of its nearest centroid. With @racket[cluster-all]
@racket[#f], a sample farther than @racket[bandwidth] from every centroid is noise,
labelled -1:

@examples[#:eval ev #:label #f
(mean-shift-result-labels
 (mean-shift-fit samples
                 #:bandwidth 4
                 #:seeds (list*->host-matrix '((0) (10)))
                 #:cluster-all #f))
(eval:error (mean-shift-fit samples
                            #:bandwidth 4
                            #:seeds (list*->host-matrix '((100)))))
]}

@defproc[(mean-shift-params [params (or/c #f hash?) #f]
                            [#:bandwidth bandwidth (or/c #f (and/c (>/c 0) (</c +inf.0))) #f]
                            [#:seeds seeds (or/c #f host-matrix?) #f]
                            [#:bin-seeding bin-seeding any/c #f]
                            [#:min-bin-freq min-bin-freq exact-positive-integer? 1]
                            [#:cluster-all cluster-all any/c #t]
                            [#:max-iter max-iter exact-nonnegative-integer? 300])
         (hash/c symbol? any/c)]{

The parameters for @racket[mean-shift-fit], as @racket[kmeans-params] makes those
of @racket[kmeans-fit].

@examples[#:eval ev #:label #f
(define wide (mean-shift-params #:bandwidth 15))
(mean-shift-result-centroids (mean-shift-fit samples #:params wide))
]}

@defstruct*[mean-shift-result ([centroids host-matrix?]
                               [labels host-vector?]
                               [n-iter exact-nonnegative-integer?])]{

A fit: a centroid per row of @racket[centroids], the one with the most samples
near it first; in @racket[labels], the row of each sample's centroid, or -1 for
noise; and the largest number of moves that a seed made after its first.}

@defproc[(mean-shift-predict [centroids host-matrix?] [X host-matrix?]) host-vector?]{

The row of the nearest centroid to each row of @racket[X]. No sample is noise here,
however far it is from every centroid.

@examples[#:eval ev #:label #f
(mean-shift-predict (mean-shift-result-centroids peaks)
                    (list*->host-matrix '((3) (9))))
]}

@defproc[(estimate-bandwidth [X host-matrix?]
                             [#:quantile quantile (real-in 0 1) 0.3]
                             [#:n-samples n-samples (or/c #f exact-positive-integer?) #f]
                             [#:random-state random-state exact-nonnegative-integer? 0])
         flonum?]{

A @tech{bandwidth} for @racket[X]: the mean distance within which a sample has the
fraction @racket[quantile] of all samples, itself included. A lower
@racket[quantile] gives more clusters.

The time grows with the square of the rows. @racket[n-samples] uses that many
random rows instead, which @racket[random-state] picks.

@examples[#:eval ev #:label #f
(estimate-bandwidth samples)
(estimate-bandwidth samples #:quantile 0.5)
]}

@section[#:tag "single-linkage"]{Single linkage}

Single linkage starts with a cluster per sample and merges the two closest until
one is left. The distance between two clusters is that between their closest
samples. Clusters can have any shape, but a run of close samples between two of
them joins them.

@defproc[(single-linkage-fit [X host-matrix?]
                             [#:distance-threshold distance-threshold (or/c #f (>=/c 0)) #f]
                             [#:n-clusters n-clusters (or/c #f exact-positive-integer?)
                              (if distance-threshold #f 2)]
                             [#:params params (or/c #f hash?) #f])
         single-linkage-result?]{

Merges the rows of @racket[X], at least two of them, until @racket[n-clusters] are
left, or until the next merge would be at a distance of
@racket[distance-threshold] or more. Give one of the two; with neither,
@racket[n-clusters] is 2.

@examples[#:eval ev #:label #f
(define spaced (list*->host-matrix '((0) (1) (3) (7) (15))))
(define merged (single-linkage-fit spaced #:n-clusters 3))
(single-linkage-result-labels merged)
(single-linkage-result-labels
 (single-linkage-fit spaced #:distance-threshold 5))
(eval:error
 (single-linkage-fit spaced #:n-clusters 2 #:distance-threshold 5))
]

The result also has every merge, down to one cluster:

@examples[#:eval ev #:label #f
(single-linkage-result-children merged)
(single-linkage-result-distances merged)
]

Merges at equal distances can come in any order, so rows with equal distances
between them can have several right answers. The fit always gives the same one.}

@defproc[(single-linkage-params [params (or/c #f hash?) #f]
                                [#:distance-threshold distance-threshold
                                 (or/c #f (>=/c 0)) #f]
                                [#:n-clusters n-clusters (or/c #f exact-positive-integer?)
                                 (if distance-threshold #f 2)])
         (hash/c symbol? any/c)]{

The parameters for @racket[single-linkage-fit], as @racket[kmeans-params] makes
those of @racket[kmeans-fit]. To cut such a set the other way, give both keywords,
one of them @racket[#f].

@examples[#:eval ev #:label #f
(define three (single-linkage-params #:n-clusters 3))
(single-linkage-result-labels
 (single-linkage-fit spaced #:params three #:n-clusters #f #:distance-threshold 5))
]}

@defstruct*[single-linkage-result ([labels host-vector?]
                                   [children host-matrix?]
                                   [distances host-vector?])]{

A fit. @racket[labels] has each sample's cluster. The clusters are numbered from 0
by their last merge, the latest first, and samples on their own come after them.

Row @racket[_i] of @racket[children] is merge @racket[_i], an @racket['int64] matrix
of the two nodes it joins, the smaller first. Nodes below the number of samples
are samples, and merge @racket[_i] makes the node that many plus @racket[_i].
@racket[distances] has the distance of each merge, in order.}

@(close-eval ev)
