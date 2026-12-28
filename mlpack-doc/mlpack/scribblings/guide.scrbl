#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label datasets/core
                     mlpack
                     plot
                     racket/base
                     racket/contract/base
                     racket/list
                     racket/match
                     racket/math))

@title[#:tag "guide" #:style 'toc]{Guide}

@local-table-of-contents[]

@(define ev (make-mlpack-eval '(require datasets/core plot/pict racket/list racket/match racket/math)))

@section[#:tag "first-clustering"]{A first clustering}

The iris data (R. A. Fisher, 1936, from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C56C76"]{doi:10.24432/C56C76}, under
CC BY 4.0) measures 150 flowers of three species, 50 each, in four columns.
@racketmodname[datasets/core], from the @tt{datasets-core} package, has it:

@racketblock[
(require datasets/core mlpack plot/pict racket/list racket/match racket/math)
]

Every algorithm takes a @tech{host matrix} with one sample per row:

@examples[#:eval ev #:label #f
(define iris (load-dataset-table 'iris))
(define X
  (table->host-matrix
   iris
   #:columns '("sepal-length" "sepal-width" "petal-length" "petal-width")))
X
]

@racket[kmeans-fit] places three centroids and gives each flower the nearest:

@examples[#:eval ev #:label #f
(define fit (kmeans-fit X #:n-clusters 3))
(kmeans-result-centroids fit)
(kmeans-result-labels fit)
]

It never saw the species, so here are the flowers of each species in each
cluster:

@examples[#:eval ev #:label #f
(define labels (host-vector->list (kmeans-result-labels fit)))
(define species (vector->list (dataset-table-column iris "species")))
(for/list ([same (in-list (group-by values (map list species labels)))])
  (append (first same) (list (length same))))
]

Setosa is a cluster of its own. The other two species overlap, and 16 of their
flowers are in the other's cluster:

@examples[#:eval ev #:label #f
(define petals
  (host-matrix->list*
   (table->host-matrix iris #:columns '("petal-length" "petal-width"))))
(plot (for/list ([cluster (in-range 3)])
        (points (for/list ([petal (in-list petals)]
                           [label (in-list labels)]
                           #:when (= label cluster))
                  petal)
                #:color (add1 cluster)
                #:sym (list-ref '(fullcircle fulltriangle fullsquare) cluster)
                #:label (format "cluster ~a" cluster)))
      #:x-min 0 #:x-max 8 #:x-label "petal length (cm)"
      #:y-min 0 #:y-max 3 #:y-label "petal width (cm)"
      #:legend-anchor 'top-left)
]

The centroids are all that @racket[kmeans-predict] needs to label new flowers:

@examples[#:eval ev #:label #f
(kmeans-predict (kmeans-result-centroids fit)
                (list*->host-matrix '((5.0 3.4 1.5 0.2)
                                      (5.9 2.8 4.3 1.3)
                                      (6.6 3.0 5.6 2.0))))
]

@section[#:tag "matching-results"]{Taking a result apart}

Every result is also a @racket[match] pattern. A keyword names an accessor, and what
follows it matches the value. A keyword alone binds its own name.

@examples[#:eval ev #:label #f
(match-define (kmeans-result #:inertia #:n-iter iterations) fit)
inertia
iterations
]

A result of another type does not match, so one function can take several.
DBSCAN's label for noise is -1:

@examples[#:eval ev #:label #f
(define (cluster-labels result)
  (match result
    [(or (kmeans-result #:labels) (dbscan-result #:labels)) labels]))
(remove-duplicates (host-vector->list (cluster-labels fit)))
(remove-duplicates (host-vector->list (cluster-labels (dbscan-fit X))))
]

A result type with a constructor can be exported again with @racket[contract-out]. It keeps
its pattern by position and loses its pattern by keyword:

@examples[#:eval ev #:label #f
(module contracted racket/base
  (require mlpack racket/contract/base)
  (provide (contract-out
            (struct kmeans-result ([centroids any/c] [labels any/c]
                                   [inertia any/c] [n-iter any/c])))))
(let ()
  (local-require 'contracted)
  (match fit
    [(kmeans-result _ _ inertia _) inertia]))
(eval:error
 (let ()
   (local-require 'contracted)
   (match fit
     [(kmeans-result #:inertia) inertia])))
]

A pattern by keyword with as many items as the type has fields is taken as one by position:
it compiles, and matches no result.

@examples[#:eval ev #:label #f
(let ()
  (local-require 'contracted)
  (match fit
    [(kmeans-result #:inertia i #:labels l) i]
    [_ 'no-match]))
]

@racket[let-result] binds accessors without naming the type, so it takes any result that has them.
Use a pattern where the type is known: a misspelled keyword does not compile, while a name that
@racket[let-result] cannot find is an error only when the code runs.

@examples[#:eval ev #:label #f
(define (cluster-count result)
  (let-result ([(labels) result])
    (length (remove -1 (remove-duplicates (host-vector->list labels))))))
(map cluster-count (list fit (mean-shift-fit X) (dbscan-fit X)))
]

@section[#:tag "scaling"]{Scaling features}

The wine data (S. Aeberhard and M. Forina, 1991, from the same repository,
@hyperlink["https://doi.org/10.24432/C5PC7J"]{doi:10.24432/C5PC7J}, under
CC BY 4.0) measures 178 wines from three cultivars in thirteen columns, whose
units have nothing to do with each other:

@examples[#:eval ev #:label #f
(define wine (load-dataset-table 'wine))
(define measured (remove "cultivar" (dataset-table-names wine)))
(define wines (table->host-matrix wine #:columns measured))
(define-values (scaler scaled-wines) (standard-scaler-fit-transform wines))
(for/list ([name (in-list measured)]
           [deviation (in-list (host-vector->list (standard-scaler-result-scale scaler)))]
           #:when (or (< deviation 0.2) (> deviation 10)))
  (list name deviation))
]

A distance between two wines is hardly more than their difference in proline.
Here are the wines of each cultivar, a row each, in three clusters. Without
scaling the clusters mix the cultivars, and with it they nearly are the
cultivars:

@examples[#:eval ev #:label #f
(define cultivars (vector->list (dataset-table-column wine "cultivar")))
(define (wines-per-cluster X)
  (define fit (kmeans-fit X #:n-clusters 3 #:n-init 10))
  (define labels (host-vector->list (kmeans-result-labels fit)))
  (for/list ([cultivar (in-list '("1" "2" "3"))])
    (for/list ([cluster (in-range 3)])
      (count (lambda (c l) (and (equal? c cultivar) (= l cluster))) cultivars labels))))
(wines-per-cluster wines)
(wines-per-cluster scaled-wines)
]

Give a fitted scaler the rows to predict too, so that they are in the units of
the fit:

@examples[#:eval ev #:label #f
(define scaled-fit (kmeans-fit scaled-wines #:n-clusters 3 #:n-init 10))
(define new-wine
  (list*->host-matrix '((13.7 1.8 2.4 17.5 103 2.8 3.0 0.28 2.0 5.6 1.1 3.2 1100))))
(kmeans-predict (kmeans-result-centroids scaled-fit)
                (standard-scaler-transform scaler new-wine))
]

@section[#:tag "fewer-dimensions"]{Seeing many columns at once}

@racket[pca-fit] finds the directions in which samples differ most. Two of them
carry more than half of what the thirteen columns say about the wines:

@examples[#:eval ev #:label #f
(define-values (wine-pca wine-scores) (pca-fit-transform scaled-wines #:n-components 2))
(pca-result-explained-variance-ratio wine-pca)
(define (plot-cultivars scores)
  (define rows (map cons cultivars (host-matrix->list* scores)))
  (plot (for/list ([wines (in-list (group-by car rows))]
                   [color (in-naturals 1)]
                   [sym (in-list '(fullcircle fulltriangle fullsquare))])
          (points (map cdr wines)
                  #:color color
                  #:sym sym
                  #:label (format "cultivar ~a" (car (first wines)))))
        #:x-min -5 #:x-max 5 #:x-label "first component"
        #:y-min -7 #:y-max 4 #:y-label "second component"
        #:legend-anchor 'bottom-left))
(plot-cultivars wine-scores)
]

The columns that weigh most in the first component:

@examples[#:eval ev #:label #f
(match-define (list first-component _) (host-matrix->list* (pca-result-components wine-pca)))
(take (sort (map list measured first-component) > #:key (compose1 abs second)) 4)
]

@section[#:tag "choosing-k"]{Choosing the number of clusters}

The @deftech{inertia} is the sum of the squared distances from the samples to
their centroids. It falls with every added cluster, and where it stops falling
fast is a hint at how many there are. Ten starts per fit keep a poor one from
hiding that:

@examples[#:eval ev #:label #f
(define inertias
  (for/list ([k (in-range 1 8)])
    (define fit (kmeans-fit X #:n-clusters k #:n-init 10))
    (vector k (kmeans-result-inertia fit))))
(plot (list (lines inertias) (points inertias))
      #:x-min 0 #:x-max 8 #:x-label "clusters"
      #:y-min 0 #:y-max 700 #:y-label "inertia")
]

@racket[mean-shift-fit] needs no number of clusters. It finds the peaks in the
density of the samples from a radius, which it estimates unless it is given:

@examples[#:eval ev #:label #f
(mean-shift-result-centroids (mean-shift-fit X))
(mean-shift-result-centroids (mean-shift-fit X #:bandwidth 0.8))
]

@section[#:tag "any-shape"]{Clusters of any shape}

k-means draws straight borders halfway between centroids, so it cuts through
long or curved clusters. Here are two crescents and one sample apart from both:

@examples[#:eval ev #:label #f
(define (crescent x y start)
  (for/list ([angle (in-range start (+ start pi) (/ pi 60))])
    (list (+ x (cos angle)) (+ y (sin angle)))))
(define samples
  (append (crescent 0 0 0) (crescent 1 0.4 pi) '((2.2 1.2))))
(define crescents (list*->host-matrix samples))
(define (plot-clusters labels)
  (define labelled (map cons samples (host-vector->list labels)))
  (plot (for/list ([cluster (in-list (group-by cdr labelled))])
          (match-define (cons (cons _ label) _) cluster)
          (points (map car cluster)
                  #:color (add1 label)
                  #:sym (if (= label -1) 'times 'fullcircle)
                  #:label (if (= label -1) "noise" (format "cluster ~a" label))))
        #:x-min -1.5 #:x-max 2.5 #:y-min -1 #:y-max 2
        #:x-label #f #:y-label #f))
(plot-clusters (kmeans-result-labels (kmeans-fit crescents #:n-clusters 2)))
]

@racket[dbscan-fit] joins samples that are close to each other instead. It finds
the number of clusters itself, and marks samples far from all of them as noise:

@examples[#:eval ev #:label #f
(plot-clusters
 (dbscan-result-labels (dbscan-fit crescents #:eps 0.2 #:min-samples 3)))
]

@racket[#:eps] is the distance that counts as close. Too small, and everything is
noise; too large, and the clusters merge:

@examples[#:eval ev #:label #f
(for/list ([eps (in-list '(0.01 0.2 0.8))])
  (define labels
    (dbscan-result-labels (dbscan-fit crescents #:eps eps #:min-samples 3)))
  (remove-duplicates (host-vector->list labels)))
]

@racket[single-linkage-fit] shows where such a distance could lie. It merges the
closest clusters until one is left, and the last merges are far longer than those
within a crescent:

@examples[#:eval ev #:label #f
(take-right
 (host-vector->list (single-linkage-result-distances (single-linkage-fit crescents)))
 4)
]

A cut at any distance between them finds the crescents and the sample apart:

@examples[#:eval ev #:label #f
(plot-clusters
 (single-linkage-result-labels
  (single-linkage-fit crescents #:distance-threshold 0.2)))
]

@section[#:tag "clusters-that-overlap"]{Clusters that overlap}

k-means knows only distances, and put 16 flowers in the wrong cluster. A Gaussian mixture
gives every cluster its own size, shape and direction, and does better where they overlap:

@examples[#:eval ev #:label #f
(define mixture (gaussian-mixture-fit X #:n-components 3))
(define components (host-vector->list (gaussian-mixture-predict mixture X)))
(for/list ([same (in-list (group-by values (map list species components)))])
  (append (first same) (list (length same))))
]

It also says how sure it is. These flowers have less than nine chances in ten of being
where it put them:

@examples[#:eval ev #:label #f
(for/list ([chances (in-list
                     (host-matrix->list* (gaussian-mixture-predict-proba mixture X)))]
           [flower (in-naturals)]
           #:when (< (apply max chances) 0.9))
  (list flower (apply max chances)))
]

A mixture is a density too. It is low for a flower like none of the others:

@examples[#:eval ev #:label #f
(gaussian-mixture-score-samples mixture
                                (list*->host-matrix '((5.8 2.7 4.1 1.0) (9 4 1 3))))
]

@section[#:tag "nearest-samples"]{Classes of the nearest samples}

A new wine is probably of the same cultivar as the wines most like it.
@racket[kneighbors-classifier-fit] keeps the wines and their cultivars, and the
five nearest vote on a new one:

@examples[#:eval ev #:label #f
(define by-neighbors (kneighbors-classifier-fit scaled-wines cultivars))
(define scaled-new-wine (standard-scaler-transform scaler new-wine))
(kneighbors-classifier-predict by-neighbors scaled-new-wine)
(kneighbors-classifier-predict-proba by-neighbors scaled-new-wine)
]

Without a new wine, the others vote on each fitted one. The share of right answers
helps to choose the number of neighbours, and shows again what scaling does:

@examples[#:eval ev #:label #f
(define (share-right X k)
  (define fitted (kneighbors-classifier-fit X cultivars #:n-neighbors k))
  (/ (count equal? (kneighbors-classifier-predict fitted) cultivars)
     (length cultivars)
     1.0))
(for/list ([k (in-list '(1 5 45 120))])
  (list k (share-right wines k) (share-right scaled-wines k)))
]

@racket[nearest-neighbors-fit] finds the neighbours themselves.

@section[#:tag "tree-rules"]{Rules from the wines}

A decision tree asks of a wine whether one measurement is at most a threshold, then
another, until it reaches a leaf. Each question looks at one column alone, so the
wines need no scaling. @racket[decision-tree-classifier-fit] grows three levels of
questions here:

@examples[#:eval ev #:label #f
(define rules (decision-tree-classifier-fit wines cultivars #:max-depth 3))
(decision-tree-classifier-predict rules new-wine)
(decision-tree-classifier-predict-proba rules new-wine)
]

The answers are the cultivars' shares of the fitted wines in the new wine's leaf.
A deeper tree sorts more of the fitted wines, and without @racket[#:max-depth] it
sorts them all, which says little about new ones:

@examples[#:eval ev #:label #f
(for/list ([depth (in-list '(1 2 3 #f))])
  (define fitted (decision-tree-classifier-fit wines cultivars #:max-depth depth))
  (list depth
        (decision-tree-classifier-result-n-leaves fitted)
        (/ (count equal? (decision-tree-classifier-predict fitted wines) cultivars)
           (length cultivars)
           1.0)))
]

@section[#:tag "forest-of-wines"]{A forest of wines}

One tree learns the wines it was fitted by heart. A forest grows many, each from its
own draw of the wines and with a few columns to choose from at each question, and
averages them. Fitted on every other wine, here are the shares of the others that a
tree, a random forest and extra trees get right:

@examples[#:eval ev #:label #f
(define (halve xs start)
  (for/list ([x (in-list xs)]
             [i (in-naturals start)]
             #:when (even? i))
    x))
(define wine-rows (host-matrix->list* wines))
(define (held-out fit predict)
  (define fitted (fit (list*->host-matrix (halve wine-rows 0)) (halve cultivars 0)))
  (define truth (halve cultivars 1))
  (define guesses (predict fitted (list*->host-matrix (halve wine-rows 1))))
  (/ (count equal? guesses truth) (length truth) 1.0))
(list (held-out decision-tree-classifier-fit decision-tree-classifier-predict)
      (held-out random-forest-classifier-fit random-forest-classifier-predict)
      (held-out extra-trees-classifier-fit extra-trees-classifier-predict))
]

Its shares for a wine are the means of its trees' shares. Every tree of a forest fitted
on all the wines puts the new wine in the first cultivar:

@examples[#:eval ev #:label #f
(random-forest-classifier-predict-proba (random-forest-classifier-fit wines cultivars)
                                        new-wine)
]

@section[#:tag "wines-by-their-averages"]{Wines by their averages}

@racket[gaussian-nb-fit] keeps only the mean and the variance of each column in each
cultivar. It takes the columns to be independent, which those of the wines are not, yet
it gets most of the held-out wines right:

@examples[#:eval ev #:label #f
(held-out gaussian-nb-fit gaussian-nb-predict)
(gaussian-nb-predict-proba (gaussian-nb-fit wines cultivars) new-wine)
]

@section[#:tag "density-of-samples"]{The density of samples}

A histogram depends on where its bars start. @racket[kernel-density-fit] puts a
small bump around every sample instead, and the density is their average. A small
bandwidth shows every gap between the measurements of petals, and a large one hides
the gap between setosa and the other species:

@examples[#:eval ev #:label #f
(define lengths (table->host-matrix iris #:columns '("petal-length")))
(define centimetres (range 0 8 0.05))
(define (density bandwidth)
  (define fitted (kernel-density-fit lengths #:bandwidth bandwidth))
  (define logs
    (kernel-density-score-samples fitted (list*->host-matrix (map list centimetres))))
  (map vector centimetres (map exp (host-vector->list logs))))
(plot (for/list ([bandwidth (in-list '(0.1 0.3 1.0))]
                 [color (in-naturals 1)])
        (lines (density bandwidth)
               #:color color
               #:label (format "bandwidth ~a" bandwidth)))
      #:x-label "petal length (cm)" #:y-label "density"
      #:legend-anchor 'top-right)
]

A good bandwidth gives a high likelihood to flowers that were not fitted. Here one
half of the flowers is fitted, and the other scored:

@examples[#:eval ev #:label #f
(define (every-other start)
  (list*->host-matrix
   (for/list ([row (in-list (host-matrix->list* lengths))]
              [i (in-naturals start)]
              #:when (even? i))
     row)))
(for/list ([bandwidth (in-list '(0.05 0.1 0.2 0.5 1.0))])
  (define fitted (kernel-density-fit (every-other 0) #:bandwidth bandwidth))
  (list bandwidth (kernel-density-score fitted (every-other 1))))
]

@section[#:tag "sharing-parameters"]{Sharing parameters}

@racket[kmeans-params] makes a set of parameters to give to several fits. A
keyword beside @racket[#:params] wins over the set:

@examples[#:eval ev #:label #f
(define careful (kmeans-params #:n-init 20 #:tol 0))
(for/list ([k (in-list '(2 3 4))])
  (kmeans-result-inertia (kmeans-fit X #:params careful #:n-clusters k)))
]

@section[#:tag "seeds"]{Seeds}

@racket[#:random-state] is 0 unless given, so a program gives the same result
each time it runs. Another seed gives other random choices:

@examples[#:eval ev #:label #f
(for/list ([seed (in-range 5)])
  (kmeans-result-inertia (kmeans-fit X #:n-clusters 3 #:random-state seed)))
]

@section[#:tag "threads"]{Threads}

A fit runs on up to @racket[(current-thread-count)] processors, and other Racket
threads keep running meanwhile. On macOS mlpack's own loops use one thread, and
Accelerate, macOS's BLAS, may use more. To run several fits at once, give each a Racket
thread and a share of the processors:

@examples[#:eval ev #:label #f
(define fits
  (parameterize ([current-thread-count 2])
    (for/list ([k (in-list '(2 3 4))])
      (thread #:keep 'results
              (lambda () (kmeans-fit X #:n-clusters k))))))
(map kmeans-result-inertia (map thread-wait fits))
]

A break that arrives during a fit is raised when the fit returns.

@(close-eval ev)
