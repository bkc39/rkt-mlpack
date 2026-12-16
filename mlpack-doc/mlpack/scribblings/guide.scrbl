#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label datasets/core
                     mlpack
                     plot
                     racket/base
                     racket/list))

@title[#:tag "guide" #:style 'toc]{Guide}

@local-table-of-contents[]

@(define ev (make-mlpack-eval '(require datasets/core plot/pict racket/list)))

@section[#:tag "first-clustering"]{A first clustering}

The iris data (R. A. Fisher, 1936, from the UCI Machine Learning Repository,
@hyperlink["https://doi.org/10.24432/C56C76"]{doi:10.24432/C56C76}, under
CC BY 4.0) measures 150 flowers of three species, 50 each, in four columns.
@racketmodname[datasets/core], from the @tt{datasets-core} package, has it:

@racketblock[
(require datasets/core mlpack plot/pict racket/list)
]

Every algorithm takes a @tech{host matrix} with one sample per row:

@examples[#:eval ev #:label #f
(define iris (load-dataset-table 'iris))
(define (column name)
  (vector->list (dataset-table-column iris name)))
(define measurements
  (map column '("sepal-length" "sepal-width" "petal-length" "petal-width")))
(define X (list*->host-matrix (apply map list measurements)))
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
(define species (column "species"))
(for/list ([same (in-list (group-by values (map list species labels)))])
  (append (first same) (list (length same))))
]

Setosa is a cluster of its own. The other two species overlap, and 16 of their
flowers are in the other's cluster:

@examples[#:eval ev #:label #f
(define petals (map vector (third measurements) (fourth measurements)))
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

A fit runs on up to @racket[(current-thread-count)] processors, or on one on
macOS, and other Racket threads keep running meanwhile. To run several fits at once, give each a Racket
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
