#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label mlpack
                     plot
                     racket/base
                     racket/list))

@(define ev
   (make-mlpack-eval '(require datasets/core plot/pict racket/list)
                     '(define iris (load-dataset-table 'iris))))

@title[#:tag "density-of-samples"]{The density of samples}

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

@(close-eval ev)
