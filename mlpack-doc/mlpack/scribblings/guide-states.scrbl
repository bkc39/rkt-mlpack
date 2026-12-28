#lang scribble/manual
@(require scribble/example
          "evaluator.rkt"
          (for-label datasets/core
                     mlpack
                     racket/base
                     racket/list))

@(define ev (make-mlpack-eval '(require datasets/core racket/list)))

@title[#:tag "states-behind-a-sequence"]{States behind a sequence}

Rows that come in the order of time can say more than the same rows shuffled. The Old Faithful
geyser has short and long eruptions, in minutes, and the data has them in the order they came:

@examples[#:eval ev #:label #f
(define minutes
  (table->host-matrix (load-dataset-table 'faithful) #:columns '("eruptions")))
(define geyser (gaussian-hmm-fit minutes #:n-components 2))
(host-matrix->list* (gaussian-hmm-result-means geyser))
(host-matrix->list* (gaussian-hmm-result-transmat geyser))
]

Each state is a kind of eruption, and a row of the second matrix says what follows it. After a
short eruption almost always comes a long one. After a long one either is about as likely.

The model uses the neighbours of an eruption to judge it. These are the ones it is least sure
of, all of about three minutes:

@examples[#:eval ev #:label #f
(for/list ([chances (in-list (host-matrix->list* (hmm-predict-proba geyser minutes)))]
           [row (in-naturals)]
           #:do [(define sure (apply max chances))]
           #:when (< sure 0.9))
  (list row (host-matrix-ref minutes row 0) sure))
]

How many states? More of them fit the rows they were given better, so score the model on
others. Here it learns from the first 200:

@examples[#:eval ev #:label #f
(define-values (early late)
  (split-at (host-matrix->list* minutes) 200))
(for/list ([states (in-range 1 6)])
  (define fitted
    (gaussian-hmm-fit (list*->host-matrix early) #:n-components states #:n-iter 200))
  (list states (hmm-score fitted (list*->host-matrix late))))
]

Up to four states help, and a fifth does harm. Whether four beat three depends on the seed
here, so try several.

@(close-eval ev)
