#lang racket/base

(require (only-in mlpack/core/private/array host-matrix-cols host-matrix-rows)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels encode-labels labels-classes labels-codes shares->labels)
         (only-in mlpack/core/private/scalars check-matrix check-result)
         (only-in "averages.rkt" fit-averages neighbor-averages))

(provide kneighbors-classifier-fit
         kneighbors-classifier-params
         kneighbors-classifier-predict
         kneighbors-classifier-predict-proba
         kneighbors-classifier-result-classes
         kneighbors-classifier-result-n-features-in
         kneighbors-classifier-result-n-samples-fit
         kneighbors-classifier-result?)

(struct kneighbors-classifier-result (votes labels n-samples-fit n-features-in))

(define-hyperparameters kneighbors-classifier-params
  [n-neighbors 5]
  [weights 'uniform]
  [metric 'euclidean])

(define/who (kneighbors-classifier-fit who X y #:hyperparameters kneighbors-classifier-params)
  (check-matrix who 'X X)
  (define labels (encode-labels who y (host-matrix-rows X)))
  (define terms
    (for/vector ([code (in-vector (labels-codes labels))])
      (list (cons code 1.0))))
  (define width (length (labels-classes labels)))
  (kneighbors-classifier-result (fit-averages who X terms width n-neighbors weights metric)
                                labels
                                (host-matrix-rows X)
                                (host-matrix-cols X)))

(define/who (kneighbors-classifier-result-classes who result)
  (check-result who 'kneighbors-classifier-result kneighbors-classifier-result? result)
  (labels-classes (kneighbors-classifier-result-labels result)))

(define (proportions who result X)
  (check-result who 'kneighbors-classifier-result kneighbors-classifier-result? result)
  (neighbor-averages who (kneighbors-classifier-result-votes result) X))

(define/who (kneighbors-classifier-predict-proba who result [X #f]) (proportions who result X))

(define/who (kneighbors-classifier-predict who result [X #f])
  (define votes (proportions who result X))
  (shares->labels (kneighbors-classifier-result-labels result) votes))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in mlpack/core/private/exn raise-mlpack)
           (only-in mlpack/core/private/labels labels-codec)
           (only-in "averages.rkt" averages-codec))
  (define (kneighbors-classifier-problem _votes _labels _n-samples-fit _n-features-in)
    (raise-mlpack 'kneighbors-classifier-result "unimplemented"))
  (define-model-kind kneighbors-classifier-kind
                     kneighbors-classifier-result
                     #:problem kneighbors-classifier-problem
                     [votes (codec averages-codec)]
                     [labels (codec labels-codec)]
                     [n-samples-fit count]
                     [n-features-in count]))
