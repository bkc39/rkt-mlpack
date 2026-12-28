#lang racket/base

(require (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-vector-length
                  host-vector-ref)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/scalars check-count)
         (only-in racket/match match)
         (only-in "categorical-hmm.rkt" categorical-hmm-model categorical-hmm-result?)
         (only-in "gaussian-hmm.rkt" gaussian-hmm-model gaussian-hmm-result?)
         (only-in "gmm-hmm.rkt" gmm-hmm-model gmm-hmm-result?)
         (only-in "hmm-model.rkt" ask-model check-asked model-startprob rows-of sample-model))

(provide hmm-decode
         hmm-predict
         hmm-predict-proba
         hmm-result?
         hmm-sample
         hmm-score)

(define (hmm-result? v)
  (or (gaussian-hmm-result? v) (gmm-hmm-result? v) (categorical-hmm-result? v)))

(define (checked-model who result)
  (match result
    [(? gaussian-hmm-result?) (gaussian-hmm-model result)]
    [(? gmm-hmm-result?) (gmm-hmm-model result)]
    [(? categorical-hmm-result?) (categorical-hmm-model result)]
    [_ (raise-mlpack who "result: expected a hidden Markov model, got ~e" result)]))

(define (asked-model who result X lengths)
  (define m (checked-model who result))
  (check-asked who m X lengths)
  m)

(define/who (hmm-predict who result X #:lengths [lengths #f])
  (define m (asked-model who result X lengths))
  (define path (blank-vector (rows-of X) 'int64))
  (ask-model who m X lengths #:path path)
  path)

(define/who (hmm-predict-proba who result X #:lengths [lengths #f])
  (define m (asked-model who result X lengths))
  (define probabilities (blank-matrix (rows-of X) (host-vector-length (model-startprob m))))
  (ask-model who m X lengths #:probabilities probabilities)
  probabilities)

(define/who (hmm-decode who result X #:lengths [lengths #f])
  (define m (asked-model who result X lengths))
  (define path (blank-vector (rows-of X) 'int64))
  (define log-probability (blank-vector 1 'float64))
  (ask-model who m X lengths #:path path #:log-probability log-probability)
  (values (host-vector-ref log-probability 0) path))

(define/who (hmm-score who result X #:lengths [lengths #f])
  (define m (asked-model who result X lengths))
  (define log-likelihood (blank-vector 1 'float64))
  (ask-model who m X lengths #:log-likelihood log-likelihood)
  (host-vector-ref log-likelihood 0))

(define/who (hmm-sample who result [n-samples 1] #:random-state [random-state 0])
  (define m (checked-model who result))
  (check-count who 'n-samples n-samples)
  (check-count who 'random-state random-state #:least 0)
  (sample-model who m n-samples random-state))
