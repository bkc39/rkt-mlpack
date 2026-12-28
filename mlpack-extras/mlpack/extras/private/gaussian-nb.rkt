#lang racket/base

(require (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack))

(provide gaussian-nb-partial-fit)

(define/who (gaussian-nb-partial-fit who
                                     _result
                                     _X
                                     _y
                                     #:sample-weight [_sample-weight #f]
                                     #:priors [_priors #f]
                                     #:var-smoothing [_var-smoothing #f])
  (raise-mlpack who "not implemented"))
