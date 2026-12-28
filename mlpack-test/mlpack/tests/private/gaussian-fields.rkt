#lang racket/base

(require (only-in mlpack/core list*->host-matrix)
         (only-in mlpack/core/private/array blank-matrix)
         (only-in racket/match match-lambda))

(provide both-types
         column
         covariances->host
         line-spreads
         matrix
         unit
         unit-spreads)

(define both-types '(full diag))

;; The covariances of two components or states on a line, for each of both-types.
(define unit-spreads '((((1)) ((1))) ((1) (1))))

(define (line-spreads covariance-type variances)
  (for/list ([variance (in-list variances)])
    (case covariance-type
      [(diag) (list variance)]
      [else (list (list variance))])))

(define unit '((1.0 0.0) (0.0 1.0)))

(define (column . values)
  (list*->host-matrix (map list values)))

;; list*->host-matrix refuses rows without a column.
(define matrix
  (match-lambda
    [(and rows (cons '() _)) (blank-matrix (length rows) 0)]
    [rows (list*->host-matrix rows)]))

(define covariances->host
  (match-lambda
    [(cons 'full matrices) (map list*->host-matrix matrices)]
    [(cons 'diag rows) (list*->host-matrix rows)]))
