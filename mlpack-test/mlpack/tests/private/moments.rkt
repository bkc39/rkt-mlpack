#lang racket/base

(require (only-in rackunit check-within)
         (only-in "laws.rkt" mean))

(provide check-standard-error
         covariance-of
         diagonal-of
         with-reg-covar)

(define (covariance-of rows)
  (define columns (apply map list rows))
  (define centred
    (for/list ([xs (in-list columns)])
      (define middle (mean xs))
      (map (lambda (x) (- x middle)) xs)))
  (for/list ([xs (in-list centred)])
    (for/list ([ys (in-list centred)])
      (mean (map * xs ys)))))

(define (diagonal-of matrix)
  (for/list ([(row i) (in-indexed matrix)])
    (list-ref row i)))

;; What a fit at the default reg-covar gives for this covariance.
(define (with-reg-covar matrix)
  (for/list ([(row i) (in-indexed matrix)])
    (for/list ([(v j) (in-indexed row)])
      (if (= i j)
          (+ v 1e-6)
          v))))

(define (check-standard-error got want deviation count)
  (check-within got want (* 5 (/ deviation (sqrt count)))))
