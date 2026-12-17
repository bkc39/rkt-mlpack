#lang racket/base

(require (only-in racket/math pi))

(provide log-kernel-integral)

;; V(n) = V(n - 2) 2π / n
(define (log-ball-volume n)
  (for/fold ([total (if (odd? n)
                        (log 2.0)
                        0.0)])
            ([k (in-range (if (odd? n) 3 2) (add1 n) 2)])
    (+ total (log (/ (* 2 pi) k)))))

(define (log-factorial n)
  (for/fold ([total 0.0]) ([k (in-range 2 (add1 n))])
    (+ total (log k))))

(define (log-kernel-integral kernel n)
  (case kernel
    [(gaussian) (* 0.5 n (log (* 2 pi)))]
    [(tophat) (log-ball-volume n)]
    [(epanechnikov) (+ (log-ball-volume n) (log (/ 2.0 (+ n 2))))]
    [(exponential) (+ (log-ball-volume n) (log-factorial n))]
    [(linear) (- (log-ball-volume n) (log (add1 n)))]))
