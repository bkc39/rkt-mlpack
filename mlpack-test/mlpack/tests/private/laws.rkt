#lang racket/base

(require (only-in mlpack/core current-thread-count exn:fail:mlpack? flvector->host-matrix)
         (only-in racket/flonum for/flvector)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "twin.rkt" check-close))

(provide check-refusals
         check-threads-agree
         noise
         settled-memory-use)

(define (noise rows cols #:seed [seed 1])
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed seed)
    (flvector->host-matrix
     (for/flvector #:length (* rows cols) ([_ (in-range (* rows cols))]) (random))
     rows
     cols)))

;; Dropped models give their bytes back only once their finalizers have run, after a
;; collection, so collect until the use stops moving.
(define (settled-memory-use)
  (let loop ([before (current-memory-use)]
             [tries 0])
    (collect-garbage)
    (sleep 0.05)
    (collect-garbage)
    (define now (current-memory-use))
    (if (or (< (abs (- now before)) 1000000) (>= tries 100))
        now
        (loop now (add1 tries)))))

(define (check-threads-agree fit)
  (define (fit-on threads)
    (parameterize ([current-thread-count threads])
      (fit)))
  (define side-by-side
    (for/list ([threads (in-list '(1 2 3 4))])
      (thread #:keep 'results (lambda () (fit-on threads)))))
  (define alone (fit-on 1))
  (for ([result (in-list (map thread-wait side-by-side))])
    (check-close result alone)))

(define (refused message thunk)
  (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message))) thunk message))

(define-syntax-parse-rule (check-refusals [message:expr call:expr] ...)
  (begin
    (refused message (lambda () call)) ...))
