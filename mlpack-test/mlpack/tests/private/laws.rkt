#lang racket/base

(require (only-in mlpack/core
                  current-thread-count
                  exn:fail:mlpack?
                  flvector->host-matrix
                  list->host-vector)
         (only-in racket/file file->lines)
         (only-in racket/flonum for/flvector)
         (only-in racket/list take)
         (only-in racket/match match)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "twin.rkt" check-close))

(provide allocated
         check-all-refusals
         check-cheap-refusals
         check-refusals
         check-resident-growth
         check-threads-agree
         cycle
         floats
         huge
         huge-shown
         mean
         noise
         settled-memory-use
         wait-for)

(define (noise rows cols #:seed [seed 1])
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed seed)
    (flvector->host-matrix
     (for/flvector #:length (* rows cols) ([_ (in-range (* rows cols))]) (random))
     rows
     cols)))

(define (mean xs)
  (/ (apply + xs) (length xs)))

(define (floats . xs)
  (list->host-vector xs))

;; Printed whole, this would take 60,000 digits.
(define huge (- (expt 2 200000)))
(define huge-shown "#<exact number of more than 1024 bits>")

(define (cycle rows . classes)
  (for/list ([_ (in-range rows)]
             [class (in-cycle classes)])
    class))

(define (allocated thunk)
  (define before (current-memory-use 'cumulative))
  (thunk)
  (- (current-memory-use 'cumulative) before))

(define status "/proc/self/status")

(define (resident-memory)
  (and (file-exists? status)
       (for/or ([line (in-list (file->lines status))])
         (match (regexp-match #px"^VmRSS:\\s*([0-9]+) kB$" line)
           [(list _ kilobytes) (* 1024 (string->number kilobytes))]
           [_ #f]))))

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

(define (wait-for done?)
  (define deadline (+ (current-inexact-monotonic-milliseconds) 30000))
  (let wait ()
    (cond
      [(done?) #t]
      [(> (current-inexact-monotonic-milliseconds) deadline) #f]
      [else
       (collect-garbage)
       (sleep 0.001)
       (wait)])))

;; The collector's count cannot see what mlpack holds.
(define (check-resident-growth step #:bound bound #:warm-up warm-up #:count count)
  (when (resident-memory)
    (for ([_ (in-range warm-up)])
      (step))
    (settled-memory-use)
    (define base (resident-memory))
    (for ([_ (in-range count)])
      (step))
    (settled-memory-use)
    (check < (- (resident-memory) base) bound)))

(define (check-threads-agree fit #:check [check check-close] #:threads [counts '(1 2 3 4)])
  (define (fit-on threads)
    (parameterize ([current-thread-count threads])
      (fit)))
  (define side-by-side
    (for/list ([threads (in-list counts)])
      (thread #:keep 'results (lambda () (fit-on threads)))))
  (define alone (fit-on 1))
  (for ([result (in-list (map thread-wait side-by-side))])
    (check result alone)))

(define (refused message thunk)
  (check-exn (lambda (e) (and (exn:fail:mlpack? e) (equal? (exn-message e) message))) thunk message))

(define (refusal-of thunk)
  (with-handlers ([exn:fail:mlpack? exn-message]
                  [exn:fail? (lambda (e) (list 'not-mlpack (exn-message e)))])
    (thunk)
    'accepted))

;; One check over many (message . thunk) cases, which shows the first three that
;; differ.
(define (check-all-refusals cases)
  (define wrong
    (for*/list ([case (in-list cases)]
                [got (in-value (refusal-of (cdr case)))]
                #:unless (equal? got (car case)))
      (list (car case) got)))
  (check-equal? (take wrong (min 3 (length wrong))) '()))

(define-syntax-parse-rule (check-refusals [message:expr call:expr] ...)
  (begin
    (refused message (lambda () call)) ...))

(define-syntax-parse-rule (check-cheap-refusals [message:expr call:expr] ...)
  (check < (allocated (lambda () (check-refusals [message call] ...))) (* 1024 1024)))
