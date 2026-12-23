#lang racket/base

(require (only-in mlpack/core current-thread-count exn:fail:mlpack? flvector->host-matrix)
         (only-in mlpack/model bytes->model model->bytes)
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
         check-collector-settles
         check-refusals
         check-reloaded
         check-resident-growth
         check-threads-agree
         noise
         reloaded
         settled-memory-use
         test-refused-by-length)

(define (noise rows cols #:seed [seed 1])
  (define generator (make-pseudo-random-generator))
  (parameterize ([current-pseudo-random-generator generator])
    (random-seed seed)
    (flvector->host-matrix
     (for/flvector #:length (* rows cols) ([_ (in-range (* rows cols))]) (random))
     rows
     cols)))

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

(define (check-collector-settles b least observe want)
  (bytes->model b)
  (define base (settled-memory-use))
  (for ([_ (in-range 20)])
    (bytes->model b))
  (check-within (- (settled-memory-use) base) 0 1000000)
  (define held (bytes->model b))
  (check >= (- (settled-memory-use) base) least)
  (check-equal? (observe held) want)
  (check-within (- (settled-memory-use) base) 0 1000000))

;; The collector's count cannot see what mlpack holds.
(define (check-resident-growth round)
  (when (resident-memory)
    (for ([_ (in-range 10)])
      (round))
    (settled-memory-use)
    (define base (resident-memory))
    (for ([_ (in-range 100)])
      (round))
    (settled-memory-use)
    (check < (- (resident-memory) base) (* 48 1024 1024))))

(define (reloaded m)
  (bytes->model (model->bytes m)))

(define (check-reloaded observe fitted [message ""])
  (define once (reloaded fitted))
  (check-equal? (observe once) (observe fitted) message)
  (check-equal? (observe (reloaded once)) (observe fitted) message))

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

(define (test-refused-by-length key message b)
  (test-case (format "a ~a of 400,000 bars is refused by its length" key)
    (check-refusals [message (bytes->model b)]))
  (for ([width (in-list '(256 1000000))])
    (test-case (format
                "a ~a of 400,000 bars costs at most 16 times the file's size to refuse, with errors printed to ~a characters"
                key
                width)
      (check <
             (allocated (lambda ()
                          (parameterize ([error-print-width width])
                            (check-exn exn:fail:mlpack? (lambda () (bytes->model b))))))
             (* 16 (bytes-length b))))))
