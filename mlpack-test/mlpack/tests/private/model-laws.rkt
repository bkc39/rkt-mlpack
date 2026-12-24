#lang racket/base

(require (only-in ffi/unsafe void/reference-sink)
         (only-in mlpack/model bytes->model model->bytes)
         rackunit
         (only-in "laws.rkt" allocated check-refusals settled-memory-use))

(provide bars
         check-collector-settles
         check-reloaded
         reloaded
         test-refused-by-length)

(define (reloaded m)
  (bytes->model (model->bytes m)))

(define (check-reloaded observe fitted [message ""])
  (define once (reloaded fitted))
  (check-equal? (observe once) (observe fitted) message)
  (check-equal? (observe (reloaded once)) (observe fitted) message))

(define (check-collector-settles b least observe want)
  (bytes->model b)
  (define base (settled-memory-use))
  (for ([_ (in-range 20)])
    (bytes->model b))
  (check-within (- (settled-memory-use) base) 0 1000000)
  (define held (bytes->model b))
  (check >= (- (settled-memory-use) base) least)
  (check-equal? (observe held) want)
  (check-within (- (settled-memory-use) base) 0 1000000)
  (void/reference-sink b))

(define bars (make-string 400000 #\|))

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
                            (check-refusals [message (bytes->model b)]))))
             (* 16 (bytes-length b))))))
