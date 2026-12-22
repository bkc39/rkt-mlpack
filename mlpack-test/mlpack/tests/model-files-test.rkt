#lang racket/base

(require (for-syntax racket/base)
         mlpack
         (only-in racket/file file->bytes file->value)
         (only-in racket/match match)
         (only-in racket/runtime-path define-runtime-path)
         rackunit
         (only-in "private/model-probes.rkt" probe-name probe-observe probes)
         (only-in "private/twin.rkt" check-close))

(define-runtime-path v1 "models/v1")

(define (file-of p extension)
  (build-path v1 (string-append (probe-name p) extension)))

(test-case "there is a committed file and its observations for every kind"
  (check-equal? (sort (map path->string (directory-list v1)) string<?)
                (sort (for*/list ([p (in-list probes)]
                                  [extension (in-list '(".model" ".rktd"))])
                        (string-append (probe-name p) extension))
                      string<?)))

(define (as-list v)
  (if (list? v)
      v
      (list v)))

(test-case "every committed file loads and observes as when it was written"
  (for ([p (in-list probes)])
    (define pinned (hash-ref (file->value (file-of p ".rktd")) 'probe))
    (define got ((probe-observe p) (load-model (file-of p ".model"))))
    (check-equal? (map car got) (map car pinned) (probe-name p))
    (for ([entry (in-list got)]
          [want (in-list pinned)])
      (match entry
        [(list name 'exact v) (check-equal? v (caddr want) (format "~a ~a" (probe-name p) name))]
        [(list _ 'close v) (check-close (as-list v) (as-list (caddr want)) 1e-12)]))))

(test-case "every committed file saves again to its own bytes"
  (for ([p (in-list probes)])
    (define saved (file->bytes (file-of p ".model")))
    (define again (model->bytes (load-model (file-of p ".model"))))
    (define version (hash-ref (file->value (file-of p ".rktd")) 'mlpack))
    (define from (+ 42 8 (string-length (probe-name p)) 6))
    (if (equal? version mlpack-version)
        (check-equal? again saved (probe-name p))
        (check-equal? (subbytes again from) (subbytes saved from) (probe-name p)))))
