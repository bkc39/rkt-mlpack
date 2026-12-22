#lang racket/base

(require (only-in racket/file file->value)
         (only-in racket/list partition)
         (only-in racket/match match-lambda)
         rackunit
         (only-in "models/pin-adaboost.rkt" pin-fits pin-observe pins-path)
         (only-in "private/twin.rkt" test-twin))

(define pinned (file->value pins-path))

(define twin-data?
  (match-lambda
    [(list _ (list 'twin _) _ _) #t]
    [_ #f]))

(define-values (twin-fits own-fits) (partition twin-data? pin-fits))

(define (check-pinned fits)
  (for ([fit (in-list fits)])
    (with-check-info (['fit (car fit)])
                     (check-equal? (pin-observe fit) (cdr (assq (car fit) pinned))))))

(test-case "the pin holds every fit"
  (check-equal? (map car pinned) (map car pin-fits)))

(test-case "labels, probabilities and weights are those pinned before the vote moved"
  (check-pinned own-fits))

(test-twin "on the twin test's data, they are those pinned before the vote moved"
  (check-pinned twin-fits))
