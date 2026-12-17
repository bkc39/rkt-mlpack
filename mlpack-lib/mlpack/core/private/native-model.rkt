#lang racket/base

(require (only-in ffi/unsafe _pointer malloc ptr-ref ptr-set! register-finalizer void/reference-sink)
         (only-in "native.rkt" call-native))

(provide fit-native-model
         native-model-pointer
         search-tree-bytes)

(struct native-model (cell))

(define (native-model-pointer model)
  (ptr-ref (native-model-cell model) _pointer))

;; The finalizer is there before the fit, so that killing the caller leaks nothing.
;; The phantom bytes tell the collector how much memory a dropped model holds.
(define (fit-native-model who free bytes fit)
  (define cell (malloc _pointer 'atomic-interior))
  (ptr-set! cell _pointer #f)
  (define model (native-model cell))
  (define size (make-phantom-bytes bytes))
  (register-finalizer model
                      (lambda (dropped)
                        (free (native-model-pointer dropped))
                        (void/reference-sink size)))
  (call-native who
               (lambda (call)
                 (begin0 (fit call cell)
                   (void/reference-sink model))))
  model)

;; The rows and their order, and a box per column for every seven rows or so.
(define (search-tree-bytes rows cols)
  (* 16 rows (+ cols 3)))
