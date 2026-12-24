#lang racket/base

(require (only-in ffi/unsafe _pointer malloc ptr-ref ptr-set! register-finalizer void/reference-sink)
         (only-in "native.rkt" call-native))

(provide call-with-native-model
         fit-native-model
         native-model-pointer
         search-tree-bytes)

(struct native-model (cell))

(define (native-model-pointer model)
  (ptr-ref (native-model-cell model) _pointer))

;; The finalizer is there before the fit, so that killing the caller leaks nothing.
;; The phantom bytes tell the collector how much memory a dropped model holds.
(define (fit-native-model who free bytes fit #:bytes-after [bytes-after #f] #:refuse [refuse #f])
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
                   (void/reference-sink model)))
               #:refuse refuse)
  (when bytes-after
    (set-phantom-bytes! size (bytes-after)))
  model)

;; `prepare` runs after the fit and returns the result and the model's last use,
;; (lambda (call pointer) status). The worker that runs it holds the model, and no
;; break or kill of the caller reaches it, until it has emptied the cell and freed.
(define (call-with-native-model who free fit prepare)
  (define model (fit-native-model who free 0 fit))
  (define-values (result use) (prepare))
  (call-native who
               (lambda (call)
                 (define cell (native-model-cell model))
                 (dynamic-wind void
                               (lambda () (use call (ptr-ref cell _pointer)))
                               (lambda ()
                                 (define pointer (ptr-ref cell _pointer))
                                 (ptr-set! cell _pointer #f)
                                 (free pointer)
                                 (void/reference-sink model)))))
  result)

;; The rows and their order, and a box per column for every seven rows or so.
(define (search-tree-bytes rows cols)
  (* 16 rows (+ cols 3)))
