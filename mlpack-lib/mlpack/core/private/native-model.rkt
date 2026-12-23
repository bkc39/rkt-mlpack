#lang racket/base

(require (only-in ffi/unsafe _pointer malloc ptr-ref ptr-set! register-finalizer void/reference-sink)
         (only-in "array.rkt" blank-matrix host-matrix-cols host-matrix-memory host-matrix-rows)
         (only-in "native.rkt" call-native)
         (only-in "saved.rkt" codec-read codec-write float64-matrix-codec raise-problem))

(provide call-with-native-model
         fit-native-model
         native-model-pointer
         read-tree-rows
         search-tree-bytes
         tree-shape-problem
         write-tree-rows)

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

;; `entry` writes the rows of the tree in the order the fit was given them.
(define (write-tree-rows who entry model rows cols out)
  (define x (blank-matrix rows cols))
  (call-native who
               (lambda (call)
                 (entry call (native-model-pointer model) rows cols (host-matrix-memory x))))
  ((codec-write float64-matrix-codec) who x out))

;; Rebuilds the tree from the rows read, by (rebuild call memory rows cols cell), and
;; returns the model and the rows' shape.
(define (read-tree-rows who free rebuild in)
  (define x ((codec-read float64-matrix-codec) who in))
  (define rows (host-matrix-rows x))
  (define cols (host-matrix-cols x))
  (unless (and (positive? rows) (positive? cols))
    (raise-problem who "rows: expected at least 1 row and 1 column, got ~a by ~a" rows cols))
  (values (fit-native-model who
                            free
                            (search-tree-bytes rows cols)
                            (lambda (call cell) (rebuild call (host-matrix-memory x) rows cols cell))
                            #:refuse (lambda (message) (raise-problem who "~a" message)))
          rows
          cols))

(define (tree-shape-problem rows cols n-samples-fit n-features-in)
  (cond
    [(not (= n-samples-fit rows))
     (format "n-samples-fit: expected the tree's ~a rows, got ~a" rows n-samples-fit)]
    [(not (= n-features-in cols))
     (format "n-features-in: expected the tree's ~a columns, got ~a" cols n-features-in)]
    [else #f]))
