#lang racket/base

(require (only-in racket/match match match-define)
         (only-in "array.rkt" blank-matrix host-matrix-cols host-matrix-memory host-matrix-rows)
         (only-in "bounded-format.rkt" bounded-format)
         (only-in "native-model.rkt" fit-native-model native-model-pointer)
         (only-in "native.rkt" call-native)
         (only-in "saved.rkt"
                  codec
                  codec-read
                  codec-write
                  float64-matrix-codec
                  raise-expected
                  raise-problem))

(provide fit-rows-tree
         read-rows-tree
         rows-tree-codec
         rows-tree-cols
         rows-tree-model
         rows-tree-rows
         tree-shape-problem
         write-rows-tree)

(struct rows-tree (model rows cols))

;; The rows and their order, and a box per column for every seven rows or so.
(define (rows-tree-bytes rows cols)
  (* 16 rows (+ cols 3)))

(define (fit-rows-tree who free fit X #:refuse [refuse #f])
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (rows-tree (fit-native-model who
                               free
                               (rows-tree-bytes rows cols)
                               (lambda (call cell) (fit call (host-matrix-memory X) rows cols cell))
                               #:refuse refuse)
             rows
             cols))

(define (write-rows-tree who entry tree out)
  (match-define (rows-tree model rows cols) tree)
  (define x (blank-matrix rows cols))
  (call-native who
               (lambda (call)
                 (entry call (native-model-pointer model) rows cols (host-matrix-memory x))))
  ((codec-write float64-matrix-codec) who x out))

(define (read-rows-tree who free rebuild in)
  (define x ((codec-read float64-matrix-codec) who in))
  (define rows (host-matrix-rows x))
  (define cols (host-matrix-cols x))
  (unless (and (positive? rows) (positive? cols))
    (raise-problem who "rows: expected at least 1 row and 1 column, got ~a by ~a" rows cols))
  (fit-rows-tree who free rebuild x #:refuse (lambda (message) (raise-problem who "~a" message))))

(define (tree-shape-problem tree n-samples-fit n-features-in)
  (match tree
    [(rows-tree _ rows cols)
     (cond
       [(not (eqv? n-samples-fit rows))
        (bounded-format "n-samples-fit: expected the tree's ~a rows, got ~e" rows n-samples-fit)]
       [(not (eqv? n-features-in cols))
        (bounded-format "n-features-in: expected the tree's ~a columns, got ~e" cols n-features-in)]
       [else #f])]
    [_ (bounded-format "tree: expected a tree of rows, got ~e" tree)]))

(define (rows-tree-codec expected least free rows-entry rebuild)
  (codec expected
         least
         (lambda (who where v)
           (unless (rows-tree? v)
             (raise-expected who where expected v)))
         (lambda (who tree out) (write-rows-tree who rows-entry tree out))
         (lambda (who in) (read-rows-tree who free rebuild in))))
