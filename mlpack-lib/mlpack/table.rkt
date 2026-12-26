#lang racket/base

(require (only-in datasets/core
                  dataset-table-column
                  dataset-table-names
                  dataset-table-row-count
                  dataset-table?)
         (only-in ffi/unsafe _double ptr-set!)
         (only-in racket/list check-duplicates)
         (only-in "core/private/array.rkt" blank-matrix float-of host-matrix-memory)
         (only-in "core/private/bounded-format.rkt" written)
         (only-in "core/private/define-who.rkt" define/who)
         (only-in "core/private/exn.rkt" raise-mlpack))

(provide table->host-matrix)

(define (check-names who names available)
  (unless (and (pair? names) (list? names) (andmap string? names))
    (raise-mlpack who "columns: expected #f or a list of at least one column name, got ~e" names))
  (define repeated (check-duplicates names))
  (when repeated
    (raise-mlpack who "columns: expected distinct names, got ~a twice" (written repeated)))
  (for ([name (in-list names)])
    (unless (member name available)
      (raise-mlpack who
                    "columns: expected names from ~a, got ~a"
                    (written available)
                    (written name)))))

(define/who (table->host-matrix who table #:columns [columns #f])
  (unless (dataset-table? table)
    (raise-mlpack who "table: expected a dataset-table, got ~e" table))
  (define available (dataset-table-names table))
  (define rows (dataset-table-row-count table))
  (when (zero? rows)
    (raise-mlpack who "table: expected at least one row, got 0"))
  (define names (or columns available))
  (check-names who names available)
  (define cols (length names))
  (define m (blank-matrix rows cols))
  (for ([name (in-list names)]
        [j (in-naturals)])
    (for ([x (in-vector (dataset-table-column table name))]
          [i (in-naturals)])
      (define (place)
        (format " at row ~a, column ~a" i (written name)))
      (ptr-set! (host-matrix-memory m) _double (+ (* i cols) j) (float-of who x place))))
  m)
