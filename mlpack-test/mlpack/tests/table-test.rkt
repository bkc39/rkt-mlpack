#lang racket/base

(require (only-in datasets/core
                  dataset-table
                  dataset-table-column
                  dataset-table-names
                  load-dataset-table)
         mlpack/core
         mlpack/table
         rackunit
         (only-in "private/laws.rkt" check-refusals))

(define iris (load-dataset-table 'iris))
(define anscombe (load-dataset-table 'anscombe))
(define airquality (load-dataset-table 'airquality))

(define (rows-of table names)
  (apply map
         (lambda xs (map real->double-flonum xs))
         (for/list ([name (in-list names)])
           (vector->list (dataset-table-column table name)))))

(test-case "the matrix has the named columns in the order given"
  (define names '("petal-width" "sepal-length"))
  (define m (table->host-matrix iris #:columns names))
  (check-equal? (host-matrix-dtype m) 'float64)
  (check-equal? (list (host-matrix-rows m) (host-matrix-cols m)) '(150 2))
  (check-equal? (host-matrix->list* m) (rows-of iris names)))

(test-case "without names the matrix has every column in the table's order"
  (check-equal? (host-matrix->list* (table->host-matrix anscombe))
                (rows-of anscombe (dataset-table-names anscombe))))

(test-case "a table or a column that cannot be a matrix is refused"
  (check-refusals
   ["table->host-matrix: table: expected a dataset-table, got '((1 2))" (table->host-matrix '((1 2)))]
   ["table->host-matrix: table: expected at least one row, got 0"
    (table->host-matrix (dataset-table '("x") '(#()) #:info (hash "name" "empty")))]
   ["table->host-matrix: columns: expected #f or a list of at least one column name, got '()"
    (table->host-matrix iris #:columns '())]
   ["table->host-matrix: columns: expected #f or a list of at least one column name, got \"x1\""
    (table->host-matrix anscombe #:columns "x1")]
   ["table->host-matrix: columns: expected distinct names, got \"x1\" twice"
    (table->host-matrix anscombe #:columns '("x1" "y1" "x1"))]
   [(string-append "table->host-matrix: columns: expected names from "
                   "(\"ozone\" \"solar-r\" \"wind\" \"temp\" \"month\" \"day\"), got \"Wind\"")
    (table->host-matrix airquality #:columns '("temp" "Wind"))]
   [(string-append "table->host-matrix: expected a real number at row 4, column \"ozone\", "
                   "got #<missing-value>")
    (table->host-matrix airquality)]
   [(string-append "table->host-matrix: expected a real number at row 0, column \"species\", "
                   "got \"Iris-setosa\"")
    (table->host-matrix iris)]))
