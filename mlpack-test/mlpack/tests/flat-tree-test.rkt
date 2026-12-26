#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/array
                  blank-vector
                  host-vector->float64
                  matrix-prefix
                  vector->column
                  vector-prefix)
         (only-in mlpack/tree/private/flat-tree copying-trees flat-tree flat-tree? tree-values)
         (only-in mlpack/tree/private/flat-tree-problem pre-order?)
         (only-in racket/list cartesian-product make-list range)
         (only-in racket/match match-define)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/laws.rkt"
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  floats
                  huge
                  huge-shown))

;; Each node splits at 0.5, if it does, and its value is its number.
(define (by-hand #:n-features [n-features 1]
                 #:width [width 1]
                 #:starts [starts '(0 3)]
                 #:feature [feature '(0 -2 -2)]
                 #:left [left '(1 -1 -1)]
                 #:right [right '(2 -1 -1)])
  (define n (length feature))
  (define (ints xs)
    (list->host-vector xs #:dtype 'int64))
  (define (each x)
    (apply floats (make-list n x)))
  (flat-tree n-features
             width
             (ints starts)
             (ints feature)
             (ints left)
             (ints right)
             (ints (make-list n 1))
             (each 0.5)
             (each 1.0)
             (each 0.0)
             (vector->column (list->host-vector (range n) #:dtype 'float64))))

(define X (list*->host-matrix '((0) (1) (2))))

(test-case "a tree made by hand whose arrays agree predicts"
  (check-equal? (host-matrix->list* (tree-values 'by-hand (by-hand) X)) '((1.0) (2.0) (2.0))))

(test-case "a tree that is not from a file may have any number of features"
  (check-pred flat-tree? (by-hand #:n-features (add1 (expt 2 24)))))

(define-syntax-parse-rule (refusals [message:expr argument ...] ...)
  (list (cons (string-append "flat-tree: " message) (lambda () (by-hand argument ...))) ...))

(define not-a-tree "tree 0 is not a binary tree in pre-order")

(test-case "a tree made by hand with a child past the end is refused where it is made"
  (check-all-refusals
   (refusals [not-a-tree #:right '(3 -1 -1)]
             [not-a-tree #:right '(1000000000 -1 -1)]
             [not-a-tree #:left '(1000000000 -1 -1)]
             [not-a-tree #:starts '(0 2) #:feature '(0 -2) #:left '(1 -1) #:right '(2 -1)])))

(test-case "a tree made by hand whose arrays disagree is refused where it is made"
  (check-all-refusals (refusals [not-a-tree #:right '(0 -1 -1)]
                                [not-a-tree #:left '(1 -2 -1)]
                                ["tree 0 splits on feature 1 of 1" #:feature '(1 -2 -2)]
                                ["tree 0 splits on feature -1 of 1" #:feature '(-1 -2 -2)]
                                ["0 features" #:n-features 0]
                                ["1.5 features" #:n-features 1.5]
                                ["1.0 features" #:n-features 1.0]
                                ["0 outputs" #:width 0]
                                ["1.0 outputs" #:width 1.0]
                                ["the arrays have different lengths" #:width 2])))

(define bad-offsets "the tree offsets are not valid")

(test-case "a tree made by hand whose offsets leave its arrays, or hold no tree, is refused where it is made"
  (check-all-refusals (refusals [bad-offsets #:starts '(0 4)]
                                [bad-offsets #:starts '(0 2)]
                                [bad-offsets #:starts '(1 3)]
                                [bad-offsets #:starts '(-1 3)]
                                [bad-offsets #:starts '(0 3 3)]
                                [bad-offsets #:starts '()]
                                [bad-offsets #:starts '(0) #:feature '() #:left '() #:right '()])))

(define (after-a-leaf #:feature [feature '(0 -2 -2)] #:right [right '(2 -1 -1)])
  (by-hand #:starts '(0 1 4)
           #:feature (cons -2 feature)
           #:left '(-1 1 -1 -1)
           #:right (cons -1 right)))

(test-case "every tree made by hand is checked, not the first alone"
  (check-pred flat-tree? (after-a-leaf))
  (check-refusals ["flat-tree: tree 1 is not a binary tree in pre-order"
                   (after-a-leaf #:right '(3 -1 -1))]
                  ["flat-tree: tree 1 splits on feature 1 of 1" (after-a-leaf #:feature '(1 -2 -2))]))

(test-case "a fit whose copy of the trees is faulty is refused in the tree's name"
  (define-values (make-tree _copy) (copying-trees 3 1 1 1))
  (check-refusals ["flat-tree: the tree offsets are not valid" (make-tree)]))

(define (reader column)
  (lambda (node) (vector-ref column node)))

(define (vectors size elements)
  (map list->vector (apply cartesian-product (make-list size elements))))

(define pre-ordered
  '((1 (#(-2) #(-1) #(-1))) (2)
                            (3 (#(-2 -2 -2) #(1 -1 -1) #(2 -1 -1))
                               (#(0 -2 -2) #(1 -1 -1) #(2 -1 -1)))))

(test-case "of all arrays of 1 to 3 nodes, those in pre-order pass, and none has a node outside it read"
  (for ([row (in-list pre-ordered)])
    (match-define (cons size expected) row)
    (define children (vectors size (range -2 (+ size 2))))
    (define passed
      (for*/list ([feature (in-list (vectors size '(-2 0)))]
                  [left (in-list children)]
                  [right (in-list children)]
                  #:when (pre-order? (reader feature) (reader left) (reader right) 0 size))
        (list feature left right)))
    (check-equal? passed expected)))

(test-case "a node with two parents is no tree"
  (check-false
   (pre-order? (reader #(0 0 -2 -2 -2)) (reader #(1 2 -1 -1 -1)) (reader #(3 3 -1 -1 -1)) 0 5)))

(test-case "a tree made by hand with a huge count is refused with a short message"
  (check-cheap-refusals [(string-append "flat-tree: " huge-shown " features")
                         (by-hand #:n-features huge)]
                        [(string-append "flat-tree: " huge-shown " outputs") (by-hand #:width huge)]))

(define array-names
  '(starts feature left right n-node-samples threshold weighted-n-node-samples impurity value))

;; The tree above with one of its arrays changed.
(define (changing name change)
  (match-define (flat-tree n-features width s f l r n t w i v) (by-hand))
  (apply flat-tree
         n-features
         width
         (for/list ([array (in-list (list s f l r n t w i v))]
                    [each (in-list array-names)])
           (if (eq? each name)
               (change array)
               array))))

(define (each-refused message names change)
  (check-all-refusals (for/list ([name (in-list names)])
                        (cons (format "flat-tree: ~a" (message name))
                              (lambda () (changing name change))))))

(define (retyped array)
  (cond
    [(host-matrix? array) (vector->column (blank-vector (host-matrix-rows array) 'int64))]
    [(eq? (host-vector-dtype array) 'int64) (host-vector->float64 array)]
    [else (blank-vector (host-vector-length array) 'int64)]))

(test-case "a tree made by hand with any array of the wrong element type is refused where it is made"
  (each-refused (lambda (_) "the arrays have the wrong element types") array-names retyped))

(define (shortened array)
  (if (host-matrix? array)
      (matrix-prefix array (sub1 (host-matrix-rows array)))
      (vector-prefix array (sub1 (host-vector-length array)))))

(test-case "a tree made by hand with any array short of a node is refused where it is made"
  (each-refused (lambda (name)
                  (if (eq? name 'feature) bad-offsets "the arrays have different lengths"))
                (remq 'starts array-names)
                shortened))

(test-case "a tree made by hand with a field that is no array is refused in the field's name"
  (define columns (remq 'value array-names))
  (each-refused (lambda (name) (format "~a: expected a host-vector, got '(0 1)" name))
                columns
                (lambda (_) '(0 1)))
  (each-refused (lambda (name) (format "~a: expected a host-vector, got ~a" name X))
                columns
                (lambda (_) X))
  (each-refused (lambda (_) "value: expected a host-matrix, got #<host-vector float64[1] [1.0]>")
                '(value)
                (lambda (_) (floats 1.0))))
