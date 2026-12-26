#lang racket/base

(require mlpack/core
         (only-in mlpack/tree/private/flat-tree flat-tree flat-tree? tree-values)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/laws.rkt" check-all-refusals check-cheap-refusals floats huge huge-shown))

(define (by-hand #:n-features [n-features 1]
                 #:width [width 1]
                 #:starts [starts '(0 3)]
                 #:feature [feature '(0 -2 -2)]
                 #:left [left '(1 -1 -1)]
                 #:right [right '(2 -1 -1)]
                 #:threshold [threshold (floats 0.5 -2.0 -2.0)]
                 #:value [value '((3.0) (1.0) (5.0))])
  (flat-tree n-features
             width
             (list->host-vector starts)
             (list->host-vector feature)
             (list->host-vector left)
             (list->host-vector right)
             (list->host-vector '(3 1 2))
             threshold
             (floats 3.0 1.0 2.0)
             (floats 0.5 0.0 0.0)
             (list*->host-matrix value)))

(define X (list*->host-matrix '((0) (1) (2))))

(test-case "a tree made by hand whose arrays agree predicts"
  (check-equal? (host-matrix->list* (tree-values 'by-hand (by-hand) X)) '((1.0) (5.0) (5.0))))

(test-case "a tree that is not from a file may have any number of features"
  (check-pred flat-tree? (by-hand #:n-features (add1 (expt 2 24)))))

(define-syntax-parse-rule (refusals [message:expr argument ...] ...)
  (list (cons (string-append "flat-tree: " message) (lambda () (by-hand argument ...))) ...))

(define not-a-tree "tree 0 is not a binary tree in pre-order")

(test-case "a tree made by hand with a child past the end is refused where it is made"
  (check-all-refusals (refusals [not-a-tree #:right '(3 -1 -1)]
                                [not-a-tree #:right '(1000000000 -1 -1)]
                                [not-a-tree #:left '(1000000000 -1 -1)])))

(test-case "a tree made by hand whose arrays disagree is refused where it is made"
  (check-all-refusals (refusals [not-a-tree #:right '(0 -1 -1)]
                                ["tree 0 splits on feature 1 of 1" #:feature '(1 -2 -2)]
                                ["0 features" #:n-features 0]
                                ["1.5 features" #:n-features 1.5]
                                ["1.0 features" #:n-features 1.0]
                                ["0 outputs" #:width 0]
                                ["1.0 outputs" #:width 1.0]
                                ["the tree offsets are not valid" #:starts '(0 4)]
                                ["the arrays have different lengths" #:threshold (floats 0.5 -2.0)]
                                ["the arrays have different lengths" #:value '((3.0) (1.0))]
                                ["the arrays have different lengths" #:width 2])))

(test-case "a tree made by hand with a huge count is refused with a short message"
  (check-cheap-refusals [(string-append "flat-tree: " huge-shown " features")
                         (by-hand #:n-features huge)]
                        [(string-append "flat-tree: " huge-shown " outputs") (by-hand #:width huge)]))

(test-case "a tree made by hand with an array of the wrong element type is refused where it is made"
  (check-all-refusals (refusals ["the arrays have the wrong element types" #:left '(1.0 -1.0 -1.0)]
                                ["the arrays have the wrong element types"
                                 #:threshold (list->host-vector '(0 -2 -2))])))
