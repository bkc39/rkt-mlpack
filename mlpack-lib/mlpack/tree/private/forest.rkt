#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in mlpack/core/private/array column->vector host-matrix-rows host-vector->float64)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels encode-labels labels-classes shares->labels)
         (only-in mlpack/core/private/scalars check-length check-matrix choice-code)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "flat-tree.rkt"
                  define-tree-accessors
                  grow-tree
                  labels->codes
                  mlpackrkt-tree-classifier-fit
                  mlpackrkt-tree-regressor-fit
                  tree-values))

(provide extra-trees-classifier-fit
         extra-trees-classifier-params
         extra-trees-classifier-predict
         extra-trees-classifier-predict-proba
         extra-trees-classifier-result-classes
         extra-trees-classifier-result-n-features-in
         extra-trees-classifier-result-tree
         extra-trees-classifier-result?
         extra-trees-regressor-fit
         extra-trees-regressor-params
         extra-trees-regressor-predict
         extra-trees-regressor-result-n-features-in
         extra-trees-regressor-result-tree
         extra-trees-regressor-result?
         random-forest-classifier-fit
         random-forest-classifier-params
         random-forest-classifier-predict
         random-forest-classifier-predict-proba
         random-forest-classifier-result-classes
         random-forest-classifier-result-n-features-in
         random-forest-classifier-result-tree
         random-forest-classifier-result?
         random-forest-regressor-fit
         random-forest-regressor-params
         random-forest-regressor-predict
         random-forest-regressor-result-n-features-in
         random-forest-regressor-result-tree
         random-forest-regressor-result?)

(define criterion-codes (hasheq 'gini 0 'entropy 1))

(begin-for-syntax
  (define (named model suffix)
    (format-id model "~a-~a" model suffix))
  ;; define/who binds a table's keys in the table's context.
  (define (keys-of table keys)
    (for/list ([key (in-list keys)])
      (datum->syntax table key table))))

(define-syntax-parse-rule (define-forest-classifier model:id
                                                    #:splitter splitter:id
                                                    #:bootstrap default-bootstrap:boolean)
  #:with result (named #'model "result")
  #:with result-labels (named #'model "result-labels")
  #:with params (named #'model "params")
  #:with fit (named #'model "fit")
  #:with classes (named #'model "result-classes")
  #:with n-features-in (named #'model "result-n-features-in")
  #:with predict-proba (named #'model "predict-proba")
  #:with predict (named #'model "predict")
  #:with
  (n-estimators criterion max-depth min-samples-leaf max-features bootstrap max-samples random-state)
  (keys-of #'params
           '(n-estimators criterion
                          max-depth
                          min-samples-leaf
                          max-features
                          bootstrap
                          max-samples
                          random-state))
  (begin
    (struct result (tree labels))
    (define-hyperparameters params
      [n-estimators 100]
      [criterion 'gini]
      [max-depth #f]
      [min-samples-leaf 1]
      [max-features 'sqrt]
      [bootstrap default-bootstrap]
      [max-samples #f]
      [random-state 0])
    (define/who (fit who X y #:hyperparameters params #:sample-weight [sample-weight #f])
      (check-matrix who 'X X)
      (define labels (encode-labels who y (host-matrix-rows X)))
      (define code (choice-code who 'criterion criterion-codes criterion))
      (result (grow-tree who
                         mlpackrkt-tree-classifier-fit
                         X
                         (labels->codes labels)
                         sample-weight
                         #:width (length (labels-classes labels))
                         #:criterion code
                         #:n-estimators n-estimators
                         #:max-depth max-depth
                         #:min-samples-leaf min-samples-leaf
                         #:max-features max-features
                         #:bootstrap bootstrap
                         #:max-samples max-samples
                         #:random-state random-state
                         #:splitter 'splitter)
              labels))
    (define-tree-accessors result #:fitted fitted #:n-features-in n-features-in)
    (define/who (classes who v)
      (fitted who v)
      (labels-classes (result-labels v)))
    (define/who (predict-proba who v X) (tree-values who (fitted who v) X))
    (define/who (predict who v X)
      (define shares (tree-values who (fitted who v) X))
      (shares->labels (result-labels v) shares))))

(define-syntax-parse-rule (define-forest-regressor model:id
                                                   #:splitter splitter:id
                                                   #:bootstrap default-bootstrap:boolean)
  #:with result (named #'model "result")
  #:with params (named #'model "params")
  #:with fit (named #'model "fit")
  #:with n-features-in (named #'model "result-n-features-in")
  #:with predict (named #'model "predict")
  #:with
  (n-estimators max-depth min-samples-leaf max-features bootstrap max-samples random-state)
  (keys-of #'params
           '(n-estimators max-depth min-samples-leaf max-features bootstrap max-samples random-state))
  (begin
    (struct result (tree))
    (define-hyperparameters params
      [n-estimators 100]
      [max-depth #f]
      [min-samples-leaf 1]
      [max-features 1.0]
      [bootstrap default-bootstrap]
      [max-samples #f]
      [random-state 0])
    (define/who (fit who X y #:hyperparameters params #:sample-weight [sample-weight #f])
      (check-matrix who 'X X)
      (check-length who 'y y (host-matrix-rows X))
      (result (grow-tree who
                         mlpackrkt-tree-regressor-fit
                         X
                         (host-vector->float64 y)
                         sample-weight
                         #:width 1
                         #:n-estimators n-estimators
                         #:max-depth max-depth
                         #:min-samples-leaf min-samples-leaf
                         #:max-features max-features
                         #:bootstrap bootstrap
                         #:max-samples max-samples
                         #:random-state random-state
                         #:splitter 'splitter)))
    (define-tree-accessors result #:fitted fitted #:n-features-in n-features-in)
    (define/who (predict who v X) (column->vector (tree-values who (fitted who v) X)))))

(define-forest-classifier random-forest-classifier #:splitter best #:bootstrap #t)
(define-forest-classifier extra-trees-classifier #:splitter random #:bootstrap #f)
(define-forest-regressor random-forest-regressor #:splitter best #:bootstrap #t)
(define-forest-regressor extra-trees-regressor #:splitter random #:bootstrap #f)
