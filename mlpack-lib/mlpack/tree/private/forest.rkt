#lang racket/base

(require (for-syntax racket/base
                     (only-in racket/syntax format-id)
                     syntax/parse/pre)
         (only-in mlpack/core/private/array column->vector host-matrix-rows host-vector->float64)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels encode-labels labels-classes labels-codec shares->labels)
         (only-in mlpack/core/private/saved none-codec)
         (only-in mlpack/core/private/scalars check-length check-matrix choice-code)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "flat-tree.rkt"
                  define-tree-accessors
                  flat-tree-codec
                  grow-tree
                  labels->codes
                  mlpackrkt-tree-classifier-fit
                  mlpackrkt-tree-regressor-fit
                  tree-problem
                  tree-values))

(provide extra-trees-classifier-fit
         extra-trees-classifier-params
         extra-trees-classifier-predict
         extra-trees-classifier-predict-proba
         extra-trees-classifier-result-classes
         extra-trees-classifier-result-feature-importances
         extra-trees-classifier-result-n-features-in
         extra-trees-classifier-result-tree
         extra-trees-classifier-result?
         extra-trees-regressor-fit
         extra-trees-regressor-params
         extra-trees-regressor-predict
         extra-trees-regressor-result-feature-importances
         extra-trees-regressor-result-n-features-in
         extra-trees-regressor-result-tree
         extra-trees-regressor-result?
         random-forest-classifier-fit
         random-forest-classifier-params
         random-forest-classifier-predict
         random-forest-classifier-predict-proba
         random-forest-classifier-result-classes
         random-forest-classifier-result-feature-importances
         random-forest-classifier-result-n-features-in
         random-forest-classifier-result-tree
         random-forest-classifier-result?
         random-forest-regressor-fit
         random-forest-regressor-params
         random-forest-regressor-predict
         random-forest-regressor-result-feature-importances
         random-forest-regressor-result-n-features-in
         random-forest-regressor-result-tree
         random-forest-regressor-result?)

;; What a forest fits, and how it reads its trees' values: X and y give the
;; native fit's y, the width of a node's value, and the labels the result keeps,
;; which saved holds and problem checks against the trees.
(struct targets (fit encode decode saved problem))

(define (encode-classes who X y)
  (define labels (encode-labels who y (host-matrix-rows X)))
  (values (labels->codes labels) (length (labels-classes labels)) labels))

(define (encode-numbers who X y)
  (check-length who 'y y (host-matrix-rows X))
  (values (host-vector->float64 y) 1 #f))

(define classes
  (targets mlpackrkt-tree-classifier-fit
           encode-classes
           shares->labels
           labels-codec
           (lambda (tree labels) (tree-problem tree (length (labels-classes labels)) #f))))

(define numbers
  (targets mlpackrkt-tree-regressor-fit
           encode-numbers
           (lambda (_ means) (column->vector means))
           none-codec
           (lambda (tree _) (tree-problem tree #f #f))))

(define criterion-codes (hasheq 'gini 0 'entropy 1))

(begin-for-syntax
  (define (named model suffix)
    (format-id model "~a-~a" model suffix))
  ;; define/who binds a table's keys in the table's context, the model's.
  (define (key-of model key)
    (datum->syntax model key model)))

;; A classifier has a criterion, classes and shares.
(define-syntax-parse-rule (define-forest
                           model:id
                           #:splitter splitter:id
                           #:bootstrap default-bootstrap:boolean
                           #:max-features default-max-features:expr
                           #:targets kind:id
                           (~optional (~seq #:criterion default-criterion:expr
                                            (~bind [criterion (key-of #'model 'criterion)]
                                                   [result-classes (named #'model "result-classes")]
                                                   [predict-proba (named #'model "predict-proba")]))))
  #:with result (named #'model "result")
  #:with model-kind (named #'model "kind")
  #:with model-submodule (datum->syntax #f 'model)
  #:with result-labels (named #'model "result-labels")
  #:with params (named #'model "params")
  #:with fit (named #'model "fit")
  #:with n-features-in (named #'model "result-n-features-in")
  #:with feature-importances (named #'model "result-feature-importances")
  #:with predict (named #'model "predict")
  #:with
  (n-estimators max-depth min-samples-leaf max-features bootstrap max-samples random-state)
  (for/list ([key (in-list '(n-estimators max-depth
                                          min-samples-leaf
                                          max-features
                                          bootstrap
                                          max-samples
                                          random-state))])
    (key-of #'model key))
  (begin
    (struct result (tree labels))
    (define-hyperparameters params
      [n-estimators 100]
      (~? [criterion default-criterion])
      [max-depth #f]
      [min-samples-leaf 1]
      [max-features default-max-features]
      [bootstrap default-bootstrap]
      [max-samples #f]
      [random-state 0])
    (define/who (fit who X y #:hyperparameters params #:sample-weight [sample-weight #f])
      (check-matrix who 'X X)
      (define-values (codes width labels) ((targets-encode kind) who X y))
      (result (grow-tree who
                         (targets-fit kind)
                         X
                         codes
                         sample-weight
                         #:width width
                         (~? (~@ #:criterion (choice-code who 'criterion criterion-codes criterion)))
                         #:n-estimators n-estimators
                         #:max-depth max-depth
                         #:min-samples-leaf min-samples-leaf
                         #:max-features max-features
                         #:bootstrap bootstrap
                         #:max-samples max-samples
                         #:random-state random-state
                         #:splitter 'splitter)
              labels))
    (define-tree-accessors result
                           #:fitted fitted
                           #:n-features-in n-features-in
                           #:feature-importances feature-importances)
    (~? (define/who (result-classes who v)
          (fitted who v)
          (labels-classes (result-labels v))))
    (~? (define/who (predict-proba who v X) (tree-values who (fitted who v) X)))
    (define/who (predict who v X)
      (define means (tree-values who (fitted who v) X))
      ((targets-decode kind) (result-labels v) means))
    (module+ model-submodule
      (require (only-in mlpack/core/private/define-saved define-model-kind))
      (provide model-kind)
      (define-model-kind model-kind
                         result
                         #:problem (targets-problem kind)
                         [tree (codec flat-tree-codec)]
                         [labels (codec (targets-saved kind))]))))

(define-forest random-forest-classifier
               #:splitter best
               #:bootstrap #t
               #:max-features 'sqrt
               #:targets classes
               #:criterion 'gini)
(define-forest extra-trees-classifier
               #:splitter random
               #:bootstrap #f
               #:max-features 'sqrt
               #:targets classes
               #:criterion 'gini)
(define-forest random-forest-regressor
               #:splitter best
               #:bootstrap #t
               #:max-features 1.0
               #:targets numbers)
(define-forest extra-trees-regressor
               #:splitter random
               #:bootstrap #f
               #:max-features 1.0
               #:targets numbers)
