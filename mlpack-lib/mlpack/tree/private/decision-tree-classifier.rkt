#lang racket/base

(require (only-in mlpack/core/private/array host-matrix-rows)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels
                  encode-labels
                  labels->codes
                  labels-classes
                  shares->labels)
         (only-in mlpack/core/private/scalars check-matrix choice-code)
         (only-in "flat-tree.rkt"
                  define-tree-accessors
                  grow-tree
                  labelled-tree-problem
                  mlpackrkt-tree-classifier-fit
                  tree-values))

(provide decision-tree-classifier-fit
         decision-tree-classifier-params
         decision-tree-classifier-predict
         decision-tree-classifier-predict-proba
         decision-tree-classifier-result-tree)

(define-result decision-tree-classifier-result
               (tree labels)
               #:problem decision-tree-classifier-problem
               #:public (classes n-features-in depth n-leaves feature-importances))

(define (decision-tree-classifier-problem tree labels)
  (labelled-tree-problem tree labels #t))

(define-hyperparameters decision-tree-classifier-params
  [criterion 'gini]
  [max-depth #f]
  [min-samples-leaf 1]
  [max-features #f]
  [random-state 0])

(define criterion-codes (hasheq 'gini 0 'entropy 1))

(define/who (decision-tree-classifier-fit who
                                          X
                                          y
                                          #:hyperparameters decision-tree-classifier-params
                                          #:sample-weight [sample-weight #f])
  (check-matrix who 'X X)
  (define labels (encode-labels who y (host-matrix-rows X)))
  (define code (choice-code who 'criterion criterion-codes criterion))
  (define tree
    (grow-tree who
               mlpackrkt-tree-classifier-fit
               X
               (labels->codes labels)
               sample-weight
               #:width (length (labels-classes labels))
               #:criterion code
               #:max-depth max-depth
               #:min-samples-leaf min-samples-leaf
               #:max-features max-features
               #:random-state random-state))
  (check-fields who decision-tree-classifier-problem tree labels)
  (decision-tree-classifier-result tree labels))

(define-tree-accessors decision-tree-classifier-result
                       #:fitted fitted-tree
                       #:n-features-in decision-tree-classifier-result-n-features-in
                       #:feature-importances decision-tree-classifier-result-feature-importances
                       #:depth decision-tree-classifier-result-depth
                       #:n-leaves decision-tree-classifier-result-n-leaves)

(define/who (decision-tree-classifier-result-classes who result)
  (fitted-tree who result)
  (labels-classes (decision-tree-classifier-result-labels result)))

(define/who (decision-tree-classifier-predict-proba who result X)
  (tree-values who (fitted-tree who result) X))

(define/who (decision-tree-classifier-predict who result X)
  (define shares (tree-values who (fitted-tree who result) X))
  (shares->labels (decision-tree-classifier-result-labels result) shares))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in mlpack/core/private/labels labels-codec)
           (only-in "flat-tree.rkt" flat-tree-codec))
  (provide decision-tree-classifier-result)
  (define-model-kind decision-tree-classifier-kind
                     decision-tree-classifier-result
                     #:problem decision-tree-classifier-problem
                     [tree (codec flat-tree-codec)]
                     [labels (codec labels-codec)]))
