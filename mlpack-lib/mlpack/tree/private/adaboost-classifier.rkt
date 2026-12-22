#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer _void define-cstruct)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->list
                  host-vector-memory
                  host-vector-ref)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels decode-labels encode-labels labels-classes)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model fit-native-model native-model-pointer)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-result
                  check-width
                  choice-code)
         (only-in racket/match match-define)
         (only-in "flat-tree.rkt" check-max-depth labels->codes resolve-min-samples-leaf))

(provide adaboost-classifier-fit
         adaboost-classifier-result
         adaboost-classifier-params
         adaboost-classifier-predict
         adaboost-classifier-predict-proba
         adaboost-classifier-result-classes
         adaboost-classifier-result-estimator-weights
         adaboost-classifier-result-n-features-in
         adaboost-classifier-result-tree
         adaboost-classifier-result?)

(struct adaboost-classifier-result (model labels cols weights))

(define-hyperparameters adaboost-classifier-params
  [n-estimators 50]
  [criterion 'gini]
  [max-depth 1]
  [min-samples-leaf 1]
  [random-state 0])

(define criterion-codes (hasheq 'gini 0 'entropy 1))

(define-cstruct _options
  ([rows _int64]
   [cols _int64]
   [n-classes _int64]
   [n-estimators _int64]
   [criterion _int64]
   [max-depth _int64]
   [min-samples-leaf _int64]
   [random-state _int64])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-adaboost-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-adaboost-weights (_fun #:blocking? #t _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-adaboost-predict
               (_fun #:blocking? #t _pointer _pointer _pointer _int64 _int64 _pointer _pointer
                     -> _int))

(define-native mlpackrkt-adaboost-free (_fun _pointer -> _void))

(define/who (adaboost-classifier-fit who X y #:hyperparameters adaboost-classifier-params)
  (check-matrix who 'X X)
  (define rows (host-matrix-rows X))
  (define cols (host-matrix-cols X))
  (define labels (encode-labels who y rows))
  (define n-classes (length (labels-classes labels)))
  (unless (<= n-classes 2)
    (raise-mlpack who "y: expected at most 2 classes, got ~a" n-classes))
  (check-count who 'n-estimators n-estimators)
  (define code (choice-code who 'criterion criterion-codes criterion))
  (check-max-depth who max-depth)
  (define leaf (resolve-min-samples-leaf who min-samples-leaf rows))
  (check-count who 'random-state random-state #:least 0)
  (define options
    (make-options rows
                  cols
                  n-classes
                  n-estimators
                  code
                  (min (or max-depth 0) rows)
                  (min leaf rows)
                  random-state))
  (define codes (labels->codes labels))
  (define n-trees-cell (blank-vector 1 'int64))
  (define bytes-cell (blank-vector 1 'int64))
  (define model
    (fit-native-model who
                      mlpackrkt-adaboost-free
                      0
                      (lambda (call cell)
                        (mlpackrkt-adaboost-fit call
                                                options
                                                (host-matrix-memory X)
                                                (host-vector-memory codes)
                                                cell
                                                (host-vector-memory n-trees-cell)
                                                (host-vector-memory bytes-cell)))
                      #:bytes-after (lambda () (host-vector-ref bytes-cell 0))))
  (define weights (blank-vector (host-vector-ref n-trees-cell 0) 'float64))
  (call-native
   who
   (lambda (call)
     (mlpackrkt-adaboost-weights call (native-model-pointer model) (host-vector-memory weights))))
  (adaboost-classifier-result model labels cols weights))

(define/who (adaboost-classifier-result-tree who _) (raise-mlpack who "not yet"))

(define (fitted who result)
  (check-result who 'adaboost-classifier-result adaboost-classifier-result? result)
  result)

(define/who (adaboost-classifier-result-classes who result)
  (labels-classes (adaboost-classifier-result-labels (fitted who result))))

(define/who (adaboost-classifier-result-n-features-in who result)
  (adaboost-classifier-result-cols (fitted who result)))

(define/who (adaboost-classifier-result-estimator-weights who result)
  (adaboost-classifier-result-weights (fitted who result)))

(define (checked who result X)
  (check-width who 'X X (adaboost-classifier-result-cols (fitted who result)))
  result)

(define (vote who model X #:labels [codes #f] #:probabilities [probabilities #f])
  (call-native who
               (lambda (call)
                 (mlpackrkt-adaboost-predict call
                                             (native-model-pointer model)
                                             (host-matrix-memory X)
                                             (host-matrix-rows X)
                                             (host-matrix-cols X)
                                             (and codes (host-vector-memory codes))
                                             (and probabilities
                                                  (host-matrix-memory probabilities))))))

(define/who (adaboost-classifier-predict-proba who result X)
  (match-define (adaboost-classifier-result model labels _ _) (checked who result X))
  (define probabilities (blank-matrix (host-matrix-rows X) (length (labels-classes labels))))
  (vote who model X #:probabilities probabilities)
  probabilities)

(define/who (adaboost-classifier-predict who result X)
  (match-define (adaboost-classifier-result model labels _ _) (checked who result X))
  (define codes (blank-vector (host-matrix-rows X) 'int64))
  (vote who model X #:labels codes)
  (decode-labels labels (host-vector->list codes)))
