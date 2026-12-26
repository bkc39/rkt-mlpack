#lang racket/base

(require (only-in ffi/unsafe _fun _int _int64 _pointer define-cstruct void/reference-sink)
         (only-in mlpack/core/private/array
                  blank-matrix
                  blank-vector
                  host-matrix-cols
                  host-matrix-memory
                  host-matrix-rows
                  host-vector->list
                  host-vector-dtype
                  host-vector-length
                  host-vector-memory
                  host-vector-ref
                  host-vector?)
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/define-result define-result)
         (only-in mlpack/core/private/define-who define/who)
         (only-in mlpack/core/private/exn check-fields raise-mlpack)
         (only-in mlpack/core/private/hyperparameters define-hyperparameters)
         (only-in mlpack/core/private/labels
                  decode-labels
                  encode-labels
                  labels-classes
                  labels-problem)
         (only-in mlpack/core/private/native call-native define-native)
         (only-in mlpack/core/private/native-model call-with-native-model)
         (only-in mlpack/core/private/scalars
                  check-count
                  check-matrix
                  check-result
                  check-width
                  choice-code)
         (only-in racket/flonum ->fl fl* fl+ fl= fl> fl>= flabs flexpt)
         (only-in racket/match match-define)
         (only-in "flat-tree.rkt"
                  check-max-depth
                  copying-trees
                  flat-tree->arrays
                  flat-tree-n-features
                  flat-tree-starts
                  labels->codes
                  mlpackrkt-trees-free
                  resolve-min-samples-leaf
                  tree-problem))

(provide adaboost-classifier-fit
         adaboost-classifier-params
         adaboost-classifier-predict
         adaboost-classifier-predict-proba
         adaboost-classifier-result-tree)

(define-result adaboost-classifier-result
               (tree labels weights)
               #:problem adaboost-problem
               #:public (classes n-features-in estimator-weights))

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

(define-cstruct _boosted
  ([trees _pointer]
   [weights _pointer]
   [n-trees _int64]
   [n-classes _int64]
   [n-features _int64])
  #:malloc-mode 'atomic-interior)

(define-native
 mlpackrkt-adaboost-fit
 (_fun #:blocking? #t _pointer _options-pointer _pointer _pointer _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-adaboost-weights (_fun #:blocking? #t _pointer _pointer _pointer -> _int))

(define-native mlpackrkt-adaboost-predict
               (_fun #:blocking? #t _pointer _boosted-pointer _pointer _int64 _int64 _pointer _pointer
                     -> _int))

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
  (define n-trees (blank-vector 1 'int64))
  (define n-nodes (blank-vector 1 'int64))
  (call-with-native-model
   who
   mlpackrkt-trees-free
   (lambda (call cell)
     (mlpackrkt-adaboost-fit call
                             options
                             (host-matrix-memory X)
                             (host-vector-memory codes)
                             cell
                             (host-vector-memory n-trees)
                             (host-vector-memory n-nodes)))
   (lambda ()
     (define n-estimators (host-vector-ref n-trees 0))
     (define-values (make-tree copy)
       (copying-trees (host-vector-ref n-nodes 0) cols n-classes n-estimators))
     (define weights (blank-vector n-estimators 'float64))
     (define (make-result)
       (define tree (make-tree))
       (check-fields who adaboost-problem tree labels weights)
       (adaboost-classifier-result tree labels weights))
     (values make-result
             (lambda (call grown)
               (define copied (copy call grown))
               (cond
                 [(zero? copied)
                  (begin0 (mlpackrkt-adaboost-weights call grown (host-vector-memory weights))
                    (void/reference-sink weights))]
                 [else copied]))))))

(define (fitted who result)
  (check-result who 'adaboost-classifier-result adaboost-classifier-result? result)
  result)

(define/who (adaboost-classifier-result-classes who result)
  (labels-classes (adaboost-classifier-result-labels (fitted who result))))

(define/who (adaboost-classifier-result-n-features-in who result)
  (flat-tree-n-features (adaboost-classifier-result-tree (fitted who result))))

(define/who (adaboost-classifier-result-estimator-weights who result)
  (adaboost-classifier-result-weights (fitted who result)))

(define epsilon (flexpt 2.0 -52.0))

(define (sum-problem weights)
  (define sum (foldl fl+ 0.0 weights))
  (define sizes (foldl (lambda (w total) (fl+ total (flabs w))) 0.0 weights))
  (define bound (fl* (->fl (* 2 (add1 (length weights)))) (fl* epsilon sizes)))
  (cond
    [(not (andmap rational? weights)) "weights: the trees' weights are not finite"]
    [(fl= sizes +inf.0) "weights: the trees' weights are too large"]
    ;; n additions in any order err by under n * epsilon * sizes / 2,
    ;; and 1e-300 keeps half the sum normal
    [(not (and (fl>= sum 1e-300) (fl> sum bound))) "weights: no tree is better than chance"]
    [else #f]))

(define (weights-problem trees weights)
  (define given (host-vector-length weights))
  (if (= given trees)
      (sum-problem (host-vector->list weights))
      (format "weights: expected ~a, one for each tree, got ~a" trees given)))

(define (votes-problem tree classes weights)
  (cond
    [(> classes 2) (format "labels: expected at most 2 classes, got ~a" classes)]
    [(tree-problem tree classes #f)]
    [else (weights-problem (sub1 (host-vector-length (flat-tree-starts tree))) weights)]))

(define (weights-type-problem weights)
  (cond
    [(not (host-vector? weights))
     (bounded-format "weights: expected a float64 vector, got ~e" weights)]
    [(not (eq? (host-vector-dtype weights) 'float64))
     (format "weights: expected a float64 vector, got ~a" (host-vector-dtype weights))]
    [else #f]))

(define (adaboost-problem tree labels weights)
  (or (labels-problem labels)
      (weights-type-problem weights)
      (votes-problem tree (length (labels-classes labels)) weights)))

(define (checked who result X)
  (check-width who 'X X (adaboost-classifier-result-n-features-in (fitted who result)))
  result)

(define (vote who result X #:labels [codes #f] #:probabilities [probabilities #f])
  (match-define (adaboost-classifier-result tree labels weights) result)
  (define arrays (flat-tree->arrays tree))
  (define model
    (make-boosted arrays
                  (host-vector-memory weights)
                  (host-vector-length weights)
                  (length (labels-classes labels))
                  (flat-tree-n-features tree)))
  (call-native who
               (lambda (call)
                 (begin0 (mlpackrkt-adaboost-predict call
                                                     model
                                                     (host-matrix-memory X)
                                                     (host-matrix-rows X)
                                                     (host-matrix-cols X)
                                                     (and codes (host-vector-memory codes))
                                                     (and probabilities
                                                          (host-matrix-memory probabilities)))
                   (void/reference-sink result arrays model)))))

(define/who (adaboost-classifier-predict-proba who result X)
  (match-define (adaboost-classifier-result _ labels _) (checked who result X))
  (define probabilities (blank-matrix (host-matrix-rows X) (length (labels-classes labels))))
  (vote who result X #:probabilities probabilities)
  probabilities)

(define/who (adaboost-classifier-predict who result X)
  (match-define (adaboost-classifier-result _ labels _) (checked who result X))
  (define codes (blank-vector (host-matrix-rows X) 'int64))
  (vote who result X #:labels codes)
  (decode-labels labels (host-vector->list codes)))

(module+ model
  (require (only-in mlpack/core/private/define-saved define-model-kind)
           (only-in mlpack/core/private/labels labels-codec)
           (only-in "flat-tree.rkt" flat-tree-codec))
  (provide adaboost-classifier-result)
  (define-model-kind adaboost-classifier-kind
                     adaboost-classifier-result
                     #:problem adaboost-problem
                     [tree (codec flat-tree-codec)]
                     [labels (codec labels-codec)]
                     [weights float64-vector]))
