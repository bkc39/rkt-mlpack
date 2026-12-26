#lang racket/base

(require (only-in ffi/unsafe _double ptr-set!)
         mlpack
         (only-in mlpack/core/private/array host-vector-memory)
         (only-in mlpack/core/private/labels encode-labels)
         (only-in mlpack/tree/private/adaboost-classifier adaboost-classifier-result-tree)
         (only-in (submod mlpack/tree/private/adaboost-classifier model)
                  [adaboost-classifier-result assembled])
         (only-in mlpack/tree/private/decision-tree-regressor decision-tree-regressor-result-tree)
         (only-in racket/list append* append-map make-list range)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt"
                  check-all-refusals
                  check-cheap-refusals
                  check-refusals
                  floats
                  huge
                  huge-shown
                  noise)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s sealed two-classes)
         (only-in "private/model-probes.rkt" three-rows)
         (only-in "private/twin.rkt" check-close))

(define X (noise 200 3 #:seed 4))
(define y
  (for/list ([row (in-list (host-matrix->list* X))])
    (if (> (apply + row) 1.5) 'wet 'dry)))
(define queries (noise 50 3 #:seed 5))

(define (observed m)
  (list (adaboost-classifier-predict m queries)
        (host-matrix->list* (adaboost-classifier-predict-proba m queries))
        (adaboost-classifier-result-classes m)
        (adaboost-classifier-result-n-features-in m)
        (host-vector->list (adaboost-classifier-result-estimator-weights m))))

(test-case "a saved and loaded AdaBoost predicts and reports as the fitted one, loaded once or twice"
  (define fitted (adaboost-classifier-fit X y #:max-depth 2 #:n-estimators 20))
  (define once (bytes->model (model->bytes fitted)))
  (define twice (bytes->model (model->bytes once)))
  (check-equal? (observed once) (observed fitted))
  (check-equal? (observed twice) (observed fitted))
  (check-equal? (model->bytes twice) (model->bytes fitted)))

(define stump-values '(0.0 0.0 1.0 0.0 0.0 1.0))

(define (boosted-items #:width [width 2]
                       #:labels [labels two-classes]
                       #:thresholds [thresholds '(0.5 1.5)]
                       #:values [values (append* (make-list (length thresholds) stump-values))]
                       #:weights [weights '(f64s 1.0 0.5)])
  (define (each . node)
    (append* (make-list (length thresholds) node)))
  `((str "adaboost-classifier-result") ,mlpack-u16s
                                       (count 1)
                                       (count ,width)
                                       (i64s ,@(range 0 (* 3 (add1 (length thresholds))) 3))
                                       (i64s ,@(each 0 -2 -2))
                                       (i64s ,@(each 1 -1 -1))
                                       (i64s ,@(each 2 -1 -1))
                                       (i64s ,@(each 0 0 0))
                                       (f64s ,@(append-map (lambda (t) (list t -2.0 -2.0))
                                                           thresholds))
                                       (f64s ,@(each 0.0 0.0 0.0))
                                       (f64s ,@(each 0.0 0.0 0.0))
                                       (f64-matrix ,(* 3 (length thresholds)) ,width ,@values)
                                       ,@labels
                                       ,weights))

(test-case "two stumps made by hand load, vote and save back to their bytes"
  (define b (sealed (boosted-items)))
  (define m (bytes->model b))
  (check-equal? (adaboost-classifier-predict m three-rows) '(a b b))
  (check-equal? (adaboost-classifier-result-classes m) '(a b))
  (check-equal? (adaboost-classifier-result-n-features-in m) 1)
  (check-equal? (host-vector->list (adaboost-classifier-result-estimator-weights m)) '(1.0 0.5))
  (check-equal? (model->bytes m) b))

(define unsavable "model->bytes: adaboost-classifier-result: ")

(define forged-problems
  (list
   (list "labels: expected at most 2 classes, got 3"
         (boosted-items #:width 3
                        #:labels '((u8 2) (u8 0) (count 3) (str "a") (str "b") (str "c"))
                        #:values (make-list 18 0.0)))
   (list "the tree has 2 outputs for 1 classes"
         (boosted-items #:labels '((u8 2) (u8 0) (count 1) (str "a"))))
   (list "weights: expected 2, one for each tree, got 1" (boosted-items #:weights '(f64s 1.0)))
   (list "weights: expected 2, one for each tree, got 3"
         (boosted-items #:weights '(f64s 1.0 1.0 1.0)))
   (list "weights: the trees' weights are not finite" (boosted-items #:weights '(f64s 1.0 +nan.0)))
   (list "weights: the trees' weights are not finite" (boosted-items #:weights '(f64s +inf.0 1.0)))
   (list "weights: no tree is better than chance" (boosted-items #:weights '(f64s 1.0 -1.0)))
   (list "weights: no tree is better than chance" (boosted-items #:weights '(f64s 0.0 0.0)))
   (list "weights: no tree is better than chance" (boosted-items #:weights '(f64s 5e-324 0.0)))
   (list "weights: no tree is better than chance" (boosted-items #:weights '(f64s 5e-324 5e-324)))
   (list "weights: the trees' weights are too large"
         (boosted-items #:thresholds '(0.5 1.5 0.5) #:weights '(f64s 1.7e308 1.7e308 1.7e308)))
   (list "weights: no tree is better than chance"
         (boosted-items #:thresholds '(0.5 1.5 0.5) #:weights '(f64s 1.0 -1.0 1e-300)))))

(test-case "each forged problem is refused with its message on loading"
  (check-all-refusals (for/list ([problem (in-list forged-problems)])
                        (match-define (list message items) problem)
                        (cons (invalid "adaboost-classifier-result" message)
                              (lambda () (bytes->model (sealed items)))))))

(define (stumps n)
  (define items (boosted-items #:thresholds (make-list n 0.5) #:weights `(f64s ,@(make-list n 1.0))))
  (adaboost-classifier-result-tree (bytes->model (sealed items))))

(define (by-hand #:tree [tree (stumps 2)]
                 #:classes [classes '(a b)]
                 #:weights [weights (floats 1.0 0.5)])
  (assembled tree (encode-labels 'by-hand classes (length classes)) weights))

(define (unmade message make)
  (cons (string-append "adaboost-classifier-result: " message) make))

(test-case "a result made by hand with weights that are not finite or cancel is refused where it is made"
  (define cases
    '(("weights: the trees' weights are not finite" (1.0 +nan.0))
      ("weights: the trees' weights are not finite" (-inf.0 1.0))
      ("weights: no tree is better than chance" (1.0 -1.0))
      ("weights: no tree is better than chance" (-1.0 0.5))
      ("weights: no tree is better than chance" (5e-324 0.0))
      ("weights: no tree is better than chance" (5e-324 5e-324))
      ("weights: no tree is better than chance" (1.0 -1.0 1e-300))
      ("weights: the trees' weights are too large" (1.7e308 1.7e308 1.7e308))))
  (check-all-refusals
   (for/list ([row (in-list cases)])
     (match-define (list message weights) row)
     (define tree (stumps (length weights)))
     (unmade message (lambda () (by-hand #:tree tree #:weights (list->host-vector weights)))))))

(test-case "a result made by hand whose weights, trees and classes disagree is refused where it is made"
  (define one-output
    (decision-tree-regressor-result-tree
     (decision-tree-regressor-fit three-rows (list->host-vector '(0.0 1.0 2.0)))))
  (check-all-refusals
   (list (unmade "weights: expected 2, one for each tree, got 3"
                 (lambda () (by-hand #:weights (floats 1.0 0.5 0.25))))
         (unmade "weights: expected 2, one for each tree, got 1"
                 (lambda () (by-hand #:weights (floats 1.0))))
         (unmade "weights: expected a float64 vector, got int64"
                 (lambda () (by-hand #:weights (list->host-vector '(1 1)))))
         (unmade "tree: expected a flat-tree, got 'a" (lambda () (by-hand #:tree 'a)))
         (unmade "labels: expected at most 2 classes, got 3" (lambda () (by-hand #:classes '(a b c))))
         (unmade "the tree has 2 outputs for 1 classes" (lambda () (by-hand #:classes '(a))))
         (unmade "the tree has 1 outputs for 2 classes"
                 (lambda () (by-hand #:tree one-output #:weights (floats 1.0)))))))

(test-case "a result made by hand whose weights are a huge number is refused with a short message"
  (define tree (stumps 2))
  (check-cheap-refusals
   [(string-append "adaboost-classifier-result: weights: expected a float64 vector, got " huge-shown)
    (by-hand #:tree tree #:weights huge)]))

(define honest-weights '((37.42994775023705 2.0) (1.0 0.0) (1e-9 1e-9) (1.0 -1.1102230246251565e-16)))

(test-case "weights an honest fit can give load, vote in shares that add up to 1 and save back to their bytes"
  (for ([weights (in-list honest-weights)])
    (define b (sealed (boosted-items #:weights `(f64s ,@weights))))
    (define m (bytes->model b))
    (define shares (host-matrix->list* (adaboost-classifier-predict-proba m three-rows)))
    (check-equal? (host-vector->list (adaboost-classifier-result-estimator-weights m)) weights)
    (check-equal? (filter (lambda (share) (not (<= 0.0 share 1.0))) (append* shares)) '())
    (check-close (map (lambda (row) (apply + row)) shares) '(1.0 1.0 1.0) 1e-12)
    (check-equal? (model->bytes m) b)))

(test-case "a fit whose weight is changed to NaN cannot be saved"
  (define fitted (adaboost-classifier-fit X y #:n-estimators 3))
  (ptr-set! (host-vector-memory (adaboost-classifier-result-estimator-weights fitted))
            _double
            1
            +nan.0)
  (check-refusals [(string-append unsavable "weights: the trees' weights are not finite")
                   (model->bytes fitted)]))

(define unanimous (/ 1.0 (+ 1.0 (exp -2.0))))

(test-case "leaves of NaN or infinite shares load and vote for a class of the model"
  (for ([leaf (in-list '(+nan.0 +inf.0 -inf.0))])
    (define m (bytes->model (sealed (boosted-items #:values (make-list 12 leaf)))))
    (check-equal? (adaboost-classifier-predict m three-rows) '(a a a))
    (check-close (host-matrix->list* (adaboost-classifier-predict-proba m three-rows))
                 (make-list 3 (list unanimous (- 1.0 unanimous)))
                 1e-15)))

(test-case "a weights count of 2^62 ends early with under 1 MB allocated"
  (define forged (sealed (boosted-items #:weights `(count ,(expt 2 62)))))
  (check-cheap-refusals [(invalid "it ends early") (bytes->model forged)]))
