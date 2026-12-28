#lang racket/base

(require mlpack
         (only-in mlpack/core/private/define-saved model-kind-name model-kind-predicate)
         (only-in mlpack/model/private/kinds kinds)
         (only-in racket/file file->bytes make-temporary-directory)
         (only-in racket/match match-define)
         (only-in racket/string string-suffix?)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals)
         (only-in "private/model-probes.rkt" probe-fit probe-name probe-observe probes))

(define fitted
  (for/hash ([p (in-list probes)])
    (values (probe-name p) ((probe-fit p)))))

(define (observed p m)
  ((probe-observe p) m))

(test-case "the table holds every kind of model this library can save"
  (check-equal? (sort (map model-kind-name kinds) string<?)
                '("adaboost-classifier-result" "categorical-hmm-result"
                                               "dbscan-result"
                                               "decision-tree-classifier-result"
                                               "decision-tree-regressor-result"
                                               "extra-trees-classifier-result"
                                               "extra-trees-regressor-result"
                                               "gaussian-hmm-result"
                                               "gaussian-mixture-result"
                                               "gaussian-nb-result"
                                               "gmm-hmm-result"
                                               "kernel-density-result"
                                               "kernel-pca-result"
                                               "kmeans-result"
                                               "kneighbors-classifier-result"
                                               "kneighbors-regressor-result"
                                               "max-abs-scaler-result"
                                               "mean-shift-result"
                                               "min-max-scaler-result"
                                               "nearest-neighbors-result"
                                               "nmf-result"
                                               "nystroem-result"
                                               "pca-result"
                                               "radical-result"
                                               "random-forest-classifier-result"
                                               "random-forest-regressor-result"
                                               "single-linkage-result"
                                               "standard-scaler-result"
                                               "tsvd-result")))

(test-case "every result predicate mlpack exports has a kind and a probe"
  (define-values (variables _syntax) (module->exports 'mlpack))
  (define predicates
    (for*/list ([phase+names (in-list variables)]
                #:when (eqv? (car phase+names) 0)
                [entry (in-list (cdr phase+names))]
                #:when (string-suffix? (symbol->string (car entry)) "-result?")
                #:unless (eq? (car entry) 'hmm-result?))
      (car entry)))
  (check-equal? (length predicates) (length probes))
  (define kind-predicates (map model-kind-predicate kinds))
  (for ([name (in-list predicates)])
    (define predicate (dynamic-require 'mlpack name))
    (define kind-name (let ([s (symbol->string name)]) (substring s 0 (sub1 (string-length s)))))
    (check-true (predicate (hash-ref fitted kind-name)) kind-name)
    (check-not-false (memq predicate kind-predicates) kind-name)))

(test-case "every kind loads as the model it saved"
  (for ([p (in-list probes)])
    (define m (hash-ref fitted (probe-name p)))
    (check-equal? (observed p (bytes->model (model->bytes m))) (observed p m) (probe-name p))))

(test-case "a loaded model saves to the bytes it was loaded from"
  (for ([p (in-list probes)])
    (define b (model->bytes (hash-ref fitted (probe-name p))))
    (check-equal? (model->bytes (bytes->model b)) b (probe-name p))))

(test-case "every kind saved to a file loads as the model it saved"
  (define dir (make-temporary-directory "rkt-mlpack-kinds-~a"))
  (for ([p (in-list probes)])
    (define m (hash-ref fitted (probe-name p)))
    (define path (build-path dir (string-append (probe-name p) ".model")))
    (save-model m path)
    (check-equal? (file->bytes path) (model->bytes m) (probe-name p))
    (check-equal? (observed p (load-model path)) (observed p m) (probe-name p))))

(test-case "two fits on the same data save to the same bytes"
  (for ([p (in-list probes)])
    (check-equal? (model->bytes ((probe-fit p))) (model->bytes ((probe-fit p))) (probe-name p))))

(define damaged "bytes->model: the model is damaged")

(test-case "every kind refuses a file cut short or with a byte changed"
  (for ([p (in-list probes)])
    (define b (model->bytes (hash-ref fitted (probe-name p))))
    (check-all-refusals
     (append (for/list ([n (in-range (bytes-length b))])
               (cons damaged (lambda () (bytes->model (subbytes b 0 n)))))
             (for/list ([position (in-range 42 (bytes-length b))])
               (define flipped (bytes-copy b))
               (bytes-set! flipped position (bitwise-xor #xFF (bytes-ref b position)))
               (cons damaged (lambda () (bytes->model flipped))))))))

(define float64s (list->host-vector '(1.0)))
(define int64s (list->host-vector '(1) #:dtype 'int64))

(define wrong-values
  (hash 'float64-matrix (list "a float64 host-matrix" float64s)
        'int64-matrix (list "an int64 host-matrix" (list*->host-matrix '((1.0))))
        'float64-vector (list "a float64 host-vector" int64s)
        'int64-vector (list "an int64 host-vector" float64s)
        'flonum (list "a flonum" 1)
        'count (list "an exact integer of at least 0" -1)
        'symbol (list "an interned symbol" "rbf")
        'real (list "a real number" 'x)
        'boolean (list "a boolean" 0)
        'scale (list "#f or a float64 host-vector" int64s)))

(define struct-out-kinds
  '(("kmeans-result" [centroids float64-matrix] [labels int64-vector] [inertia flonum] [n-iter count])
    ("dbscan-result" [labels int64-vector] [core-sample-indices int64-vector])
    ("mean-shift-result" [centroids float64-matrix] [labels int64-vector] [n-iter count])
    ("single-linkage-result" [labels int64-vector] [children int64-matrix] [distances float64-vector])
    ("pca-result" [components float64-matrix]
                  [explained-variance float64-vector]
                  [explained-variance-ratio float64-vector]
                  [singular-values float64-vector]
                  [mean float64-vector]
                  [noise-variance flonum])
    ("tsvd-result" [components float64-matrix]
                   [explained-variance float64-vector]
                   [explained-variance-ratio float64-vector]
                   [singular-values float64-vector])
    ("nmf-result" [components float64-matrix] [reconstruction-err flonum] [n-iter count])
    ("kernel-pca-result" [eigenvalues float64-vector] [eigenvectors float64-matrix])
    ("nystroem-result" [components float64-matrix]
                       [kernel symbol]
                       [gamma flonum]
                       [degree count]
                       [coef0 real])
    ("radical-result" [components float64-matrix] [mixing float64-matrix] [mean float64-vector])
    ("standard-scaler-result" [mean float64-vector] [scale scale] [with-mean boolean])
    ("min-max-scaler-result" [data-min float64-vector]
                             [data-max float64-vector]
                             [scale float64-vector]
                             [min float64-vector])
    ("max-abs-scaler-result" [scale float64-vector])))

(define (exported name . parts)
  (dynamic-require 'mlpack (string->symbol (apply string-append name parts))))

(test-case "a model built by hand saves, and a field of the wrong type is refused by name"
  (for ([entry (in-list struct-out-kinds)])
    (match-define (cons name typed-fields) entry)
    (define fields (map (lambda (field) (symbol->string (car field))) typed-fields))
    (define m (hash-ref fitted name))
    (define field-values (map (lambda (field) ((exported name "-" field) m)) fields))
    (define make (exported name))
    (define p (findf (lambda (candidate) (equal? (probe-name candidate) name)) probes))
    (check-equal? (observed p (bytes->model (model->bytes (apply make field-values))))
                  (observed p m)
                  name)
    (check-all-refusals
     (for/list ([field (in-list fields)]
                [typed (in-list typed-fields)]
                [i (in-naturals)])
       (match-define (list _ type) typed)
       (match-define (list expected wrong) (hash-ref wrong-values type))
       (cons (format "model->bytes: ~a: ~a: expected ~a, got ~e" name field expected wrong)
             (lambda ()
               (model->bytes (apply make
                                    (for/list ([v (in-list field-values)]
                                               [j (in-naturals)])
                                      (if (= i j) wrong v))))))))))
