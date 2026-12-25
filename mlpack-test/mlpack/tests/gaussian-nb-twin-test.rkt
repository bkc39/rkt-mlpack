#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/naive-bayes
         (only-in racket/list range remove-duplicates)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one check-defaults check-relative check-twin test-twin))

(define-runtime-path gaussian_nb.py "python/gaussian_nb.py")

(define (load-data)
  (for/hash ([data (in-list '("iris" "wine" "digits"))])
    (values data (ask-one gaussian_nb.py (hasheq 'ask "rows_and_labels" 'data data)))))

(define (rising classes)
  (define weights (range 1 (add1 classes)))
  (for/list ([w (in-list weights)])
    (/ w (apply + weights) 1.0)))

(define (requests all-data)
  (for*/list ([(data loaded) (in-hash all-data)]
              [var-smoothing (in-list '(1e-9 1e-2))]
              [priors (in-list (list (json-null)
                                     (rising (length (remove-duplicates (hash-ref loaded 'y))))))])
    (hasheq 'ask "classify" 'data data 'var-smoothing var-smoothing 'priors priors)))

(define (check-against-scikit-learn check)
  (define all-data (load-data))
  (check-twin gaussian_nb.py
              (requests all-data)
              (lambda (request theirs)
                (match-define (hash* ['data data] ['var-smoothing var-smoothing] ['priors priors])
                  request)
                (match-define (hash* ['X X] ['y y] ['queries queries]) (hash-ref all-data data))
                (define fitted
                  (gaussian-nb-fit (list*->host-matrix X)
                                   y
                                   #:priors (and (list? priors) (list->host-vector priors))
                                   #:var-smoothing var-smoothing))
                (check fitted (list*->host-matrix queries) theirs))))

(test-twin "means, variances and epsilon are scikit-learn's"
  (check-against-scikit-learn
   (lambda (fitted _queries theirs)
     (match-define (hash* ['theta theta] ['var var] ['epsilon epsilon]) theirs)
     (check-relative (host-matrix->list* (gaussian-nb-result-theta fitted)) theta 1e-12)
     (check-relative (host-matrix->list* (gaussian-nb-result-var fitted)) var 1e-12)
     (check-relative (list (gaussian-nb-result-epsilon fitted)) (list epsilon) 1e-12))))

(test-twin "counts and priors are scikit-learn's"
  (check-against-scikit-learn
   (lambda (fitted _queries theirs)
     (match-define (hash* ['class-count class-count] ['class-prior class-prior]) theirs)
     (check-equal? (host-vector->list (gaussian-nb-result-class-count fitted)) class-count)
     (check-relative (host-vector->list (gaussian-nb-result-class-prior fitted)) class-prior 1e-15))))

(test-twin "probabilities are scikit-learn's"
  (check-against-scikit-learn (lambda (fitted queries theirs)
                                (check-within (host-matrix->list* (gaussian-nb-predict-proba fitted
                                                                                             queries))
                                              (hash-ref theirs 'probabilities)
                                              1e-9))))

(test-twin "every predicted label is scikit-learn's"
  (check-against-scikit-learn (lambda (fitted queries theirs)
                                (check-equal? (gaussian-nb-predict fitted queries)
                                              (hash-ref theirs 'labels)))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults gaussian_nb.py (gaussian-nb-params)))
