#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/naive-bayes
         (only-in racket/list last range remove-duplicates)
         (only-in racket/match match-define)
         (only-in racket/promise delay force)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" ask-one ask-twin check-defaults check-relative test-twin))

(define-runtime-path gaussian_nb.py "python/gaussian_nb.py")

(define (load-data)
  (define names '("iris" "wine" "digits"))
  (define (request-for data)
    (hasheq 'ask "rows_and_labels" 'data data))
  (for/hash ([data (in-list names)]
             [loaded (in-list (ask-twin gaussian_nb.py (map request-for names)))])
    (values data loaded)))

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

(define (fit-ours all-data request)
  (match-define (hash* ['data data] ['var-smoothing var-smoothing] ['priors priors]) request)
  (match-define (hash* ['X X] ['y y]) (hash-ref all-data data))
  (gaussian-nb-fit (list*->host-matrix X)
                   y
                   #:priors (and (list? priors) (list->host-vector priors))
                   #:var-smoothing var-smoothing))

(struct answered (request fitted queries theirs))

(define answers
  (delay
    (define all-data (load-data))
    (define asked (requests all-data))
    (for/list ([request (in-list asked)]
               [theirs (in-list (ask-twin gaussian_nb.py asked))])
      (match-define (hash* ['data data]) request)
      (match-define (hash* ['queries queries]) (hash-ref all-data data))
      (answered request (fit-ours all-data request) (list*->host-matrix queries) theirs))))

(define (check-against-scikit-learn check)
  (for ([answer (in-list (force answers))])
    (match-define (answered request fitted queries theirs) answer)
    (with-check-info (['request request]) (check fitted queries theirs))))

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

(test-twin "the probabilities of distant rows are scikit-learn's, whatever they add up to"
  (define rows '((1.0) (1e3) (1e6) (-1e6) (1e9)))
  (define fitted (gaussian-nb-fit (list*->host-matrix '((0) (2) (0) (2))) '(0 0 1 1)))
  (define got (host-matrix->list* (gaussian-nb-predict-proba fitted (list*->host-matrix rows))))
  (check-within got (ask-one gaussian_nb.py (hasheq 'ask "distant" 'rows rows)) 1e-12)
  (check-equal? (last got) '(1.0 1.0)))

(test-twin "every predicted label is scikit-learn's"
  (check-against-scikit-learn (lambda (fitted queries theirs)
                                (check-equal? (gaussian-nb-predict fitted queries)
                                              (hash-ref theirs 'labels)))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults gaussian_nb.py (gaussian-nb-params)))
