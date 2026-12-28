#lang racket/base

(require (only-in mlpack/core exn:fail:mlpack? list*->host-matrix list->host-vector)
         (only-in (submod mlpack/density/private/kernel-density model) kernel-density-result)
         (only-in mlpack/mixture
                  categorical-hmm-result
                  gaussian-hmm-result
                  gaussian-mixture-result
                  gmm-hmm-result)
         (only-in (submod mlpack/naive-bayes/private/gaussian-nb model) gaussian-nb-result)
         (only-in (submod mlpack/neighbors/private/nearest-neighbors model) nearest-neighbors-result)
         (only-in (submod mlpack/tree/private/adaboost-classifier model) adaboost-classifier-result)
         (only-in (submod mlpack/tree/private/decision-tree-classifier model)
                  decision-tree-classifier-result)
         (only-in (submod mlpack/tree/private/decision-tree-regressor model)
                  decision-tree-regressor-result)
         (only-in mlpack/tree/private/flat-tree flat-tree)
         (only-in (submod mlpack/tree/private/forest model)
                  extra-trees-classifier-result
                  extra-trees-regressor-result
                  random-forest-classifier-result
                  random-forest-regressor-result)
         (only-in racket/list list-set)
         (only-in racket/match match match-define match-lambda)
         (only-in racket/string string-prefix?)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/model-probes.rkt" probe-fit probe-name probes))

(struct checked (name make fields values-of))

(define-syntax-parse-rule (checked-types [make:id field:id ...] ...)
  (list (checked 'make
                 make
                 '(field ...)
                 (match-lambda
                   [(make field ...) (list field ...)])) ...))

(define types
  (checked-types
   [decision-tree-classifier-result tree labels]
   [decision-tree-regressor-result tree]
   [random-forest-classifier-result tree labels]
   [random-forest-regressor-result tree labels]
   [extra-trees-classifier-result tree labels]
   [extra-trees-regressor-result tree labels]
   [adaboost-classifier-result tree labels weights]
   [categorical-hmm-result startprob transmat emissionprob converged n-iter log-likelihood]
   [gaussian-hmm-result startprob transmat means covariances converged n-iter log-likelihood]
   [gaussian-mixture-result weights means covariances converged n-iter lower-bound]
   [gmm-hmm-result startprob transmat weights means covariances converged n-iter log-likelihood]
   [gaussian-nb-result labels class-count theta theta-low raw-var epsilon var-smoothing priors]
   [nearest-neighbors-result tree n-samples-fit n-features-in n-neighbors radius]
   [kernel-density-result tree n-samples-fit n-features-in bandwidth kernel rtol]
   [flat-tree
    n-features
    width
    starts
    feature
    left
    right
    n-node-samples
    threshold
    weighted-n-node-samples
    impurity
    value]))

(define (fitted name)
  (match name
    ['flat-tree
     (match-define (decision-tree-regressor-result tree) (fitted 'decision-tree-regressor-result))
     tree]
    [_
     (for/first ([p (in-list probes)]
                 #:when (equal? (probe-name p) (symbol->string name)))
       ((probe-fit p)))]))

(define wrong-values
  (list (cons 'symbol 'a)
        (cons 'false #f)
        (cons 'string "text")
        (cons 'void (void))
        (cons 'vector (list->host-vector '(1.0)))
        (cons 'matrix (list*->host-matrix '((1.0))))
        (cons 'flonum 1.0)))

(define valid
  '((random-forest-regressor-result labels false "a regressor has no labels")
    (extra-trees-regressor-result labels false "a regressor has no labels")
    (categorical-hmm-result converged false "a fit can stop at its limit")
    (categorical-hmm-result log-likelihood flonum "a log-likelihood is any flonum")
    (gaussian-hmm-result converged false "a fit can stop at its limit")
    (gaussian-hmm-result log-likelihood flonum "a log-likelihood is any flonum")
    (gaussian-mixture-result converged false "a fit can stop at its limit")
    (gaussian-mixture-result lower-bound flonum "a mean log density is any flonum")
    (gmm-hmm-result converged false "a fit can stop at its limit")
    (gmm-hmm-result log-likelihood flonum "a log-likelihood is any flonum")
    (gaussian-nb-result epsilon flonum "a variance's added part is a flonum of at least 0")
    (gaussian-nb-result var-smoothing flonum "a smoothing is a flonum of at least 0")
    (gaussian-nb-result priors false "a fit without priors takes the classes' shares")
    (nearest-neighbors-result radius flonum "a radius is a flonum")
    (kernel-density-result bandwidth flonum "a bandwidth is a flonum")
    (kernel-density-result rtol flonum "a tolerance is a flonum from 0 to 1")))

(define (valid? name field kind)
  (for/or ([row (in-list valid)])
    (match-define (list type of value _) row)
    (equal? (list type of value) (list name field kind))))

(define (outcome name make-it)
  (with-handlers ([exn:fail? (lambda (e)
                               (if (and (exn:fail:mlpack? e)
                                        (string-prefix? (exn-message e) (format "~a: " name)))
                                   'refused
                                   (exn-message e)))])
    (make-it)
    'made))

(test-case "a result made by hand with a value of the wrong type in any one field is refused in its type's name"
  (define wrong
    (for*/list ([type (in-list types)]
                [name (in-value (checked-name type))]
                [given (in-value ((checked-values-of type) (fitted name)))]
                [(field i) (in-parallel (checked-fields type) (in-naturals))]
                [wrong (in-list wrong-values)]
                [got (in-value (outcome name
                                        (lambda ()
                                          (apply (checked-make type)
                                                 (list-set given i (cdr wrong))))))]
                #:unless (eq? got (if (valid? name field (car wrong)) 'made 'refused)))
      (list name field (car wrong) got)))
  (check-equal? wrong '()))
