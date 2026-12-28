#lang racket/base

(require mlpack
         mlpack/extras
         (only-in mlpack/naive-bayes/private/gaussian-nb gaussian-nb-result-raw-var)
         (only-in racket/list append* filter-not last)
         (only-in racket/match match match-define)
         (only-in racket/math sqr)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/model-probes.rkt" ->data)
         (only-in "private/nb-batches.rkt" batch-fits)
         (only-in "private/twin.rkt" ask-twin check-relative test-twin widest-gap))

(define-runtime-path gaussian_nb_partial_fit.py "python/gaussian_nb_partial_fit.py")

(define (requests-for #:data names #:var-smoothing smoothings #:weighted [weighted '(#f)])
  (for*/list ([data (in-list names)]
              [order (in-list '("as they are" "shuffled"))]
              [batches (in-list '(2 4 "tens"))]
              [weighted? (in-list weighted)]
              [var-smoothing (in-list smoothings)])
    (hasheq 'data data
            'order order
            'batches batches
            'weighted weighted?
            'var-smoothing var-smoothing)))

(define (ask function requests)
  (ask-twin gaussian_nb_partial_fit.py
            (for/list ([request (in-list requests)])
              (hash-set request 'ask function))))

;; Calls check with the arranged data and scikit-learn's answer to each request.
(define (check-against function requests check)
  (for ([request (in-list requests)]
        [data (in-list (ask "batches" requests))]
        [theirs (in-list (ask function requests))])
    (with-check-info (['request request]) (check request data theirs))))

;; The rows in their order, in batches of 10, bring one row of a class at first, whose
;; variance of 0 is refused without smoothing.
(define (starts-with-one-row? request)
  (match request
    [(hash* ['data "wine"] ['order "as they are"] ['batches "tens"]) #t]
    [_ #f]))

(define (our-fits request data)
  (match-define (hash* ['X X] ['y y] ['weights weights] ['ends ends]) data)
  (batch-fits X
              y
              ends
              #:weights (and (list? weights) weights)
              #:var-smoothing (hash-ref request 'var-smoothing)))

;; scikit-learn gives one row of a class with a weight the square of its mean's rounding
;; for a variance, where ours is 0.
(define (square-of-rounding mean)
  (sqr (* (expt 2.0 -51) mean)))

(define (check-state ours var theirs count-tolerance)
  (match-define (hash* ['classes classes]
                       ['class-count class-count]
                       ['class-prior class-prior]
                       ['theta theta]
                       ['var their-var])
    theirs)
  (check-equal? (gaussian-nb-result-classes ours) classes)
  (check-relative (->data (gaussian-nb-result-class-count ours)) class-count count-tolerance)
  (check-relative (->data (gaussian-nb-result-class-prior ours)) class-prior 1e-12)
  (check-relative (->data (gaussian-nb-result-theta ours)) theta 1e-12)
  (for ([got (in-list (append* (->data var)))]
        [want (in-list (append* their-var))]
        [mean (in-list (append* theta))])
    (check-within got want (+ (* 1e-12 want) (square-of-rounding mean)))))

(test-twin "the last batch leaves scikit-learn's fit of all rows"
  (define unsmoothed (requests-for #:data '("iris" "wine") #:var-smoothing '(0)))
  (check-against
   "fitted"
   (append (filter-not starts-with-one-row? unsmoothed)
           (requests-for #:data '("iris" "wine" "digits") #:var-smoothing '(1e-9 1e-2)))
   (lambda (request data theirs)
     (match-define (hash* ['X X] ['queries queries]) data)
     (match-define (hash* ['epsilon epsilon] ['probabilities probabilities] ['labels labels]) theirs)
     (define ours (last (our-fits request data)))
     (check-state ours (gaussian-nb-result-var ours) theirs 0)
     (check-relative (list (gaussian-nb-result-epsilon ours)) (list epsilon) 1e-12)
     (check-within (->data (gaussian-nb-predict-proba ours (list*->host-matrix queries)))
                   probabilities
                   1e-9)
     (check-equal? (gaussian-nb-predict ours (list*->host-matrix X)) labels))))

(test-twin "every batch leaves the state of scikit-learn's partial_fit without smoothing"
  (check-against
   "continued"
   (requests-for #:data '("iris" "wine") #:var-smoothing '(0) #:weighted '(#f #t))
   (lambda (request data theirs)
     (define ours (our-fits (hash-set request 'var-smoothing 1e-9) data))
     (check-equal? (length ours) (length theirs))
     (for ([our-state (in-list ours)]
           [their-state (in-list theirs)])
       (check-state our-state (gaussian-nb-result-raw-var our-state) their-state 1e-12)))))

(test-twin "with smoothing scikit-learn's partial_fit still differs from its own fit"
  (define request
    (hasheq 'data "wine" 'order "shuffled" 'batches "tens" 'weighted #f 'var-smoothing 1e-2))
  (match-define (list in-one) (ask "fitted" (list request)))
  (match-define (list states) (ask "continued" (list request)))
  (define (variances state)
    (append* (hash-ref state 'var)))
  (define ratios (map / (variances (last states)) (variances in-one)))
  (check > (widest-gap ratios (map (lambda (_) 1.0) ratios)) 1e-2))
