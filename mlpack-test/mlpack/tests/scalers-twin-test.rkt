#lang racket/base

(require mlpack/core
         mlpack/preprocessing
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path scalers.py "python/scalers.py")

(define datasets '("iris" "wine" "digits" "blobs"))

;; check gets a data set's rows and the rows fitted, and scikit-learn's answer.
(define (check-scaler scaler options-list check)
  (define rows
    (for/hash ([data (in-list datasets)])
      (values data (rows-of scalers.py data))))
  (check-twin scalers.py
              (for*/list ([data (in-list datasets)]
                          [options (in-list options-list)])
                (hasheq 'ask "scale" 'scaler scaler 'data data 'options options))
              (lambda (request theirs)
                (match-define (hash* ['data data] ['options options]) request)
                (define all (hash-ref rows data))
                (define even
                  (for/list ([row (in-list all)]
                             [i (in-naturals)]
                             #:when (even? i))
                    row))
                (check (list*->host-matrix even) (list*->host-matrix all) options theirs))))

(define (check-answer theirs fitted scaled restored)
  (match-define (hash* ['fitted their-fitted] ['scaled their-scaled] ['restored their-restored])
    theirs)
  (for ([ours (in-list fitted)]
        [want (in-list their-fitted)]
        #:when ours)
    (check-close (host-vector->list ours) want 1e-12))
  (check-close (host-matrix->list* scaled) their-scaled 1e-11)
  (check-close (host-matrix->list* restored) their-restored 1e-11))

(test-twin "standard scalers agree"
  (check-scaler
   "standard"
   (for*/list ([with-mean (in-list '(#t #f))]
               [with-std (in-list '(#t #f))])
     (hasheq 'with-mean with-mean 'with-std with-std))
   (lambda (even all options theirs)
     (match-define (hash* ['with-mean with-mean] ['with-std with-std]) options)
     (define fit (standard-scaler-fit even #:with-mean with-mean #:with-std with-std))
     (match-define (standard-scaler-result mean scale) fit)
     (define scaled (standard-scaler-transform fit all))
     (check-answer theirs (list mean scale) scaled (standard-scaler-inverse-transform fit scaled)))))

(test-twin "min-max scalers agree"
  (check-scaler "min-max"
                (for/list ([feature-range (in-list '((0 1) (-2.5 4)))])
                  (hasheq 'feature-range feature-range))
                (lambda (even all options theirs)
                  (define fit
                    (min-max-scaler-fit even #:feature-range (hash-ref options 'feature-range)))
                  (match-define (min-max-scaler-result data-min data-max scale min) fit)
                  (define scaled (min-max-scaler-transform fit all))
                  (check-answer theirs
                                (list data-min data-max scale min)
                                scaled
                                (min-max-scaler-inverse-transform fit scaled)))))

(test-twin "max-abs scalers agree"
  (check-scaler "max-abs"
                (list (hasheq))
                (lambda (even all _ theirs)
                  (define fit (max-abs-scaler-fit even))
                  (define scaled (max-abs-scaler-transform fit all))
                  (check-answer theirs
                                (list (max-abs-scaler-result-scale fit))
                                scaled
                                (max-abs-scaler-inverse-transform fit scaled)))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults scalers.py (standard-scaler-params) (hasheq 'scaler "standard"))
  (check-defaults scalers.py (min-max-scaler-params) (hasheq 'scaler "min-max")))
