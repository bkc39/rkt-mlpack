#lang racket/base

(require mlpack/core
         mlpack/decomposition
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         rackunit
         (only-in "private/laws.rkt" noise)
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path nmf.py "python/nmf.py")

(define datasets '("iris" "wine" "digits" "wide"))

(define n-components 3)

(test-twin "the same start gives the same factors"
  (define matrices
    (for/hash ([data (in-list datasets)])
      (values data (list*->host-matrix (rows-of nmf.py data)))))
  (define (start data)
    (define X (hash-ref matrices data))
    (list (noise (host-matrix-rows X) n-components) (noise n-components (host-matrix-cols X))))
  (check-twin nmf.py
              (for*/list ([data (in-list datasets)]
                          [loss (in-list '("frobenius" "kullback-leibler"))]
                          [limits (in-list '((1 0) (40 0) (200 1e-4)))])
                (match-define (list max-iter tol) limits)
                (match-define (list scores components) (map host-matrix->list* (start data)))
                (hasheq 'ask "fit"
                        'data data
                        'beta-loss loss
                        'max-iter max-iter
                        'tol tol
                        'scores scores
                        'components components))
              (lambda (request theirs)
                (match-define (hash* ['data data] ['beta-loss loss] ['max-iter max-iter] ['tol tol])
                  request)
                (match-define (hash* ['components their-components]
                                     ['scores their-scores]
                                     ['reconstruction-err their-err]
                                     ['n-iter their-n-iter])
                  theirs)
                (define-values (fit scores)
                  (nmf-fit-transform (hash-ref matrices data)
                                     #:n-components n-components
                                     #:init (start data)
                                     #:beta-loss (string->symbol loss)
                                     #:tol tol
                                     #:max-iter max-iter))
                (match-define (nmf-result components err n-iter) fit)
                (check-close (host-matrix->list* components) their-components)
                (check-close (host-matrix->list* scores) their-scores)
                (check-within err their-err (* 1e-9 (max 1.0 their-err)))
                (check-equal? n-iter their-n-iter))))

(test-twin "the limits have scikit-learn's defaults"
  (check-defaults nmf.py
                  (for/hasheq ([key (in-list '(beta-loss tol max-iter))])
                    (values key (hash-ref (nmf-params) key)))))

(test-twin "the defaults fit as well as scikit-learn's multiplicative updates"
  (check-twin nmf.py
              (for/list ([data (in-list datasets)])
                (hasheq 'ask "error" 'data data))
              (lambda (request theirs)
                (define X (list*->host-matrix (rows-of nmf.py (hash-ref request 'data))))
                (define ours (nmf-result-reconstruction-err (nmf-fit X #:n-components 10)))
                (check-true (<= ours (* 1.1 theirs)) (format "~a against ~a" ours theirs)))))
