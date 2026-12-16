#lang racket/base

(require (only-in json json-null)
         mlpack/core
         mlpack/decomposition
         (only-in racket/list flatten take)
         (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in "private/twin.rkt" check-close check-defaults check-twin rows-of test-twin))

(define-runtime-path kernels.py "python/kernels.py")

(define datasets '("iris" "wine" "wide"))

(define (matrices)
  (for/hash ([data (in-list datasets)])
    (values data (list*->host-matrix (rows-of kernels.py data)))))

;; A gamma for each that keeps sigmoid away from 1, where only rounding is left.
(define gammas (hash "iris" 1e-2 "wine" 1e-6 "wide" 1e-4))

(define kernel-requests
  (for*/list ([data (in-list datasets)]
              [own? (in-list '(#t #f))]
              [kernel (in-list (if own?
                                   '("linear" "poly" "rbf" "cosine")
                                   '("poly" "rbf" "sigmoid")))])
    (if own?
        (hasheq 'data data 'kernel kernel 'gamma (json-null) 'degree 3 'coef0 1)
        (hasheq 'data data 'kernel kernel 'gamma (hash-ref gammas data) 'degree 2 'coef0 0.5))))

(define (kernel-of request)
  (match-define (hash* ['kernel kernel] ['gamma gamma] ['degree degree] ['coef0 coef0]) request)
  (values (string->symbol kernel) (and (real? gamma) gamma) degree coef0))

(define (requests ask)
  (map (lambda (request) (hash-set request 'ask ask)) kernel-requests))

(test-twin "kernel principal components agree"
  (define Xs (matrices))
  (check-twin kernels.py
              (requests "kernel_pca")
              (lambda (request theirs)
                (match-define (hash* ['eigenvalues their-values]
                                     ['eigenvectors their-vectors]
                                     ['scores their-scores])
                  theirs)
                (define-values (kernel gamma degree coef0) (kernel-of request))
                (define-values (fit scores)
                  (kernel-pca-fit-transform (hash-ref Xs (hash-ref request 'data))
                                            #:n-components 2
                                            #:kernel kernel
                                            #:gamma gamma
                                            #:degree degree
                                            #:coef0 coef0))
                (match-define (kernel-pca-result eigenvalues eigenvectors) fit)
                (check-close (host-vector->list eigenvalues) their-values)
                (check-close (host-matrix->list* eigenvectors) their-vectors)
                ;; A score rounds as the greatest ones do.
                (define greatest (apply max (map abs (flatten their-scores))))
                (define (shares table)
                  (for/list ([row (in-list table)])
                    (map (lambda (score) (/ score greatest)) row)))
                (check-close (shares (host-matrix->list* scores)) (shares their-scores)))))

(define (products features)
  (for/list ([a (in-list features)])
    (for/list ([b (in-list features)])
      (for/sum ([x (in-list a)] [y (in-list b)]) (* x y)))))

(test-twin "Nystroem features from the same components have the same products"
  (define Xs (matrices))
  (check-twin
   kernels.py
   (requests "nystroem")
   (lambda (request theirs)
     (match-define (hash* ['components components] ['features their-features]) theirs)
     (define-values (kernel gamma degree coef0) (kernel-of request))
     (define X (hash-ref Xs (hash-ref request 'data)))
     (define fit
       (nystroem-result (list*->host-matrix components)
                        kernel
                        (or gamma (/ 1.0 (host-matrix-cols X)))
                        degree
                        coef0))
     (define features (host-matrix->list* (nystroem-transform fit X)))
     ;; Where the components' kernel is singular, mlpack keeps what
     ;; scikit-learn drops: the square root of the rounding.
     (check-close (products (take features 40)) (products (take their-features 40)) 1e-6))))

(test-twin "the defaults are scikit-learn's"
  (check-defaults kernels.py (kernel-pca-params) (hasheq 'of "kernel-pca"))
  ;; It shows no degree or coef0 of its own, and draws the components at random.
  (define ours
    (for/hasheq ([key (in-list '(n-components kernel gamma))])
      (values key (hash-ref (nystroem-params) key))))
  (check-defaults kernels.py ours (hasheq 'of "nystroem")))
