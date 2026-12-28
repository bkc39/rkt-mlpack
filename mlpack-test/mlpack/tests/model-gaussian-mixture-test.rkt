#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in mlpack/model bytes->model model->bytes)
         (only-in racket/list append*)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-refusals noise)
         (only-in "private/mixtures.rkt" by-hand fields fields-with predictions problems two-groups)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s sealed)
         (only-in "private/model-laws.rkt" check-reloaded reloaded)
         (only-in "private/model-probes.rkt" ->data))

(define ((observed X) m)
  (define-values (rows components) (gaussian-mixture-sample m 30 #:random-state 2))
  (define continued (gaussian-mixture-fit X #:warm-start m #:max-iter 3))
  (list (fields m) (predictions m X) (->data rows) (->data components) (fields continued)))

(test-case "a saved and loaded fit is the fitted one to the bit, and saves to the same bytes"
  (define X (noise 60 3 #:seed 4))
  (define full (gaussian-mixture-fit X #:n-components 3))
  (define diagonal (gaussian-mixture-fit X #:n-components 3 #:covariance-type 'diag #:max-iter 2))
  (define with-a-weight-of-0
    (gaussian-mixture-fit two-groups
                          #:warm-start (by-hand 'full '(1/2 1/2) '((6) (10000)) '(((1)) ((1))))))
  (check-equal? (->data (gaussian-mixture-result-weights with-a-weight-of-0)) '(1.0 0.0))
  (for ([fitted (in-list (list full diagonal with-a-weight-of-0))]
        [samples (in-list (list X X two-groups))])
    (check-reloaded (observed samples) fitted)
    (check-equal? (model->bytes (reloaded fitted)) (model->bytes fitted))))

(define (matrix-item m)
  `(f64-matrix ,(host-matrix-rows m) ,(host-matrix-cols m) ,@(append* (host-matrix->list* m))))

(define (covariances-items covariances)
  (if (host-matrix? covariances)
      `((u8 0) ,(matrix-item covariances))
      `((u8 1) (count ,(length covariances)) ,@(map matrix-item covariances))))

(define (items overrides #:covariances [forged #f])
  (match-define (list weights means covariances converged n-iter lower-bound) (fields-with overrides))
  `((str "gaussian-mixture-result") ,mlpack-u16s
                                    (f64s ,@(host-vector->list weights))
                                    ,(matrix-item means)
                                    ,@(or forged (covariances-items covariances))
                                    (u8 ,(if converged 1 0))
                                    (count ,n-iter)
                                    (f64 ,lower-bound)))

(test-case "a fit made by hand loads as its fields and saves back to its bytes"
  (for ([overrides (in-list '(() ((covariances (diag (1.0 2.0) (3.0 4.0))) (converged #f)
                                                                           (lower-bound -inf.0))))])
    (define b (sealed (items overrides)))
    (define m (bytes->model b))
    (check-equal? (fields m) (->data (fields-with overrides)))
    (check-equal? (model->bytes m) b)))

(test-case "each forged problem is refused with its message on loading"
  (check-all-refusals (for/list ([problem (in-list problems)])
                        (match-define (cons message overrides) problem)
                        (cons (invalid "gaussian-mixture-result" message)
                              (lambda () (bytes->model (sealed (items overrides))))))))

(test-case "a file whose covariances are of no known kind is refused"
  (check-refusals [(invalid "gaussian-mixture-result" "covariances" "a kind of 2")
                   (bytes->model (sealed (items '() #:covariances '((u8 2)))))]))
