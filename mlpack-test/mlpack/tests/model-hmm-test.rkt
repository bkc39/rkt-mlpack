#lang racket/base

(require mlpack/core
         mlpack/mixture
         (only-in mlpack/model bytes->model model->bytes)
         (only-in racket/list append* append-map)
         (only-in racket/match match match-define match-lambda)
         rackunit
         (only-in "private/hmms.rkt"
                  answers
                  categorical-by-hand
                  categorical-fields-with
                  categorical-problems
                  fields
                  fit-like
                  gaussian-fields-with
                  gaussian-problems
                  mixture-fields-with
                  mixture-problems
                  starts
                  symbols)
         (only-in "private/laws.rkt" check-all-refusals check-refusals)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s sealed)
         (only-in "private/model-laws.rkt" check-reloaded reloaded)
         (only-in "private/model-probes.rkt" ->data))

(define ((observed X lengths) m)
  (define-values (drawn states) (hmm-sample m 30 #:random-state 2))
  (define continued ((fit-like m) X #:warm-start m #:lengths lengths #:n-iter 3))
  (list (fields m) (answers m X lengths) (->data drawn) (->data states) (fields continued)))

(test-case "a saved and loaded fit is the fitted one to the bit, and saves to the same bytes"
  (define with-a-state-never-entered
    (let ([X (symbols 0 1 1 0)])
      (define start (categorical-by-hand '(1 0) '((1 0) (0.5 0.5)) '((0.5 0.5) (0.5 0.5))))
      (list (categorical-hmm-fit X #:warm-start start) X #f)))
  (define fits
    (for/list ([start+X (in-list (starts))])
      (match-define (list start X lengths) start+X)
      (list ((fit-like start) X #:warm-start start #:lengths lengths #:n-iter 4) X lengths)))
  (for ([fit+X (in-list (cons with-a-state-never-entered fits))])
    (match-define (list fitted X lengths) fit+X)
    (check-reloaded (observed X lengths) fitted)
    (check-equal? (model->bytes (reloaded fitted)) (model->bytes fitted))))

(define (matrix-item m)
  `(f64-matrix ,(host-matrix-rows m) ,(host-matrix-cols m) ,@(append* (host-matrix->list* m))))

(define (covariances-items covariances)
  (if (host-matrix? covariances)
      `((u8 0) ,(matrix-item covariances))
      `((u8 1) ,@(listed (map matrix-item covariances)))))

(define (stopping-items converged n-iter log-likelihood)
  `((u8 ,(if converged 1 0)) (count ,n-iter) (f64 ,log-likelihood)))

(define (listed items)
  `((count ,(length items)) ,@items))

(define (items fields #:covariances [forged #f])
  (match fields
    [(list startprob transmat weights means covariances converged n-iter log-likelihood)
     `((str "gmm-hmm-result") ,mlpack-u16s
                              (f64s ,@(host-vector->list startprob))
                              ,(matrix-item transmat)
                              ,(matrix-item weights)
                              ,@(listed (map matrix-item means))
                              (count ,(length covariances))
                              ,@(append-map covariances-items covariances)
                              ,@(stopping-items converged n-iter log-likelihood))]
    [(list startprob transmat means covariances converged n-iter log-likelihood)
     `((str "gaussian-hmm-result") ,mlpack-u16s
                                   (f64s ,@(host-vector->list startprob))
                                   ,(matrix-item transmat)
                                   ,(matrix-item means)
                                   ,@(or forged (covariances-items covariances))
                                   ,@(stopping-items converged n-iter log-likelihood))]
    [(list startprob transmat emissionprob converged n-iter log-likelihood)
     `((str "categorical-hmm-result") ,mlpack-u16s
                                      (f64s ,@(host-vector->list startprob))
                                      ,(matrix-item transmat)
                                      ,(matrix-item emissionprob)
                                      ,@(stopping-items converged n-iter log-likelihood))]))

(test-case "a model made by hand loads as its fields and saves back to its bytes"
  (for ([made (in-list (list (gaussian-fields-with '())
                             (gaussian-fields-with '((covariances (diag (1.0 2.0) (3.0 4.0)))
                                                     (converged #f)
                                                     (log-likelihood -inf.0)))
                             (mixture-fields-with '())
                             (mixture-fields-with '((covariances ((diag (1.0 2.0) (3.0 4.0))
                                                                  (diag (5.0 6.0) (7.0 8.0))))))
                             (categorical-fields-with '())))])
    (define b (sealed (items made)))
    (define m (bytes->model b))
    (check-equal? (fields m) (->data made))
    (check-equal? (model->bytes m) b)))

;; A count of -1 cannot be written.
(define (in-files problems)
  (filter (match-lambda
            [(cons _ overrides) (not (assq 'n-iter overrides))])
          problems))

(test-case "each forged problem is refused with its message on loading"
  (define (refusals name problems fields-with)
    (for/list ([problem (in-list (in-files problems))])
      (match-define (cons message overrides) problem)
      (cons (invalid name message)
            (lambda () (bytes->model (sealed (items (fields-with overrides))))))))
  (check-all-refusals
   (append (refusals "gaussian-hmm-result" gaussian-problems gaussian-fields-with)
           (refusals "gmm-hmm-result" mixture-problems mixture-fields-with)
           (refusals "categorical-hmm-result" categorical-problems categorical-fields-with)))
  (check-refusals [(invalid "gaussian-hmm-result" "covariances" "a kind of 2")
                   (bytes->model (sealed (items (gaussian-fields-with '())
                                                #:covariances '((u8 2)))))]))
