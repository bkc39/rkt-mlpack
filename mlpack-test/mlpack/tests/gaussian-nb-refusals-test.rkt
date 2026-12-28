#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/native most-threads)
         mlpack/naive-bayes
         (only-in racket/list append* make-list)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-refusals cycle floats noise))

(define (column . values)
  (list*->host-matrix (map list values)))

(define (class-priors fitted)
  (host-vector->list (gaussian-nb-result-class-prior fitted)))

(test-case "a class with a prior of 0 is never predicted"
  (define fitted (gaussian-nb-fit (column 0 1 3 4) '(a a b b) #:priors (floats 0.0 1.0)))
  (define asked (column 0 0.5 1 4))
  (check-equal? (gaussian-nb-predict fitted asked) '(b b b b))
  (check-equal? (host-matrix->list* (gaussian-nb-predict-proba fitted asked))
                (make-list 4 '(0.0 1.0)))
  (define whole-numbers
    (gaussian-nb-fit (column 0 1 3 4) '(a a b b) #:priors (list->host-vector '(1 0))))
  (check-equal? (class-priors whole-numbers) '(1.0 0.0))
  (check-equal? (gaussian-nb-predict whole-numbers asked) '(a a a a)))

(define four (column 0 1 3 4))

(define (fit-with-priors . priors)
  (gaussian-nb-fit four '(a a b b) #:priors (apply floats priors)))

(test-case "priors are accepted within scikit-learn's tolerance of a sum of 1"
  (check-equal? (class-priors (fit-with-priors 0.5 0.50001)) '(0.5 0.50001))
  (check-equal? (class-priors (fit-with-priors 0.5 0.49999)) '(0.5 0.49999))
  (check-refusals ["gaussian-nb-fit: priors: expected a sum of 1, got 1.0000200000000001"
                   (fit-with-priors 0.5 0.50002)]
                  ["gaussian-nb-fit: priors: expected a sum of 1, got 0.99998"
                   (fit-with-priors 0.5 0.49998)]))

(define predictions
  (list (cons 'gaussian-nb-predict gaussian-nb-predict)
        (cons 'gaussian-nb-predict-proba gaussian-nb-predict-proba)))

(test-case "values that are not finite are refused by row and column"
  (define fitted (gaussian-nb-fit (list*->host-matrix '((0 1) (1 5) (3 2) (4 4))) '(a a b b)))
  (check-all-refusals
   (for*/list ([value (in-list '(+nan.0 +inf.0 -inf.0))]
               [X (in-value (list*->host-matrix `((0 1) (1 5) (3 ,value) (4 4))))]
               [procedure (in-list (cons (cons 'gaussian-nb-fit
                                               (lambda (_ rows) (gaussian-nb-fit rows '(a a b b))))
                                         predictions))])
     (match-define (cons who call) procedure)
     (cons (format "~a: X: expected finite values, got ~a at row 2, column 1" who value)
           (lambda () (call fitted X))))))

(define (label-refusal shown)
  (string-append "gaussian-nb-fit: y: expected an int64 host-vector, or a list of exact integers, "
                 "strings or symbols, got "
                 shown))

(test-case "what cannot be fitted is refused"
  (define y '(a a b b))
  (check-refusals ["gaussian-nb-fit: X: expected a host-matrix, got 5" (gaussian-nb-fit 5 y)]
                  [(label-refusal "'(1.0 1.0 2.0 2.0)") (gaussian-nb-fit four '(1.0 1.0 2.0 2.0))]
                  [(label-refusal "'(a \"a\" b b)") (gaussian-nb-fit four '(a "a" b b))]
                  [(label-refusal "'()") (gaussian-nb-fit four '())]
                  [(label-refusal "'a") (gaussian-nb-fit four 'a)]
                  [(label-refusal (format "~e" (floats 0.0 0.0 1.0 1.0)))
                   (gaussian-nb-fit four (floats 0.0 0.0 1.0 1.0))]
                  ["gaussian-nb-fit: y: expected 4 elements, got 3" (gaussian-nb-fit four '(a a b))]
                  ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got -1e-9"
                   (gaussian-nb-fit four y #:var-smoothing -1e-9)]
                  ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got +inf.0"
                   (gaussian-nb-fit four y #:var-smoothing +inf.0)]
                  ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got +nan.0"
                   (gaussian-nb-fit four y #:var-smoothing +nan.0)]
                  ["gaussian-nb-fit: priors: expected a host-vector, got '(0.5 0.5)"
                   (gaussian-nb-fit four y #:priors '(0.5 0.5))]
                  ["gaussian-nb-fit: priors: expected 2 elements, got 3"
                   (fit-with-priors 0.25 0.25 0.5)]
                  ["gaussian-nb-fit: priors: expected finite values, got +nan.0 at element 1"
                   (fit-with-priors 1.0 +nan.0)]
                  ["gaussian-nb-fit: priors: expected finite values, got +inf.0 at element 0"
                   (fit-with-priors +inf.0 0.5)]
                  ["gaussian-nb-fit: priors: expected values of at least 0, got -0.5 at element 1"
                   (fit-with-priors 1.5 -0.5)]
                  ["gaussian-nb-fit: X: the values are too large for their squares"
                   (gaussian-nb-fit (column 0 1e200 3 4) y)]
                  ["gaussian-nb-fit: X: the values are too large for their squares"
                   (gaussian-nb-fit (column 1.7e308 1.7e308 3 4) y)]
                  ["gaussian-nb-fit: var-smoothing: the value is too large for the variances of X"
                   (gaussian-nb-fit (column 0 20 0 20) y #:var-smoothing 1e308)]
                  ["gaussian-nb-fit: var-smoothing: the value is too large for the variances of X"
                   (gaussian-nb-fit (column -9e153 9e153) '(a a) #:var-smoothing 1.5)]))

(define (variance-refusal place class)
  (format "gaussian-nb-fit: X: column ~a has too little variance in class ~a, even with var-smoothing"
          place
          class))

(test-case "a variance of 0 and one too small to divide by are refused in the same words"
  (check-refusals
   [(variance-refusal 0 "'a") (gaussian-nb-fit (column 7) '(a))]
   [(variance-refusal 0 "\"a\"")
    (gaussian-nb-fit (list*->host-matrix '((5 1) (5 1) (5 1))) '("b" "a" "a"))]
   [(variance-refusal 1 "3")
    (gaussian-nb-fit (list*->host-matrix '((0 1) (1 2) (0 5) (1 5) (2 5)))
                     '(1 1 3 3 3)
                     #:var-smoothing 0)]
   [(variance-refusal 0 "'a")
    (gaussian-nb-fit (column 1e-155 3e-155 2e-155 7e-155) '(a a b b) #:var-smoothing 0)]))

(test-case "a model, rows or a width that do not fit are refused"
  (define fitted (gaussian-nb-fit (list*->host-matrix '((0 1) (1 5) (3 2) (4 4))) '(a a b b)))
  (check-all-refusals (append* (for/list ([procedure (in-list predictions)])
                                 (match-define (cons who predict) procedure)
                                 (define (refusal text)
                                   (format "~a: ~a" who text))
                                 (list (cons (refusal "result: expected a gaussian-nb-result, got 5")
                                             (lambda () (predict 5 four)))
                                       (cons (refusal "X: expected a host-matrix, got '((0 1))")
                                             (lambda () (predict fitted '((0 1)))))
                                       (cons (refusal "X: expected 2 columns, got 1")
                                             (lambda () (predict fitted (column 0))))
                                       (cons (refusal "X: expected 2 columns, got 3")
                                             (lambda ()
                                               (predict fitted (list*->host-matrix '((0 1 2)))))))))))

(define many-threads (min 8 most-threads))

(define (on-threads threads thunk)
  (parameterize ([current-thread-count threads])
    (thunk)))

(test-case "the first row too far from every class is named, whatever the threads"
  ;; Wide enough for eight threads.
  (define cols 45)
  (define fitted (gaussian-nb-fit (noise 40 cols) (cycle 40 'a 'b)))
  (define near (make-list cols 0.5))
  (define beyond (make-list cols 1e200))
  (define (among far)
    (list*->host-matrix (for/list ([row (in-range 2000)])
                          (if (memv row far) beyond near))))
  (check-all-refusals (for*/list ([threads (in-list (list 1 many-threads))]
                                  [procedure (in-list predictions)]
                                  [far (in-list '((0) (0 1) (255 256) (700 1999)))])
                        (match-define (cons who predict) procedure)
                        (match-define (cons first-row _) far)
                        (define X (among far))
                        (cons (format "~a: X: row ~a is too far from every class" who first-row)
                              (lambda () (on-threads threads (lambda () (predict fitted X))))))))
