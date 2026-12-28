#lang racket/base

(require (only-in json json-null read-json write-json)
         (only-in racket/list flatten take)
         (only-in racket/match == match match-define)
         (only-in racket/math infinite?)
         (only-in racket/port with-input-from-string with-output-to-string)
         (only-in racket/string string-replace)
         (only-in racket/system system*)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define)

(provide ask-one
         ask-twin
         check-close
         check-defaults
         check-near-largest
         check-relative
         check-twin
         largest
         rows-of
         same-rounding?
         test-twin
         widest-gap)

;; The Nix check and shell set this to a Python with scikit-learn.
(define python (getenv "MLPACK_TWIN_PYTHON"))

;; On arm64, scikit-learn's compiler fuses some products with their sums, so there
;; a distance equal to a limit can fall on the other side.
(define same-rounding? (eq? (system-type 'arch) 'x86_64))

;; Its OpenMP loops are far slower on a busy machine than on one thread.
(define twin-environment
  (let ([environment (environment-variables-copy (current-environment-variables))])
    (environment-variables-set! environment #"OMP_NUM_THREADS" #"1")
    environment))

(define (ask-twin script requests)
  (define answered? #f)
  (define answers
    (with-output-to-string (lambda ()
                             (with-input-from-string
                              (with-output-to-string (lambda () (write-json requests)))
                              (lambda ()
                                (parameterize ([current-environment-variables twin-environment])
                                  (set! answered? (system* python (path->string script)))))))))
  (unless answered?
    (error 'ask-twin "~a failed" script))
  (with-input-from-string answers read-json))

(define (ask-one script request)
  (match-define (list answer) (ask-twin script (list request)))
  answer)

;; Asks every request at once, then calls check with each one and its answer.
(define (check-twin script requests check)
  (for ([request (in-list requests)]
        [theirs (in-list (ask-twin script requests))])
    (with-check-info (['request request]) (check request theirs))))

(define (rows-of script data)
  (hash-ref (ask-one script (hasheq 'ask "rows" 'data data)) 'rows))

(define (check-close got want [tolerance 1e-9])
  (check-equal? (length got) (length want))
  (for ([g (in-list got)]
        [w (in-list want)])
    (cond
      [(list? g) (check-close g w tolerance)]
      [(and (flonum? w) (infinite? w)) (check-equal? g w)]
      [else (check-within g w (* tolerance (max 1.0 (abs w))))])))

(define (check-relative got want tolerance)
  (check-equal? (length got) (length want))
  (for ([g (in-list got)]
        [w (in-list want)])
    (if (list? g)
        (check-relative g w tolerance)
        (check-within g w (* tolerance (abs w))))))

;; Within tolerance times the largest absolute value wanted: where a value can
;; cancel to nearly 0, check-relative asks too much of it.
(define (check-near-largest got want tolerance)
  (define wanted (flatten want))
  (define scale (apply max (map abs wanted)))
  (check-equal? (length (flatten got)) (length wanted))
  (for ([g (in-list (flatten got))]
        [w (in-list wanted)])
    (check-within g w (* tolerance scale))))

(define (largest k xs)
  (define ranked
    (sort (for/list ([x (in-list xs)]
                     [j (in-naturals)])
            (cons x j))
          >
          #:key car))
  (sort (map cdr (take ranked k)) <))

(define (widest-gap xs ys)
  (for/fold ([gap 0.0])
            ([x (in-list xs)]
             [y (in-list ys)])
    (max gap (abs (- x y)))))

(define (racket-name key)
  (string->symbol (string-replace (symbol->string key) "_" "-")))

;; scikit-learn's None is #f here, and JSON's null.
(define (racket-value value)
  (match value
    [(? string?) (string->symbol value)]
    [(== (json-null)) #f]
    [_ value]))

(define (check-defaults script params [request (hasheq)])
  (define theirs
    (for/hasheq ([(key value) (in-hash (ask-one script (hash-set request 'ask "params")))])
      (values (racket-name key) (racket-value value))))
  (for ([(key value) (in-hash params)]
        #:unless (eq? key 'random-state))
    (check-equal? value (hash-ref theirs key) (symbol->string key))))

(define-syntax-parse-rule (test-twin name:expr body:expr ...+)
  (if python
      (test-case name
        body ...)
      (printf "skipped without MLPACK_TWIN_PYTHON: ~a\n" name)))
