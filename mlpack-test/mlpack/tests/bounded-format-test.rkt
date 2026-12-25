#lang racket/base

(require (only-in datasets/core dataset-table)
         mlpack
         (only-in mlpack/core/private/bounded-format bounded-format written)
         (only-in mlpack/table table->host-matrix)
         (only-in racket/list make-list range)
         (only-in racket/string string-prefix?)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/laws.rkt" check-refusals))

(define printed 0)

(struct mark ()
  #:property prop:custom-write
  (lambda (_mark port _mode)
    (set! printed (add1 printed))
    (write-string "mark" port)))

(struct streamed (count)
  #:property prop:custom-write
  (lambda (v port _mode)
    (for ([_ (in-range (streamed-count v))])
      (set! printed (add1 printed))
      (write-string "part " port))))

(struct printing-parts (parts)
  #:property prop:custom-write
  (lambda (v port mode)
    (for ([part (in-list (printing-parts-parts v))])
      (print part port (if (eqv? mode 1) 1 0)))))

(struct point (x y) #:transparent) ;; noqa

(define many 100000)

(define (marks)
  (for/list ([_ (in-range many)])
    (mark)))

(define (parts-printed thunk)
  (set! printed 0)
  (thunk)
  printed)

(define (large-values)
  (define parts (marks))
  (hash "a list" parts
        "a vector" (list->vector parts)
        "a mutable vector in a box" (box (apply vector parts))
        "a hash" (for/hasheq ([part (in-list parts)])
                   (values part part))
        "a mutable hash" (make-hash (map cons parts parts))
        "nested pairs" (for/fold ([nested '()]) ([part (in-list parts)])
                         (list part nested))
        "a transparent structure" (point 1 parts)
        "a structure that prints its parts" (printing-parts parts)
        "a structure that writes for itself" (streamed many)
        "a list of structures that write for themselves" (for/list ([_ (in-range 100)])
                                                           (streamed many))))

(test-case "a refusal prints a bounded number of its value's parts"
  (for ([(name v) (in-hash (large-values))])
    (define count (parts-printed (lambda () (bounded-format "got ~e" v))))
    (check-true (< 0 count 2000) (format "~a: ~a parts printed" name count))))

(define-syntax-parse-rule (check-bounded-refusals v:id call:expr ...)
  (for ([v (in-list (list (marks) (streamed many)))])
    (check-true
     (< 0
        (parts-printed (lambda () (check-exn exn:fail:mlpack? (lambda () call) (format "~a" 'call))))
        2000)
     (format "~a" 'call)) ...))

(test-case "every kind of refusal prints a bounded number of its value's parts"
  (define X (list*->host-matrix '((0 0) (0 1) (5 5) (5 6))))
  (define table (dataset-table '("x") '(#(1)) #:info (hash "name" "small")))
  (check-bounded-refusals v
                          (kmeans-fit X #:n-clusters v)
                          (kmeans-fit X #:n-clusters 2 #:params v)
                          (kmeans-params (hash v 1))
                          (pca-transform v X)
                          (mean-shift-fit X #:bandwidth v)
                          (kernel-density-fit X #:kernel v)
                          (nmf-fit X #:n-components 1 #:solver v)
                          (random-forest-classifier-fit X v)
                          (random-forest-classifier-fit X '(0 0 1 1) #:max-features v)
                          (model->bytes v)
                          (host-matrix-ref X v 0)
                          (list*->host-matrix (list (list v)))
                          (list->host-vector (list v) #:dtype 'int64)
                          (table->host-matrix v)
                          (table->host-matrix table #:columns v)
                          (current-thread-count v)
                          (let-result ([(labels) v])
                            labels)))

(define (shared-list)
  (define part (list 1 2))
  (list part part (vector part)))

(define (cyclic-vector)
  (define v (make-vector 40 'part))
  (vector-set! v 3 v)
  v)

(define (cyclic-pair)
  (define p (mcons 1 2))
  (set-mcdr! p (list p p))
  p)

(define small-values
  `(7 -2.5
      1/3
      1+2i
      +inf.0
      +nan.0
      #t
      #f
      #\a
      #\nul
      ""
      "three\nlines\tand \"quotes\""
      "λ → 😀"
      #"bytes\0\377"
      #:keyword name
      |a name|
      ||
      ()
      (1 2 3)
      (1 . 2)
      (1 (2 (3 (4))))
      (quote x)
      (1 quote x)
      (quasiquote (a (unquote b)))
      #(1 2 3)
      #()
      #&
      1
      #hash((b . 2) (a . 1))
      #hasheq((k . (1 2)))
      #hasheqv()
      #s(prefab 1 2)
      #rx"a+"
      #px#"b*"
      ,(void)
      ,eof
      ,car
      ,(string->path "/a/b")
      ,(string->uninterned-symbol "loose")
      ,(make-hash '((1 . 2)))
      ,(make-weak-hash '((1 . 2)))
      ,(mcons 1 2)
      ,(point 1 '(2))
      (1 ,(point 1 2))
      ,(streamed 3)
      (1 ,(printing-parts (list 1 '(2) (point 1 2))))
      ,(list*->host-matrix '((1 2) (3 4)))
      ,(shared-list)
      ,(cyclic-vector)
      ,(cyclic-pair)
      ,(make-string 253 #\λ)
      ,(make-list 126 7)
      ,(make-list 62 (point 1 2))
      ,(expt 10 255)))

(define-syntax-parse-rule (with-each-parameter (parameter:id ...) body:expr ...+)
  (begin
    (parameterize ([parameter (not (parameter))])
      body ...) ...))

(test-case "a value that ~e prints whole is shown as ~e shows it"
  (for ([v (in-list small-values)])
    (check-equal? (bounded-format "got ~e." v) (format "got ~e." v))))

(define long-values-that-can-print-short
  (list (box (range 2000))
        (for/hash ([i 2000])
          (values i i))
        (point 1 (range 2000))
        (make-vector 2000 7)))

(test-case "a value is shown as ~e shows it under any parameter that prints values short"
  (with-each-parameter
   (print-as-expression print-graph print-box print-hash-table print-struct print-vector-length)
   (for ([v (in-list small-values)])
     (check-equal? (bounded-format "~e" v) (format "~e" v))))
  (parameterize ([print-box #f]
                 [print-hash-table #f]
                 [print-struct #f]
                 [print-vector-length #t])
    (for ([v (in-list long-values-that-can-print-short)])
      (check-equal? (bounded-format "~e" v) (format "~e" v)))))

(test-case "a refusal of a value that ~e prints whole has the text of ~e"
  (define X (list*->host-matrix '((0 0) (0 1))))
  (for ([v (in-list small-values)]
        #:unless (memv v '(#f 7)))
    (check-refusals [(format "kmeans-fit: tol: expected a finite real of at least 0, got ~e" (list v))
                     (kmeans-fit X #:n-clusters 1 #:tol (list v))]
                    [(format "model->bytes: model: expected a model this library can save, got ~e"
                             (list v))
                     (model->bytes (list v))])))

(define long-values
  `(,(range 2000) ,(list->vector (range 2000))
                  ,(make-string 2000 #\")
                  ,(make-bytes 2000 200)
                  ,(string->symbol (make-string 2000 #\a))
                  ,(box (map list (range 2000)))
                  ,(for/fold ([nested '()]) ([i (in-range 2000)])
                     (list i nested))))

(test-case "a long value made of plain data is shortened as ~e shortens it"
  (for* ([width (in-list '(3 40 256 1000))]
         [v (in-list long-values)])
    (parameterize ([error-print-width width])
      (define shown (bounded-format "~e" v))
      (check-equal? shown (format "~e" v))
      (check-equal? (string-length shown) width))))

(define (cyclic-list)
  (define v (make-vector 2000 1))
  (vector-set! v 1 v)
  v)

(test-case "a structure, a cycle, a hash or a number too large to print whole is shown by its start"
  (define cases
    `((,(point 1 (range 2000)) "'#(struct:point 1 (0 1 2 3 ")
      (,(make-list 2000 (point 1 2)) "'(#(struct:point 1 2) #(struct:point 1 2) ")
      (,(cyclic-list) "'#(1 #<cycle> 1 1 ")
      (,(for/hasheqv ([i (in-range 2000)])
          (values i 'part))
       "'#hasheqv((")
      (,(expt 10 1000) "#<exact number of more than 1024 bits>")
      (,(/ 1 (expt 10 1000)) "#<exact number of more than 1024 bits>")
      ((1 ,(expt 10 1000) 2) "'(1 #<exact number of more than 1024 bits> 2)")))
  (for ([case (in-list cases)])
    (define-values (v start) (apply values case))
    (define shown (bounded-format "~e" v))
    (check-true (string-prefix? shown start) shown)
    (unless (regexp-match? #rx"bits>" start)
      (check-equal? (string-length shown) (error-print-width))
      (check-regexp-match #rx"[.][.][.]$" shown))))

(test-case "written gives the text of ~s, cut to the width of an error"
  (for ([v (in-list '(key "a name" (1 "b" c) 7))])
    (check-equal? (written v) (format "~s" v)))
  (check-equal? (written (make-string 1000 #\a)) (string-append "\"" (make-string 252 #\a) "...")))
