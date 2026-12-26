#lang racket/base

(require (only-in mlpack kmeans-fit list*->host-matrix model->bytes)
         (only-in mlpack/core/private/bounded-format bounded-format written)
         (only-in racket/list make-list range)
         (only-in racket/match match-define)
         (only-in racket/set list->mutable-set list->set set)
         (only-in racket/string string-prefix?)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/laws.rkt" check-refusals)
         (only-in "private/self-printing.rkt"
                  bag
                  displaying
                  half-hidden
                  needing-unreadable
                  point
                  printing-by-event
                  printing-parts
                  printing-under
                  streamed
                  struct:needing-unreadable
                  struct:streamed
                  writing))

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

(define (doubled depth combine)
  (for/fold ([v 1]) ([_ (in-range depth)])
    (combine v v)))

(define (quotes depth)
  (for/fold ([v 'x]) ([_ (in-range depth)])
    (list 'quote v)))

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
      ,(streamed 3 #"part ")
      ,struct:streamed
      ,(set 1 '(2))
      (1 ,(bag '(a (b))))
      (1 ,(printing-parts (list 1 '(2) (point 1 2))))
      ,(printing-by-event #"part")
      ,(displaying `(,@(make-list 1100 "") ,@(make-list 1100 #"") ,@(make-list 1100 '||) part))
      ,(list*->host-matrix '((1 2) (3 4)))
      ,(shared-list)
      ,(cyclic-vector)
      ,(cyclic-pair)
      ,(make-string 253 #\λ)
      ,(make-list 126 7)
      ,(make-list 62 (point 1 2))
      ,(quotes 254)
      ,(expt 10 255)))

(define-syntax-parse-rule (with-each-parameter (parameter:id ...) body:expr ...+)
  (begin
    (parameterize ([parameter (not (parameter))])
      body ...) ...))

(test-case "a value that ~e prints whole is shown as ~e shows it"
  (for ([v (in-list small-values)])
    (check-equal? (bounded-format "got ~e." v) (format "got ~e." v))))

(define long-values-that-can-print-short
  `(,(box (range 2000)) ,(for/hash ([i (in-range 2000)])
                           (values i i))
                        ,(point 1 (range 2000))
                        ,(make-vector 2000 7)))

(test-case "a value is shown as ~e shows it under any parameter that prints values short"
  (define shown-by-references (doubled 20 cons))
  (parameterize ([print-graph #t])
    (check-equal? (bounded-format "~e" shown-by-references) (format "~e" shown-by-references)))
  (with-each-parameter
   (print-as-expression print-graph print-box print-hash-table print-struct print-vector-length)
   (for ([v (in-list small-values)])
     (check-equal? (bounded-format "~e" v) (format "~e" v))))
  (with-each-parameter (print-box print-hash-table print-struct print-vector-length)
                       (for ([v (in-list long-values-that-can-print-short)])
                         (check-equal? (bounded-format "~e" v) (format "~e" v)))))

(test-case "a value whose printer sets such a parameter is shown as ~e shows it"
  (for* ([parameter (in-list (list print-box print-hash-table print-struct print-vector-length))]
         [part (in-list long-values-that-can-print-short)])
    (define v (printing-under parameter (not (parameter)) (list part)))
    (check-equal? (bounded-format "~e" v) (format "~e" v))))

(test-case "a part whose printer raises under one parameter raises only where it does under ~e"
  (define part (needing-unreadable))
  (define raising (printing-under print-unreadable #f (list part)))
  (define shared (list (printing-under print-box #f (list part)) raising))
  (define after-a-long-text (cons (make-string 300 #\q) shared))
  (check-equal? (bounded-format "~e" after-a-long-text) (format "~e" after-a-long-text))
  (define (check-raises v)
    (for ([show (in-list (list format bounded-format))])
      (check-exn #rx"^print-unreadable is #f$" (lambda () (show "~e" v)))))
  (check-raises shared)
  (for ([box? (in-list '(#t #f))])
    (parameterize ([print-box box?])
      (check-raises (list "text" raising)))))

(test-case "a refusal of a value that ~e prints whole has the text of ~e"
  (define X (list*->host-matrix '((0 0) (0 1))))
  (for ([v (in-list small-values)])
    (check-refusals [(format "kmeans-fit: tol: expected a finite real of at least 0, got ~e" (list v))
                     (kmeans-fit X #:n-clusters 1 #:tol (list v))]
                    [(format "model->bytes: model: expected a model this library can save, got ~e"
                             (list v))
                     (model->bytes (list v))])))

(define long-values
  `(,(range 2000) ,(list->vector (range 2000))
                  ,(point 1 (range 2000))
                  ,(make-list 2000 (point 1 '(a 2)))
                  ,(half-hidden 'secret (range 2000))
                  ,(list (set 1 '(2)) (range 2000))
                  ,(make-prefab-struct 'point 1 (range 2000))
                  ,(make-hash (list (list* 'key 1 (range 2000))))
                  ,(list->set (range 2000))
                  ,(list->mutable-set (range 2000))
                  ,(bag (make-list 2000 '(a "b")))
                  ,(streamed 2000 #"part ")
                  ,(make-string 2000 #\")
                  ,(make-bytes 2000 200)
                  ,(string->symbol (make-string 2000 #\a))
                  ,(box (map list (range 2000)))
                  ,(for/fold ([nested '()]) ([i (in-range 2000)])
                     (list i nested))))

(test-case "a long value is shortened as ~e shortens it"
  (for* ([width (in-list '(3 40 256 1000))]
         [v (in-list long-values)])
    (parameterize ([error-print-width width])
      (define shown (bounded-format "~e" v))
      (check-equal? shown (format "~e" v))
      (check-equal? (string-length shown) width))))

(define (long-cyclic-vector)
  (define v (make-vector 2000 1))
  (vector-set! v 1 v)
  v)

(define cut-values
  `((,(long-cyclic-vector) "'#(1 #<cycle> 1 1 ")
    (,(for/hasheqv ([i (in-range 2000)])
        (values i 'part))
     "'#hasheqv((")
    (,(for/hasheq ([i (in-range 2000)])
        (values i i))
     "'#hasheq((")
    (,(for/hashalw ([i (in-range 2000)]) (values i i)) "'#hashalw((")
    (,(set (range 2000)) "(set '(0 1 2 3 ")
    (,(printing-parts (range 2000)) "0123")
    (,(writing (list "" (range 2000))) "\"\"(0 1 2 ")
    (,(printing-under print-boolean-long-form #t (list (make-list 2000 #t))) "'(#true #true ")
    (,(list (printing-by-event #"part") (range 2000)) "'(part (0 1 2 ")
    (,(list struct:needing-unreadable (range 2000)) "'(#<struct-type:needing-unreadable> (0 1 2 ")
    (,(list (hash 'a (point 1 (range 2000)))) "'(#hash((a . #(struct:point 1 (0 1 2 ")))

(test-case "any other value too large to print whole is shown by its start"
  (for ([row (in-list cut-values)])
    (match-define (list v start) row)
    (define shown (bounded-format "~e" v))
    (check-true (string-prefix? shown start) shown)
    (check-equal? (string-length shown) (error-print-width))
    (check-regexp-match #rx"[.][.][.]$" shown)))

(define values-that-share-no-part
  `(,(for/hash ([i (in-range 2000)])
       (values i 'part))
    ,(list (half-hidden 'secret 1) (half-hidden 'secret 2) (range 2000))
    ,(let ([v (long-cyclic-vector)])
       (vector-set! v 2 v)
       v)
    ,(let ([big (expt 10 1000)]) (list big big))))

(test-case "what stands for a part that is left out has no label under print-graph"
  (parameterize ([print-graph #t])
    (for ([v (in-list values-that-share-no-part)])
      (define shown (bounded-format "~e" v))
      (check-false (regexp-match? #rx"#[0-9]" shown) shown))))

(test-case "a number too large to print whole is shown by its size"
  (define shown "#<exact number of more than 1024 bits>")
  (check-equal? (bounded-format "~e" (expt 10 1000)) shown)
  (check-equal? (bounded-format "~e" (/ 1 (expt 10 1000))) shown)
  (check-equal? (bounded-format "~e" (make-rectangular 1 (expt 10 1000))) shown)
  (check-equal? (bounded-format "~e" (list 1 (expt 10 1000) 2)) (format "'(1 ~a 2)" shown)))

(test-case "a large weak hash has no entries in a message"
  (define weak (make-weak-hasheqv (map (lambda (i) (cons i i)) (range 2000))))
  (check-equal? (bounded-format "~e" (list weak (range 2000)))
                (format "~e" (list weak (range 2000)))))

(test-case "written gives the text of ~s, cut to the width of an error"
  (for ([v (in-list '(key "a name" (1 "b" c) 7))])
    (check-equal? (written v) (format "~s" v)))
  (check-true (string-prefix? (written (bag (make-list 2000 '(a)))) "#<bag: (a) (a) "))
  (check-equal? (written (make-string 1000 #\a)) (string-append "\"" (make-string 252 #\a) "...")))
