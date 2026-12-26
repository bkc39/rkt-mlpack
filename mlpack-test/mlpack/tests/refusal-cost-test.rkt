#lang racket/base

(require (only-in datasets/core dataset-table)
         mlpack
         (only-in mlpack/core/private/bounded-format bounded-format)
         (only-in mlpack/core/private/saved raise-invalid raise-problem)
         (only-in mlpack/table table->host-matrix)
         (only-in racket/fixnum make-fxvector)
         (only-in racket/flonum make-flvector)
         (only-in racket/list range)
         (only-in racket/match match-define)
         (only-in racket/set
                  chaperone-hash-set
                  list->mutable-set
                  list->set
                  list->weak-set
                  set
                  set-add!
                  set-remove!)
         rackunit
         ;; whole-module: its syntax classes come with it
         syntax/parse/define
         (only-in "private/laws.rkt" allocated)
         (only-in "private/self-printing.rkt"
                  bag
                  displaying
                  point
                  printing-parts
                  printing-under
                  streamed
                  writing))

(define most-bytes 2000000)

(define (check-cheap name v)
  (check-cheap-to-show name (lambda () (bounded-format "got ~e" v))))

(define (check-cheap-to-show name show)
  (show)
  (define bytes (allocated show))
  (check-true (< bytes most-bytes) (format "~a: ~a bytes" name bytes)))

(define many 200000)

(define (large-values)
  (define parts (range many))
  (define entries (map list parts))
  `(("a list" ,parts) ("a vector" ,(list->vector parts))
                      ("a box" ,(box parts))
                      ("mutable pairs" ,(for/fold ([v '()]) ([i (in-list parts)])
                                          (mcons i v)))
                      ("nested pairs" ,(for/fold ([v '()]) ([i (in-list parts)])
                                         (list i v)))
                      ("a hash" ,(make-immutable-hash entries))
                      ("a mutable hash" ,(make-hasheqv entries))
                      ("a set" ,(list->set parts))
                      ("a mutable set" ,(list->mutable-set parts))
                      ("a weak set" ,(list->weak-set parts))
                      ("a structure" ,(point 1 parts))
                      ("structures" ,(map (lambda (i) (point i i)) parts))
                      ("a prefab structure" ,(make-prefab-struct 'point 1 parts))
                      ("a structure that prints its parts" ,(printing-parts (range 40000)))
                      ("a structure that prints one part" ,(printing-parts (list parts)))
                      ("a structure that writes one part" ,(writing (list parts)))
                      ("a structure that displays one part" ,(displaying (list parts)))
                      ("a structure that prints its parts under a parameter"
                       ,(printing-under print-vector-length #t (range 40000)))
                      ("a structure that writes a long text" ,(streamed 700 (make-bytes 2000 65)))
                      ("a string" ,(make-string many #\nul))
                      ("a byte string" ,(make-bytes many))
                      ("a symbol" ,(string->symbol (make-string (* 5 many) #\space)))
                      ("an flvector" ,(make-flvector many))
                      ("an fxvector" ,(make-fxvector many))
                      ("an integer" ,(expt 2 many))
                      ("a rational number" ,(/ 1 (expt 2 many)))))

(test-case "the cost of a message does not grow with the value it shows"
  (for ([row (in-list (large-values))])
    (match-define (list name v) row)
    (check-cheap name v)))

(define (failing-when-first-read)
  (define read? #f)
  (define (read-element _set v)
    (unless read?
      (set! read? #t)
      (error "changed"))
    v)
  (define (same _set v)
    v)
  (chaperone-hash-set (list->mutable-set '(1)) same same same read-element))

(test-case "a set that fails while it is read does not make a message cost more"
  (define parts (range many))
  (check-cheap-to-show "a list with such a set"
                       (lambda () (bounded-format "~e" (list (failing-when-first-read) parts)))))

(define (doubled depth combine)
  (for/fold ([v 1]) ([_ (in-range depth)])
    (combine v v)))

(test-case "a part that a value holds many times is paid for once"
  (for ([depth (in-list '(20 100))])
    (define pairs (doubled depth cons))
    (check-cheap "pairs" pairs)
    (check-cheap "pairs in a hash" (hash 'data pairs))
    (check-cheap "pairs in a set" (set pairs))
    (check-cheap "pairs in a structure that prints them" (printing-parts (list pairs)))
    (check-cheap "hashes" (doubled depth (lambda (a b) (hash 'a a 'b b))))
    (check-cheap "sets" (doubled depth (lambda (a b) (set a (list b)))))
    (check-cheap "structures that print them" (doubled depth (lambda (a b) (bag (list a b)))))))

(define printed 0)

(struct mark ()
  #:property prop:custom-write
  (lambda (_mark port _mode)
    (set! printed (add1 printed))
    (write-string "mark" port)))

(define most-marks 2000)

(define (check-bounded name refuse)
  (set! printed 0)
  (check-exn exn:fail:mlpack? refuse name)
  (check-true (< 0 printed most-marks) (format "~a: ~a marks printed" name printed)))

(define-syntax-parse-rule (check-bounded-refusals call:expr ...)
  (begin
    (check-bounded (format "~a" 'call) (lambda () call)) ...))

(define (small-matrix)
  (list*->host-matrix '((0 0) (0 1) (5 5) (5 6))))

(test-case "every kind of refusal prints a bounded number of its value's parts"
  (define X (small-matrix))
  (define table (dataset-table '("x") '(#(1)) #:info (hash "name" "small")))
  (define v (map (lambda (_) (mark)) (range many)))
  (check-bounded-refusals (kmeans-fit X #:n-clusters v)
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
                            labels)
                          (raise-invalid 'model->bytes "got ~e" v)
                          (raise-problem 'model->bytes "got ~e" v)))

(define (emptied-by-its-reader size)
  (define h (make-hasheqv (map list (range size))))
  (chaperone-hash h
                  (lambda (_ key) (values key (lambda (_h _key v) v)))
                  (lambda (_ key v) (values key v))
                  (lambda (_ key) key)
                  (lambda (_ key)
                    (hash-clear! h)
                    key)))

(test-case "an entry that leaves a hash while it is shown is left out"
  (for ([size (in-list '(50 2000))])
    (check-regexp-match #rx"^'[(]#hasheqv[(][)] [(]0 1 2 "
                        (bounded-format "~e" (list (emptied-by-its-reader size) (range 2000))))))

(define elements (range 200))

(define (check-refused-while-changing v add! remove! #:times [times 2000])
  (define X (small-matrix))
  (define changer
    (thread (lambda ()
              (let loop ()
                (for-each remove! elements)
                (for-each add! elements)
                (loop)))))
  (for* ([size (in-list '(200 2000))]
         [_ (in-range times)])
    (check-exn exn:fail:mlpack? (lambda () (kmeans-fit X #:n-clusters (list v (range size))))))
  (kill-thread changer))

(test-case "a hash or a set that another thread changes is refused like any other value"
  (define h (make-hash (map list elements)))
  (define s (list->mutable-set elements))
  (check-refused-while-changing h (lambda (i) (hash-set! h i i)) (lambda (i) (hash-remove! h i)))
  (check-refused-while-changing s (lambda (i) (set-add! s i)) (lambda (i) (set-remove! s i))))

(test-case "a hash that another thread changes is refused under any parameter that prints values short"
  ;; Each hash is new: a thread that is killed can keep the lock of the one it changes.
  (define (check-refused wrap)
    (define h (make-hash (map list elements)))
    (check-refused-while-changing (wrap h)
                                  (lambda (i) (hash-set! h i i))
                                  (lambda (i) (hash-remove! h i))
                                  #:times 500))
  (for ([parameter (in-list (list print-box print-struct print-vector-length))])
    (parameterize ([parameter (not (parameter))])
      (check-refused values))
    (check-refused (lambda (h) (printing-under parameter (not (parameter)) (list h))))))

(test-case "a second print is given no hash that another thread can change"
  (define h (make-hash '((1 . 2))))
  (for ([box? (in-list '(#t #f))])
    (define seen '())
    (define (fail-once v _width)
      (set! seen (cons v seen))
      (if (null? (cdr seen))
          (error "changed")
          "text"))
    (parameterize ([print-box box?]
                   [error-value->string-handler fail-once])
      (check-equal? (bounded-format "~e" (list h)) "text"))
    (match-define (list (list second) (list first)) seen)
    (check-eq? first h)
    (check-false (hash? second))))

(test-case "breaks are enabled in every call of a handler that fails"
  (define enabled '())
  (define (fail _v _width)
    (set! enabled (cons (break-enabled) enabled))
    (error "no text"))
  (parameterize ([error-value->string-handler fail])
    (check-exn #rx"^no text$" (lambda () (bounded-format "~e" '(1 2)))))
  (check-equal? enabled '(#t #t)))

(struct locking (lock)
  #:property prop:custom-write
  (lambda (v port _mode)
    (semaphore-wait (locking-lock v))
    (for ([i (in-range 5000)])
      (write i port)
      (write-string " " port))
    (semaphore-post (locking-lock v))))

(struct printing-from-a-thread ()
  #:property prop:custom-write
  (lambda (_v port _mode)
    (thread-wait (thread (lambda ()
                           (for ([i (in-range 5000)])
                             (write i port)
                             (write-string " " port)))))))

(test-case "a value's own printer runs to its end"
  (define lock (make-semaphore 1))
  (bounded-format "~e" (locking lock))
  (check-true (semaphore-try-wait? lock)))

(struct long-mark ()
  #:property prop:custom-write
  (lambda (_v port _mode)
    (set! printed (add1 printed))
    (write-string (make-string many #\a) port)))

(test-case "a value's own printer runs once when its text is cut"
  (set! printed 0)
  (bounded-format "~e" (long-mark))
  (check-equal? printed 1))

(test-case "a value's own printer can write from a thread of its own"
  (define errors (open-output-string))
  (define shown
    (parameterize ([current-error-port errors])
      (bounded-format "~e" (printing-from-a-thread))))
  (check-regexp-match #rx"^0 1 2 .*[.][.][.]$" shown)
  (check-equal? (get-output-string errors) ""))
