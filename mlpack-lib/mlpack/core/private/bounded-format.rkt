#lang racket/base

(require (only-in racket/fixnum fxvector-copy fxvector-length fxvector?)
         (only-in racket/flonum flvector-copy flvector-length flvector?)
         (only-in racket/match match match-define)
         (only-in racket/set in-set set-copy-clear set-mutable? set-weak? set?)
         (only-in racket/struct make-constructor-style-printer)
         (only-in racket/symbol symbol->immutable-string))

(provide bounded-format
         written)

(define (print-part part port mode)
  (match mode
    [#t (write part port)]
    [#f (display part port)]
    [_ (print part port mode)]))

(struct text (content)
  #:property prop:custom-write
  (lambda (v port _mode) (write-string (text-content v) port)))

(define open (text "#<cycle>"))
(define opaque (text "..."))

;; print-graph labels a text that a copy holds twice.
(define (fresh v)
  (text (text-content v)))

;; A port drops what a nested print could not fit without a "...", which comes
;; only after four characters more.
(struct shortened (printer long?)
  #:property prop:custom-write
  (lambda (v port mode)
    ((shortened-printer v) port mode)
    (when (shortened-long? v)
      (write-string "...." port))))

;; Rebuilt as a hash, a cut copy could print its cut part first.
(struct cut-hash shortened () #:property prop:custom-print-quotable 'always)

(struct cut-set shortened () #:property prop:custom-print-quotable 'never)

(define (hash-tag v)
  (cond
    [(hash-eq? v) "#hasheq"]
    [(hash-eqv? v) "#hasheqv"]
    [(hash-equal-always? v) "#hashalw"]
    [else "#hash"]))

;; #f when act raises: what the caller does about it runs with breaks as they were.
(define (attempt act)
  (with-handlers ([exn:fail? (lambda (_) #f)])
    (act)))

(define missing (string->uninterned-symbol "missing"))

;; #f when v is no set, or changes during the walk: its own printer allows that.
(define (some-elements v most)
  (and (or (set? v) (set-mutable? v) (set-weak? v))
       (attempt (lambda ()
                  (for/list ([element (in-set v)]
                             [_ (in-range most)])
                    element)))))

;; The constructor of a structure type that prints as the tagged one does.
(define (look-alike tag count)
  (define name (string->symbol (substring (symbol->immutable-string tag) 7)))
  (define-values (_type make _? _ref _set!) (make-struct-type name #f count 0 #f '() #f))
  make)

(define (symbol-length v)
  (string-length (symbol->immutable-string v)))

(define (symbol-prefix v start end)
  (string->symbol (substring (symbol->immutable-string v) start end)))

(define (bits n)
  (if (exact? n)
      (for/sum ([part (in-list (list (real-part n) (imag-part n)))])
               (+ (integer-length (numerator part)) (sub1 (integer-length (denominator part)))))
      0))

;; Racket searches a whole value for cycles before it prints the first character,
;; so a port that stops early bounds nothing: the value itself must be cut.
(define (excerpt v most copies-part?)
  (define left most)
  (define cut? #f)
  (define copies (make-hasheq))

  (define (spend! n)
    (set! left (max 0 (- left n))))

  (define (cut! part)
    (set! cut? #t)
    part)

  (define (clipped length-of prefix part)
    (if (> (length-of part) most)
        (cut! (prefix part 0 most))
        part))

  (define (copy part)
    (define full? (zero? left))
    (define seen (hash-ref copies part #f))
    (spend! 1)
    (cond
      [full? (cut! '())]
      [(not seen) (copy-once part)]
      [(text? seen) (fresh seen)]
      [else seen]))

  (define (copy-once part)
    (hash-set! copies part open)
    (define copied (copy-parts part))
    (hash-set! copies part copied)
    copied)

  (define (copy-all parts)
    (for/list ([part parts]
               #:final (zero? left))
      (copy part)))

  (define (copy-parts whole)
    (match whole
      [(cons first rest) (cons (copy first) (copy rest))]
      [(mcons first rest) (mcons (copy first) (copy rest))]
      [(box content) (box (copy content))]
      [(? vector?) (list->vector (copy-all (in-vector whole)))]
      [(? symbol?) (clipped symbol-length symbol-prefix whole)]
      [(? flvector?) (clipped flvector-length flvector-copy whole)]
      [(? fxvector?) (clipped fxvector-length fxvector-copy whole)]
      [(? number?)
       (if (> (bits whole) most)
           (cut! (text (format "#<exact number of more than ~a bits>" most)))
           whole)]
      [(? hash?)
       #:when (hash-strong? whole)
       (copy-hash whole)]
      [(? struct-type?) whole]
      [(? custom-write?) (or (copy-set whole) (record whole))]
      [(? struct?) (copy-structure whole)]
      [_ whole]))

  (define (copy-hash whole)
    (define entries
      (for*/list ([key (in-hash-keys whole missing)]
                  [value (in-value (hash-ref whole key missing))]
                  #:unless (eq? value missing)
                  #:final (zero? left))
        (list (copy key) (text ".") (copy value))))
    (define (print-hash port mode)
      (write-string (hash-tag whole) port)
      (print-part entries port mode))
    (cut-hash print-hash (zero? left)))

  (define (copy-set whole)
    (define elements (some-elements whole (add1 left)))
    (match (and elements (format "~a" (set-copy-clear whole)))
      [(regexp #rx"^#<(.*):>$" (list _ name))
       (define copied (copy-all elements))
       (define print-set (make-constructor-style-printer (lambda (_) name) (lambda (_) copied)))
       (cut-set (lambda (port mode) (print-set whole port mode)) (zero? left))]
      [_ #f]))

  (define (copy-structure whole)
    (match-define (cons tag fields) (vector->list (struct->vector whole opaque)))
    (define copied
      (for/list ([field (in-list fields)])
        (if (eq? field opaque)
            (fresh opaque)
            (copy field))))
    (match (prefab-struct-key whole)
      [#f (apply (look-alike tag (length fields)) copied)]
      [key (apply make-prefab-struct key copied)]))

  ;; Not cut short: a printer of the caller's can hold a lock.
  (define (record whole)
    (define steps '())
    (define (keep! step)
      (set! steps (cons step steps)))
    (define (keep-bytes buffer start end _non-blocking? _breakable?)
      (define kept (subbytes buffer start (min end (+ start left))))
      (unless (equal? kept #"")
        (keep! (lambda (out) (write-bytes kept out))))
      (when (> (- end start) left)
        (cut! #f))
      (spend! (- end start))
      (- end start))
    (define ((keep-part write-part) part _port . mode)
      (cond
        [(and (eq? write-part display) (member part '("" #"" ||))) (void)]
        [(zero? left) (cut! #f)]
        [else
         (define shown
           (cond
             [(copies-part?) (copy part)]
             [else
              (spend! 1)
              part]))
         (define settings (current-parameterization))
         (define (print-shown out)
           (call-with-parameterization settings (lambda () (apply write-part shown out mode))))
         (keep! print-shown)]))
    (define (keep-bytes-evt buffer start end)
      (wrap-evt always-evt (lambda (_) (keep-bytes buffer start end #t #f))))
    (define port (make-output-port 'refusal always-evt keep-bytes void #f keep-bytes-evt))
    (port-print-handler port (keep-part print))
    (port-write-handler port (keep-part write))
    (port-display-handler port (keep-part display))
    ((custom-write-accessor whole) whole port (if (print-as-expression) 0 #t))
    (define (replay out _mode)
      (for ([step (in-list (reverse steps))])
        (step out)))
    (shortened replay (zero? left)))

  (define copied (copy v))
  (list copied cut?))

;; Under any other setting a long value can print short.
(define (printed-in-full?)
  (and (print-box) (print-hash-table) (print-struct) (not (print-vector-length))))

(define (bounded-format message . args)
  (define print-value (error-value->string-handler))
  (define (print-excerpt v width)
    ;; A quote mark is one character, of four parts.
    (define (copy copies-part?)
      (attempt (lambda () (excerpt v (* 4 width) copies-part?))))
    ;; A copy can run the printer of a shared part under a parameter where Racket does
    ;; not, and there it can raise.
    (define (print-again)
      (match (copy (lambda () #t))
        [#f (print-value v width)]
        [(list copied _) (print-value copied width)]))
    (match (if (printed-in-full?)
               (copy printed-in-full?)
               (list v #f))
      [#f (print-value v width)]
      ;; Printing a hash fails when another thread changes it.
      [(list copied cut?)
       (or (attempt (lambda () (print-value (if cut? copied v) width))) (print-again))]))
  (parameterize ([error-value->string-handler print-excerpt])
    (apply format message args)))

(define (written v)
  (parameterize ([print-as-expression #f])
    (bounded-format "~e" v)))
