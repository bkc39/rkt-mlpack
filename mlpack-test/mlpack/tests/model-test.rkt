#lang racket/base

(require (only-in ffi/unsafe memcpy)
         mlpack
         (only-in mlpack/core/private/array host-vector-memory)
         (only-in racket/file file->bytes make-temporary-directory)
         (only-in racket/flonum flvector)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-refusals)
         (only-in "private/model-bytes.rkt" mlpack-u16s reseal sealed)
         (only-in "private/model-probes.rkt" six3))

(define (scaler-of rows)
  (standard-scaler-fit (list*->host-matrix rows)))

(define scaler (scaler-of '((1 5) (3 5))))
(define (scaler-bytes)
  (model->bytes scaler))

(define scaler-items
  `((str "standard-scaler-result") ,mlpack-u16s (f64s 2.0 5.0) (u8 1) (f64s 1.0 1.0) (u8 1)))

(define (from-bytes b)
  (bytes->model b))

(define damaged "bytes->model: the model is damaged")

(define (newer v)
  (format "bytes->model: format version ~a is newer than this library's 1" v))

(define (invalid detail)
  (string-append "bytes->model: the model is not valid: " detail))

(test-case "M1"
  (check-equal? (scaler-bytes) (sealed scaler-items))
  (check-equal? (bytes-length (scaler-bytes)) 128))

(test-case "M2"
  (check-equal? (model->bytes scaler) (scaler-bytes))
  (check-equal? (model->bytes (scaler-of '((1 5) (3 5)))) (scaler-bytes)))

(test-case "M3"
  (define loaded (bytes->model (scaler-bytes)))
  (define X (list*->host-matrix '((1 5) (3 5) (0 0))))
  (check-equal? (host-matrix->list* (standard-scaler-transform loaded X))
                (host-matrix->list* (standard-scaler-transform scaler X)))
  (check-equal? (host-vector->list (standard-scaler-result-mean loaded))
                (host-vector->list (standard-scaler-result-mean scaler)))
  (check-equal? (host-vector->list (standard-scaler-result-scale loaded))
                (host-vector->list (standard-scaler-result-scale scaler)))
  (check-equal? (standard-scaler-result-with-mean loaded) (standard-scaler-result-with-mean scaler)))

(test-case "M4"
  (define b (scaler-bytes))
  (check-all-refusals (for/list ([n (in-range 128)])
                        (cons damaged (lambda () (from-bytes (subbytes b 0 n)))))))

(define (flipped b position value)
  (define copy (bytes-copy b))
  (bytes-set! copy position value)
  copy)

(define (flip-message position value)
  (cond
    [(< position 8) "bytes->model: not a saved model"]
    [(and (= position 8) (zero? value)) damaged]
    [(= position 8) (newer value)]
    [(= position 9) (newer (+ 1 (* 256 value)))]
    [else damaged]))

(test-case "M5"
  (define b (scaler-bytes))
  (check-all-refusals (for*/list ([position (in-range 128)]
                                  [value (in-range 256)]
                                  #:unless (= value (bytes-ref b position)))
                        (cons (flip-message position value)
                              (lambda () (from-bytes (flipped b position value)))))))

(test-case "M6"
  (define longer (bytes-append (scaler-bytes) #"\0"))
  (check-refusals [damaged (from-bytes longer)]
                  [(invalid "it ends at byte 128 of 129") (from-bytes (reseal longer))]))

(test-case "M7"
  (check-refusals ["bytes->model: not a saved model" (from-bytes #"not a model")]
                  [damaged (from-bytes #"")]
                  [damaged (from-bytes #"\211rkt")]))

(test-case "M8"
  (check-refusals [(newer 2) (from-bytes (sealed scaler-items #:version 2))]
                  [(newer 65535) (from-bytes (sealed scaler-items #:version 65535))]
                  [damaged (from-bytes (sealed scaler-items #:version 0))]))

(test-case "M9"
  (check-refusals ["bytes->model: unknown kind of model: lasso-result"
                   (from-bytes (sealed `((str "lasso-result") ,mlpack-u16s)))]))

(define one (list*->host-matrix '((1))))
(define pair (list->host-vector '(1.0 2.0)))

(test-case "M11"
  (define int64s (list->host-vector '(1 2) #:dtype 'int64))
  (check-refusals
   [(string-append "model->bytes: kmeans-result: n-iter: expected an exact integer of at least 0, "
                   "got 2.0")
    (model->bytes (kmeans-result one (list->host-vector '(0) #:dtype 'int64) 0.5 2.0))]
   [(format
     "model->bytes: standard-scaler-result: scale: expected #f or a float64 host-vector, got ~e"
     int64s)
    (model->bytes (standard-scaler-result pair int64s #t))]
   [(string-append "model->bytes: nystroem-result: degree: expected an exact integer of at least 0, "
                   "got -1")
    (model->bytes (nystroem-result one 'rbf 1.0 -1 1))]))

(define six3-classes '(a b a b b a))

(define native-models
  (list
   (nearest-neighbors-fit six3 #:n-neighbors 2)
   (kneighbors-classifier-fit six3 six3-classes #:n-neighbors 2)
   (kneighbors-regressor-fit six3 (list->host-vector '(1.0 2.0 3.0 5.0 8.0 13.0)) #:n-neighbors 2)
   (kernel-density-fit six3)
   (adaboost-classifier-fit six3 six3-classes #:n-estimators 2)))

(define (refused-model who v)
  (format "~a: model: expected a model this library can save, got ~e" who v))

(define (fresh-directory)
  (make-temporary-directory "rkt-mlpack-model-~a"))

(test-case "M12"
  (define path (build-path (fresh-directory) "native.model"))
  (for ([m (in-list native-models)])
    (check-refusals [(refused-model 'model->bytes m) (model->bytes m)]
                    [(refused-model 'save-model m) (save-model m path)]))
  (check-false (file-exists? path)))

(test-case "M13"
  (define path (build-path (fresh-directory) "absent.model"))
  (check-refusals [(refused-model 'model->bytes 5) (model->bytes 5)]
                  ["bytes->model: bytes: expected a byte string, got \"x\"" (bytes->model "x")]
                  ["save-model: path: expected a path or string, got 5" (save-model scaler 5)]
                  ["load-model: path: expected a path or string, got 5" (load-model 5)]
                  [(refused-model 'save-model 5) (save-model 5 path)])
  (check-false (file-exists? path)))

(define (directory-names dir)
  (map path->string (directory-list dir)))

(test-case "M14"
  (define dir (fresh-directory))
  (define path (build-path dir "scaler.model"))
  (save-model scaler path)
  (check-equal? (directory-names dir) '("scaler.model"))
  (check-equal? (file->bytes path) (scaler-bytes))
  (define other (scaler-of '((0 1) (4 9))))
  (save-model other path)
  (check-equal? (directory-names dir) '("scaler.model"))
  (check-equal? (file->bytes path) (model->bytes other)))

(define (cannot-write? e)
  (and (exn:fail:mlpack? e) (regexp-match? #rx"^save-model: cannot write " (exn-message e))))

(define (writable? dir)
  (with-handlers ([exn:fail:filesystem? (lambda (_) #f)])
    (define probe (build-path dir "probe"))
    (call-with-output-file probe void)
    (delete-file probe)
    #t))

(test-case "M15"
  (define dir (fresh-directory))
  (define path (build-path dir "scaler.model"))
  (save-model scaler path)
  (define (check-unchanged)
    (check-equal? (directory-names dir) '("scaler.model"))
    (check-equal? (file->bytes path) (scaler-bytes)))
  (check-refusals [(refused-model 'save-model 5) (save-model 5 path)])
  (check-unchanged)
  (check-refusals
   [(string-append "save-model: standard-scaler-result: scale: expected #f or a float64 host-vector, "
                   "got 'none")
    (save-model (standard-scaler-result pair 'none #t) path)])
  (check-unchanged)
  (define inside (fresh-directory))
  (define taken (build-path inside "taken"))
  (make-directory taken)
  (check-exn cannot-write? (lambda () (save-model scaler taken)))
  (check-equal? (directory-names inside) '("taken"))
  (check-true (directory-exists? taken))
  (file-or-directory-permissions dir #o555)
  (unless (writable? dir)
    (check-exn cannot-write? (lambda () (save-model (scaler-of '((0 1) (4 9))) path)))
    (check-unchanged))
  (file-or-directory-permissions dir #o755))

(test-case "M16"
  (define dir (fresh-directory))
  (check-exn (lambda (e)
               (and (exn:fail:mlpack? e)
                    (regexp-match? #rx"^load-model: cannot read " (exn-message e))))
             (lambda () (load-model (build-path dir "absent.model"))))
  (check-exn cannot-write? (lambda () (save-model scaler (build-path dir "no" "such" "x.model")))))

(define (memory-bytes v)
  (define b (make-bytes (* 8 (host-vector-length v))))
  (memcpy b (host-vector-memory v) (bytes-length b))
  b)

(test-case "M18"
  (for ([coef0 (in-list (list -7/2 3 0.25 (expt 2 70)))])
    (define m (nystroem-result one 'rbf 1.0 3 coef0))
    (check-equal? (nystroem-result-coef0 (bytes->model (model->bytes m))) coef0))
  (define nan-payload-1 (floating-point-bytes->real (bytes 1 0 0 0 0 0 #xF0 #x7F) #f))
  (define mean (flvector->host-vector (flvector -0.0 +inf.0 nan-payload-1)))
  (define m (standard-scaler-result mean #f #t))
  (define loaded (bytes->model (model->bytes m)))
  (check-equal? (memory-bytes (standard-scaler-result-mean loaded)) (memory-bytes mean))
  (check-equal? (subbytes (memory-bytes mean) 16) (bytes 1 0 0 0 0 0 #xF0 #x7F)))

(define (repeated trees xs)
  (apply append
         (for/list ([_ (in-range trees)])
           xs)))

(define (regressor-items #:kind [kind "decision-tree-regressor-result"]
                         #:trees [trees 1]
                         #:n-features [n-features 1]
                         #:width [width 1]
                         #:starts [starts '(0 3)]
                         #:feature [feature (repeated trees '(0 -2 -2))]
                         #:left [left (repeated trees '(1 -1 -1))]
                         #:right [right (repeated trees '(2 -1 -1))]
                         #:value [value '(3 1 3.0 1.0 5.0)])
  `((str ,kind) ,mlpack-u16s
                (count ,n-features)
                (count ,width)
                (i64s ,@starts)
                (i64s ,@feature)
                (i64s ,@left)
                (i64s ,@right)
                (i64s ,@(repeated trees '(2 1 1)))
                (f64s ,@(repeated trees '(0.5 -2.0 -2.0)))
                (f64s ,@(repeated trees '(2.0 1.0 1.0)))
                (f64s ,@(repeated trees '(4.0 0.0 0.0)))
                (f64-matrix ,@value)))

(define (two-tree-items kind)
  (regressor-items #:kind kind #:trees 2 #:starts '(0 3 6) #:value '(6 1 3.0 1.0 5.0 5.0 3.0 7.0)))

(define tree-invalid
  (string-append "bytes->model: the model is not valid: decision-tree-regressor-result: "))

(test-case "M10"
  (define b (sealed (regressor-items)))
  (define tree (bytes->model b))
  (define X (list*->host-matrix '((0) (1))))
  (check-equal? (host-vector->list (decision-tree-regressor-predict tree X)) '(1.0 5.0))
  (check-equal? (decision-tree-regressor-result-depth tree) 1)
  (check-equal? (decision-tree-regressor-result-n-leaves tree) 2)
  (check-equal? (host-vector->list (decision-tree-regressor-result-feature-importances tree)) '(1.0))
  (check-equal? (decision-tree-regressor-result-n-features-in tree) 1)
  (check-equal? (model->bytes tree) b)
  (define (refused-tree detail items)
    (cons (string-append tree-invalid detail) (lambda () (from-bytes (sealed items)))))
  (check-all-refusals
   (list (refused-tree "tree: tree 0 is not a binary tree in pre-order"
                       (regressor-items #:left '(1 -1 0)))
         (refused-tree "tree: tree 0 is not a binary tree in pre-order"
                       (regressor-items #:right '(5 -1 -1)))
         (refused-tree "tree: tree 0 splits on feature 1 of 1" (regressor-items #:feature '(1 -2 -2)))
         (refused-tree "tree: the tree offsets are not valid" (regressor-items #:starts '(1 3)))
         (refused-tree "tree: the tree offsets are not valid" (regressor-items #:starts '(0 3 3)))
         (refused-tree "tree: the arrays have different lengths"
                       (regressor-items #:value '(3 2 3.0 3.0 1.0 1.0 5.0 5.0)))
         (refused-tree "the tree has 2 outputs, not 1"
                       (regressor-items #:width 2 #:value '(3 2 3.0 3.0 1.0 1.0 5.0 5.0)))
         (refused-tree "tree: 0 features" (regressor-items #:n-features 0))
         (refused-tree "2 trees, not 1" (two-tree-items "decision-tree-regressor-result"))))
  (define forest (bytes->model (sealed (two-tree-items "random-forest-regressor-result"))))
  (check-equal? (host-vector->list (random-forest-regressor-predict forest X)) '(2.0 6.0)))

(define (classifier-items labels-items)
  `((str "decision-tree-classifier-result") ,mlpack-u16s
                                            (count 1)
                                            (count 2)
                                            (i64s 0 3)
                                            (i64s 0 -2 -2)
                                            (i64s 1 -1 -1)
                                            (i64s 2 -1 -1)
                                            (i64s 2 1 1)
                                            (f64s 0.5 -2.0 -2.0)
                                            (f64s 2.0 1.0 1.0)
                                            (f64s 0.5 0.0 0.0)
                                            (f64-matrix 3 2 0.5 0.5 1.0 0.0 0.0 1.0)
                                            ,@labels-items))

(define labels-invalid
  "bytes->model: the model is not valid: decision-tree-classifier-result: labels: ")

(test-case "M17"
  (define X (list*->host-matrix '((0) (1) (2) (3))))
  (for ([y (in-list (list '(3 -1 3 -1)
                          '("b" "a" "b" "a")
                          '(b a b a)
                          (list->host-vector '(3 -1 3 -1) #:dtype 'int64)))])
    (define fitted (decision-tree-classifier-fit X y))
    (define loaded (bytes->model (model->bytes fitted)))
    (define got (decision-tree-classifier-predict loaded X))
    (define want (decision-tree-classifier-predict fitted X))
    (check-equal? (host-vector? got) (host-vector? want))
    (check-equal? (if (host-vector? got)
                      (host-vector->list got)
                      got)
                  (if (host-vector? want)
                      (host-vector->list want)
                      want)))
  (define symbols `((u8 2) (u8 0) (count 2) (str "a") (str "b")))
  (check-equal?
   (decision-tree-classifier-result-classes (bytes->model (sealed (classifier-items symbols))))
   '(a b))
  (define (refused-labels detail labels-items)
    (cons (string-append labels-invalid detail)
          (lambda () (from-bytes (sealed (classifier-items labels-items))))))
  (check-all-refusals (list (refused-labels "the classes are not sorted and distinct"
                                            `((u8 2) (u8 0) (count 2) (str "b") (str "a")))
                            (refused-labels "the classes are not sorted and distinct"
                                            `((u8 2) (u8 0) (count 2) (str "a") (str "a")))
                            (refused-labels "no classes" `((u8 2) (u8 0) (count 0)))
                            (refused-labels "a class kind of 3"
                                            `((u8 3) (u8 0) (count 2) (str "a") (str "b")))
                            (refused-labels "vector labels must be integers"
                                            `((u8 1) (u8 1) (count 2) (str "a") (str "b"))))))
