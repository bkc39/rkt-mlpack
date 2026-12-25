#lang racket/base

(require (only-in ffi/unsafe memcpy)
         mlpack
         (only-in mlpack/core/private/array blank-matrix host-vector-memory)
         (only-in racket/file file->bytes make-temporary-directory)
         (only-in racket/flonum flvector)
         (only-in racket/list range)
         rackunit
         (only-in "private/laws.rkt" allocated check-all-refusals check-refusals)
         (only-in "private/model-bytes.rkt" invalid mlpack-u16s reseal sealed)
         (only-in "private/model-laws.rkt" bars)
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

(test-case "a scaler saves to the bytes the format describes"
  (check-equal? (scaler-bytes) (sealed scaler-items))
  (check-equal? (bytes-length (scaler-bytes)) 128))

(test-case "a model saves to the same bytes every time"
  (check-equal? (model->bytes scaler) (scaler-bytes))
  (check-equal? (model->bytes (scaler-of '((1 5) (3 5)))) (scaler-bytes)))

(test-case "a loaded scaler transforms as the saved one did"
  (define loaded (bytes->model (scaler-bytes)))
  (define X (list*->host-matrix '((1 5) (3 5) (0 0))))
  (check-equal? (host-matrix->list* (standard-scaler-transform loaded X))
                (host-matrix->list* (standard-scaler-transform scaler X)))
  (check-equal? (host-vector->list (standard-scaler-result-mean loaded))
                (host-vector->list (standard-scaler-result-mean scaler)))
  (check-equal? (host-vector->list (standard-scaler-result-scale loaded))
                (host-vector->list (standard-scaler-result-scale scaler)))
  (check-equal? (standard-scaler-result-with-mean loaded) (standard-scaler-result-with-mean scaler)))

(test-case "a file cut short anywhere is damaged"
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

(test-case "a file with any one byte changed is refused for what that byte holds"
  (define b (scaler-bytes))
  (check-all-refusals (for*/list ([position (in-range 128)]
                                  [value (in-range 256)]
                                  #:unless (= value (bytes-ref b position)))
                        (cons (flip-message position value)
                              (lambda () (from-bytes (flipped b position value)))))))

(test-case "a file with a byte too many is refused"
  (define longer (bytes-append (scaler-bytes) #"\0"))
  (check-refusals [damaged (from-bytes longer)]
                  [(invalid "it ends at byte 128 of 129") (from-bytes (reseal longer))]))

(test-case "bytes that are not a saved model are refused"
  (check-refusals ["bytes->model: not a saved model" (from-bytes #"not a model")]
                  [damaged (from-bytes #"")]
                  [damaged (from-bytes #"\211rkt")]))

(test-case "a format version other than 1 is refused"
  (check-refusals [(newer 2) (from-bytes (sealed scaler-items #:version 2))]
                  [(newer 65535) (from-bytes (sealed scaler-items #:version 65535))]
                  [damaged (from-bytes (sealed scaler-items #:version 0))]))

(test-case "an unknown kind of model is refused"
  (check-refusals ["bytes->model: unknown kind of model: lasso-result"
                   (from-bytes (sealed `((str "lasso-result") ,mlpack-u16s)))]))

(test-case "an unknown kind with a long or unprintable name is refused by its length, for at most 16 times the file's size"
  (define long (sealed `((str ,bars) ,mlpack-u16s)))
  (check-refusals ["bytes->model: unknown kind of model: a string of 400000 characters"
                   (from-bytes long)]
                  ["bytes->model: unknown kind of model: a string of 8 characters"
                   (from-bytes (sealed `((str "\e[31mred") ,mlpack-u16s)))])
  (check <
         (allocated (lambda () (check-exn exn:fail:mlpack? (lambda () (from-bytes long)))))
         (* 16 (bytes-length long))))

(define one (list*->host-matrix '((1))))
(define pair (list->host-vector '(1.0 2.0)))

(test-case "a model whose fields have the wrong types cannot be saved"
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

(define (refused-model who v)
  (format "~a: model: expected a model this library can save, got ~e" who v))

(define (fresh-directory)
  (make-temporary-directory "rkt-mlpack-model-~a"))

(test-case "a value that is not a model, such as a matrix, is refused and writes nothing"
  (define path (build-path (fresh-directory) "matrix.model"))
  (check-refusals [(refused-model 'model->bytes six3) (model->bytes six3)]
                  [(refused-model 'save-model six3) (save-model six3 path)])
  (check-false (file-exists? path)))

(test-case "arguments of the wrong type are refused and write nothing"
  (define path (build-path (fresh-directory) "absent.model"))
  (check-refusals [(refused-model 'model->bytes 5) (model->bytes 5)]
                  ["bytes->model: bytes: expected a byte string, got \"x\"" (bytes->model "x")]
                  ["save-model: path: expected a path or string, got 5" (save-model scaler 5)]
                  ["load-model: path: expected a path or string, got 5" (load-model 5)]
                  [(refused-model 'save-model 5) (save-model 5 path)])
  (check-false (file-exists? path)))

(define (directory-names dir)
  (map path->string (directory-list dir)))

(test-case "saving replaces the file and leaves no other"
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

(test-case "a failed save leaves the old file and nothing else"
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

(test-case "a missing file or directory is refused"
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

(test-case "exact reals and the bits of floats survive a save"
  (for ([coef0 (in-list (list -7/2 3 0.25 (expt 2 70)))])
    (define m (nystroem-result one 'rbf 1.0 3 coef0))
    (check-equal? (nystroem-result-coef0 (bytes->model (model->bytes m))) coef0))
  (define nan-payload-1 (floating-point-bytes->real (bytes 1 0 0 0 0 0 #xF0 #x7F) #f))
  (define mean (flvector->host-vector (flvector -0.0 +inf.0 nan-payload-1)))
  (define m (standard-scaler-result mean #f #t))
  (define loaded (bytes->model (model->bytes m)))
  (check-equal? (memory-bytes (standard-scaler-result-mean loaded)) (memory-bytes mean))
  (check-equal? (subbytes (memory-bytes mean) 16) (bytes 1 0 0 0 0 0 #xF0 #x7F)))

(define (integer-items magnitude)
  `((u8 0) (count ,(bytes-length magnitude)) (raw ,magnitude)))

(define (coef0-items #:kernel [kernel "rbf"] . items)
  `((str "nystroem-result") ,mlpack-u16s
                            (f64-matrix 1 1 1.0)
                            (str ,kernel)
                            (f64 1.0)
                            (count 3)
                            ,@items))

(define (fraction-items top bottom)
  (apply coef0-items '(u8 2) (append (integer-items top) (integer-items bottom))))

(define (whole-items magnitude)
  (apply coef0-items '(u8 1) (integer-items magnitude)))

(define (two-to bits)
  (define b (make-bytes (add1 (quotient bits 8)) 0))
  (bytes-set! b (quotient bits 8) (expt 2 (remainder bits 8)))
  b)

(test-case "an exact number of more than 1024 bytes is refused"
  (define (with-coef0 coef0)
    (nystroem-result one 'rbf 1.0 3 coef0))
  (for ([coef0 (in-list (list (/ 1 (expt 2 8191)) (expt 2 8191)))]
        [items (in-list (list (fraction-items (bytes 1) (two-to 8191)) (whole-items (two-to 8191))))])
    (check-equal? (nystroem-result-coef0 (from-bytes (sealed items))) coef0)
    (check-equal? (model->bytes (with-coef0 coef0)) (sealed items)))
  (check-all-refusals
   (append (for/list ([coef0 (in-list (list (expt 2 8192)
                                            (- (expt 2 8192))
                                            (/ 1 (expt 2 8192))
                                            (/ (add1 (expt 2 8192)) 2)))])
             (cons (string-append "model->bytes: nystroem-result: coef0: "
                                  "an exact number of more than 1024 bytes cannot be saved")
                   (lambda () (model->bytes (with-coef0 coef0)))))
           (for/list ([items (in-list (list (whole-items (two-to 8192))
                                            (fraction-items (bytes 1) (two-to 8192))
                                            (fraction-items (bytes-append (bytes 1)
                                                                          (subbytes (two-to 8192) 1))
                                                            (bytes 2))))])
             (cons "bytes->model: the model is not valid: an exact number of more than 1024 bytes"
                   (lambda () (from-bytes (sealed items))))))))

(define long-kernel (sealed (coef0-items #:kernel bars '(u8 0) '(f64 0.0))))

(test-case "a loaded Nystroem kernel of 400,000 bars is refused by its length when used"
  (check-refusals
   [(string-append "nystroem-transform: kernel: expected one of cosine, linear, poly, rbf, sigmoid, "
                   "got a symbol of 400000 characters")
    (nystroem-transform (from-bytes long-kernel) one)]))

(test-case "a loaded Nystroem kernel of 400,000 bars costs at most 16 times the file's size to refuse"
  (define m (from-bytes long-kernel))
  (check <
         (allocated (lambda () (check-exn exn:fail:mlpack? (lambda () (nystroem-transform m one)))))
         (* 16 (bytes-length long-kernel))))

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

(test-case "a tree made by hand loads and predicts, and a malformed one is refused"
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

(test-case "labels of every kind survive a save, and malformed labels are refused"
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

(define (forged-n-features n)
  (sealed (regressor-items #:n-features n)))

(test-case "a tree's feature count beyond what bytes stand behind is refused"
  (check-all-refusals (for/list ([n (in-list (list (add1 (expt 2 24)) (expt 2 40) (expt 2 62)))])
                        (cons (format "~atree: ~a features, more than 16777216" tree-invalid n)
                              (lambda () (from-bytes (forged-n-features n))))))
  (check-equal?
   (decision-tree-regressor-result-n-features-in (from-bytes (forged-n-features (expt 2 24))))
   (expt 2 24)))

(test-case "a forest's importances cost its nodes and its columns, not their product"
  (define trees 512)
  (define columns (expt 2 16))
  (define forest
    (from-bytes (sealed (regressor-items #:kind "random-forest-regressor-result"
                                         #:trees trees
                                         #:n-features columns
                                         #:starts (range 0 (* 3 (add1 trees)) 3)
                                         #:value
                                         (list* (* 3 trees) 1 (repeated trees '(3.0 1.0 5.0)))))))
  (define importances #f)
  (check <
         (allocated (lambda ()
                      (set! importances (random-forest-regressor-result-feature-importances forest))))
         (* 32 1024 1024))
  (check-equal? (for/list ([column (in-list (list 0 1 (sub1 columns)))])
                  (host-vector-ref importances column))
                '(1.0 0.0 0.0))
  (define wide (expt 2 20))
  (define tree (from-bytes (forged-n-features wide)))
  (check <
         (allocated (lambda () (decision-tree-regressor-result-feature-importances tree)))
         (* 3 8 wide)))

(define (kmeans-centroids-items rows cols)
  `((str "kmeans-result") ,mlpack-u16s (count ,rows) (count ,cols) (i64s) (f64 0.0) (count 0)))

(test-case "a matrix with no cells and a side beyond what bytes stand behind is refused"
  (check-all-refusals
   (for/list ([shape (in-list (list (list (sub1 (expt 2 63)) 0)
                                    (list 0 (sub1 (expt 2 63)))
                                    (list (add1 (expt 2 24)) 0)))])
     (cons (apply format "bytes->model: the model is not valid: a matrix of ~a by ~a" shape)
           (lambda () (from-bytes (sealed (apply kmeans-centroids-items shape))))))))

(test-case "a matrix with no cells keeps its shape"
  (define m (kmeans-result (blank-matrix 0 3) (list->host-vector '() #:dtype 'int64) 0.0 0))
  (define centroids (kmeans-result-centroids (bytes->model (model->bytes m))))
  (check-equal? (list (host-matrix-rows centroids) (host-matrix-cols centroids)) '(0 3)))

(test-case "a fit refuses labels holding a symbol that cannot be saved"
  (define X (list*->host-matrix '((1 2) (3 4) (5 1) (7 9))))
  (check-all-refusals
   (for*/list ([odd (in-list (list (string->uninterned-symbol "a") (string->unreadable-symbol "a")))]
               [who+fit
                (in-list (list (cons 'decision-tree-classifier-fit decision-tree-classifier-fit)
                               (cons 'kneighbors-classifier-fit
                                     (lambda (rows y)
                                       (kneighbors-classifier-fit rows y #:n-neighbors 2)))))])
     (define y (list odd 'b 'b 'c))
     (cons
      (format (string-append "~a: y: expected an int64 host-vector, or a list of exact integers, "
                             "strings or symbols, got ~e")
              (car who+fit)
              y)
      (lambda () ((cdr who+fit) X y))))))

(test-case "vector labels with a class outside int64 are refused, whatever its length"
  (define (with-class magnitude)
    (sealed (classifier-items
             `((u8 0) (u8 1) (count 2) ,@(integer-items (bytes 1)) ,@(integer-items magnitude)))))
  (define refusal (string-append labels-invalid "a class does not fit an int64 vector"))
  (check-refusals [refusal (from-bytes (with-class (bytes 0 0 0 0 0 0 0 0 64)))])
  (define long (with-class (make-bytes 65536 255)))
  (check < (allocated (lambda () (check-refusals [refusal (from-bytes long)]))) (* 16 1024 1024)))

(test-case "long string labels cost at most 16 times the file's size to load and to save"
  (for ([n (in-list '(100000 400000))])
    (define b
      (sealed (classifier-items
               `((u8 2) (u8 0) (count 2) (str ,(make-string n #\a)) (str ,(make-string n #\b))))))
    (define loaded #f)
    (check < (allocated (lambda () (set! loaded (from-bytes b)))) (* 16 (bytes-length b)))
    (check < (allocated (lambda () (model->bytes loaded))) (* 16 (bytes-length b)))))

(test-case "a file name of 252 or 255 bytes saves and loads"
  (for ([n (in-list '(252 255))])
    (define path (build-path (fresh-directory) (make-string n #\a)))
    (save-model scaler path)
    (check-equal? (model->bytes (load-model path)) (scaler-bytes))))
