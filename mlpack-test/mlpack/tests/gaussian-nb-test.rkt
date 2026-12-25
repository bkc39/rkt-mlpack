#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/native most-threads)
         mlpack/naive-bayes
         (only-in mlpack/naive-bayes/private/gaussian-nb gaussian-nb-result-raw-var)
         (only-in racket/list append* index-of make-list range shuffle take-right)
         (only-in racket/match match match-define)
         (only-in racket/math pi sqr)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-refusals noise)
         (only-in "private/twin.rkt" check-close check-relative))

(define (column . values)
  (list*->host-matrix (map list values)))

(define (floats . values)
  (list->host-vector values #:dtype 'float64))

(define (noise-rows rows cols [seed 1])
  (host-matrix->list* (noise rows cols #:seed seed)))

(define (cycle rows . classes)
  (for/list ([_ (in-range rows)]
             [class (in-cycle classes)])
    class))

(define (fit-rows rows y #:priors [priors #f] #:var-smoothing [var-smoothing 1e-9])
  (gaussian-nb-fit (list*->host-matrix rows) y #:priors priors #:var-smoothing var-smoothing))

(define (rows-of-theta fitted)
  (host-matrix->list* (gaussian-nb-result-theta fitted)))
(define (rows-of-var fitted)
  (host-matrix->list* (gaussian-nb-result-var fitted)))
(define (rows-of-raw-var fitted)
  (host-matrix->list* (gaussian-nb-result-raw-var fitted)))
(define (counts fitted)
  (host-vector->list (gaussian-nb-result-class-count fitted)))
(define (class-priors fitted)
  (host-vector->list (gaussian-nb-result-class-prior fitted)))

(define (statistics fitted)
  (list (counts fitted)
        (class-priors fitted)
        (rows-of-theta fitted)
        (rows-of-var fitted)
        (rows-of-raw-var fitted)
        (gaussian-nb-result-epsilon fitted)
        (gaussian-nb-result-n-features-in fitted)))

(define (probabilities fitted X)
  (host-matrix->list* (gaussian-nb-predict-proba fitted X)))

(define (check-statistics-close got want tolerance)
  (for ([part (in-list (list rows-of-theta rows-of-var rows-of-raw-var))])
    (check-relative (part got) (part want) tolerance))
  (check-relative (list (gaussian-nb-result-epsilon got))
                  (list (gaussian-nb-result-epsilon want))
                  tolerance))

;; Bayes' rule over normal densities, from a fit's statistics.
(define (by-the-formula fitted rows)
  (define (joint x means variances prior)
    (for/fold ([sum (log prior)])
              ([value (in-list x)]
               [mean (in-list means)]
               [variance (in-list variances)])
      (- sum (* 0.5 (log (* 2 pi variance))) (/ (sqr (- value mean)) (* 2 variance)))))
  (for/list ([x (in-list rows)])
    (define joints
      (for/list ([means (in-list (rows-of-theta fitted))]
                 [variances (in-list (rows-of-var fitted))]
                 [prior (in-list (class-priors fitted))])
        (joint x means variances prior)))
    (define scaled
      (for/list ([j (in-list joints)])
        (exp (- j (apply max joints)))))
    (for/list ([share (in-list scaled)])
      (/ share (apply + scaled)))))

(define (three-classes)
  (define rows
    (for/list ([row (in-list (noise-rows 90 4))]
               [shift (in-cycle '(0.0 0.3 0.5))])
      (map (lambda (x) (+ x shift)) row)))
  (values rows (cycle 90 'a 'b 'c)))

(define queries (noise 30 4 #:seed 6))

(define (five-seats)
  (gaussian-nb-fit (column 0 2 5 7 9) '(a a b b b) #:var-smoothing 0))

(test-case "the statistics of five rows are worked by hand"
  (define fitted (five-seats))
  (check-equal? (gaussian-nb-result-classes fitted) '(a b))
  (check-equal? (counts fitted) '(2.0 3.0))
  (check-equal? (gaussian-nb-result-n-features-in fitted) 1)
  (check-relative (rows-of-theta fitted) '((1.0) (7.0)) 1e-15)
  (check-relative (rows-of-var fitted) (list '(1.0) (list (/ 8.0 3.0))) 1e-15)
  (check-relative (class-priors fitted) '(0.4 0.6) 1e-15)
  (check-equal? (gaussian-nb-result-epsilon fitted) 0.0))

(test-case "probabilities are Bayes' rule over normal densities"
  (define seats (five-seats))
  (check-close (probabilities seats (column 1 4 7))
               '((0.998925634 0.00107436610) (0.0613671065 0.938632894)
                                             (1.65803016e-08 0.99999998342))
               1e-9)
  (check-close (probabilities seats (column 1 4 7)) (by-the-formula seats '((1.0) (4.0) (7.0))) 1e-9)
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (check-close (probabilities fitted queries)
               (by-the-formula fitted (host-matrix->list* queries))
               1e-9))

(test-case "fitting every row twice changes nothing but the counts"
  (define-values (rows y) (three-classes))
  (define once (fit-rows rows y))
  (define twice (fit-rows (append rows rows) (append y y)))
  (check-equal? (counts twice) (map (lambda (n) (* 2 n)) (counts once)))
  (check-statistics-close twice once 1e-12)
  (check-close (probabilities twice queries) (probabilities once queries) 1e-9))

(define (scaled rows by)
  (for/list ([row (in-list rows)])
    (map (lambda (x) (* x by)) row)))

(test-case "data scaled by a power of two scale the statistics and keep the probabilities"
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (define want (probabilities fitted queries))
  (for ([m (in-range -20 21)])
    (define by (expt 2.0 m))
    (define grown (fit-rows (scaled rows by) y))
    (check-equal? (rows-of-theta grown) (scaled (rows-of-theta fitted) by))
    (check-equal? (rows-of-var grown) (scaled (rows-of-var fitted) (* by by)))
    (check-equal? (gaussian-nb-result-epsilon grown) (* by by (gaussian-nb-result-epsilon fitted)))
    (check-close (probabilities grown (list*->host-matrix (scaled (host-matrix->list* queries) by)))
                 want
                 1e-9)))

(test-case "priors weigh the probabilities"
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (define priors '(0.2 0.7 0.1))
  (define weighed (fit-rows rows y #:priors (list->host-vector priors)))
  (check-equal? (class-priors weighed) priors)
  (define want
    (for/list ([row (in-list (probabilities fitted queries))])
      (define shares (map (lambda (share p π) (/ (* share p) π)) row priors (class-priors fitted)))
      (map (lambda (share) (/ share (apply + shares))) shares)))
  (check-close (probabilities weighed queries) want 1e-9))

(test-case "a row's probabilities add up to 1 and are largest for the predicted class"
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (for ([row (in-list (probabilities fitted queries))]
        [label (in-list (gaussian-nb-predict fitted queries))])
    (check-within (apply + row) 1.0 1e-12)
    (for ([p (in-list row)])
      (check-true (<= 0.0 p 1.0)))
    (check-equal? label (list-ref '(a b c) (index-of row (apply max row))))))

(test-case "the first of equal classes wins"
  (define fitted (gaussian-nb-fit (column 0 2 0 2) '(a a b b)))
  (define asked (column -3 0 1 5))
  (check-equal? (gaussian-nb-predict fitted asked) '(a a a a))
  (check-within (probabilities fitted asked) (make-list 4 '(0.5 0.5)) 1e-12))

(define (shuffled seed rows y)
  (define pairs
    (parameterize ([current-pseudo-random-generator (make-pseudo-random-generator)])
      (random-seed seed)
      (shuffle (map cons rows y))))
  (values (map car pairs) (map cdr pairs)))

(test-case "the order of the rows does not matter"
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (for ([seed (in-range 5)])
    (define-values (moved-rows moved-y) (shuffled seed rows y))
    (define moved (fit-rows moved-rows moved-y))
    (check-equal? (counts moved) (counts fitted))
    (check-statistics-close moved fitted 1e-12)
    (check-equal? (gaussian-nb-predict moved queries) (gaussian-nb-predict fitted queries))))

(test-case "the order of integer rows changes no bit where class sizes are powers of two"
  (define rows
    (for/list ([row (in-list (noise-rows 56 3))])
      (map (lambda (x) (floor (* 100 x))) row)))
  (define y (append (make-list 8 'a) (make-list 16 'b) (make-list 32 'c)))
  (define fitted (fit-rows rows y))
  (for ([seed (in-range 5)])
    (define-values (moved-rows moved-y) (shuffled seed rows y))
    (define moved (fit-rows moved-rows moved-y))
    (check-equal? (rows-of-theta moved) (rows-of-theta fitted))
    (check-equal? (rows-of-raw-var moved) (rows-of-raw-var fitted))))

(define many-threads (min 8 most-threads))

(define (on-threads threads thunk)
  (parameterize ([current-thread-count threads])
    (thunk)))

(test-case "threads change no bit, alone or side by side"
  (define X (noise 4000 20))
  (define y (cycle 4000 0 1 2 3 4))
  (define (answers)
    (define fitted (gaussian-nb-fit X y))
    (list (statistics fitted) (gaussian-nb-predict fitted X) (probabilities fitted X)))
  (define want (on-threads 1 answers))
  (check-true (equal? (on-threads many-threads answers) want))
  (define side-by-side
    (for/list ([threads (in-list (list 1 many-threads))])
      (thread #:keep 'results (lambda () (on-threads threads answers)))))
  (for ([got (in-list (map thread-wait side-by-side))])
    (check-true (equal? got want))))

(test-case "a row's answer has the same bits alone as among 1,000 others"
  (for ([cols (in-list '(1 3 20))])
    (define rows (noise-rows 1001 cols))
    (define fitted (fit-rows rows (cycle 1001 'a 'b 'c)))
    (define together (list*->host-matrix rows))
    (define labels (gaussian-nb-predict fitted together))
    (define shares (probabilities fitted together))
    (for ([place (in-list '(0 1 254 255 256 257 511 512 600 767 768 999 1000))])
      (define alone (list*->host-matrix (list (list-ref rows place))))
      (check-equal? (gaussian-nb-predict fitted alone) (list (list-ref labels place)))
      (check-equal? (probabilities fitted alone) (list (list-ref shares place))))))

(test-case "names in the reverse order reverse the classes"
  (define-values (rows y) (three-classes))
  (define fitted (fit-rows rows y))
  (define renamed
    (fit-rows rows (map (lambda (class) (cdr (assq class '((a . z) (b . y) (c . x))))) y)))
  (check-equal? (gaussian-nb-result-classes renamed) '(x y z))
  (check-equal? (rows-of-theta renamed) (reverse (rows-of-theta fitted)))
  (check-equal? (rows-of-var renamed) (reverse (rows-of-var fitted)))
  (check-within (probabilities renamed queries) (map reverse (probabilities fitted queries)) 1e-12))

(test-case "every kind of label gives the same fit, and comes back as it was given"
  (define-values (rows y) (three-classes))
  (define symbols (fit-rows rows y))
  (define codes
    (map (lambda (label) (index-of '(a b c) label)) (gaussian-nb-predict symbols queries)))
  (for ([labels (in-list '((-3 0 12) ("a" "b" "c")))])
    (define fitted (fit-rows rows (apply cycle 90 labels)))
    (check-equal? (gaussian-nb-result-classes fitted) labels)
    (check-equal? (statistics fitted) (statistics symbols))
    (check-equal? (gaussian-nb-predict fitted queries)
                  (map (lambda (code) (list-ref labels code)) codes)))
  (define by-vector (fit-rows rows (list->host-vector (cycle 90 0 1 2))))
  (check-equal? (statistics by-vector) (statistics symbols))
  (define predicted (gaussian-nb-predict by-vector queries))
  (check-equal? (host-vector-dtype predicted) 'int64)
  (check-equal? (host-vector->list predicted) codes))

(test-case "a fit and its predictions leave their arguments as they were"
  (define-values (rows _) (three-classes))
  (define X (list*->host-matrix rows))
  (define y (list->host-vector (cycle 90 0 1 2)))
  (define priors (list->host-vector '(0.2 0.7 0.1)))
  (define asked (noise 30 4 #:seed 6))
  (define fitted (gaussian-nb-fit X y #:priors priors))
  (gaussian-nb-predict fitted asked)
  (gaussian-nb-predict-proba fitted asked)
  (check-equal? (host-matrix->list* X) rows)
  (check-equal? (host-vector->list y) (cycle 90 0 1 2))
  (check-equal? (host-vector->list priors) '(0.2 0.7 0.1))
  (check-equal? (host-matrix->list* asked) (host-matrix->list* queries)))

(test-case "params are the keywords, and a keyword beside them wins"
  (check-equal? (gaussian-nb-params) '#hasheq((priors . #f) (var-smoothing . 1e-9)))
  (define-values (rows y) (three-classes))
  (define X (list*->host-matrix rows))
  (define priors (list->host-vector '(0.2 0.7 0.1)))
  (define params (gaussian-nb-params #:priors priors #:var-smoothing 0.5))
  (check-equal? (statistics (gaussian-nb-fit X y #:params params))
                (statistics (gaussian-nb-fit X y #:priors priors #:var-smoothing 0.5)))
  (check-equal? (statistics (gaussian-nb-fit X y #:params params #:var-smoothing 0.25))
                (statistics (gaussian-nb-fit X y #:priors priors #:var-smoothing 0.25))))

(test-case "one class has a probability of 1"
  (define fitted (gaussian-nb-fit (column 1 2 4) '(only only only)))
  (check-equal? (probabilities fitted (column 0 2 9)) '((1.0) (1.0) (1.0)))
  (check-equal? (gaussian-nb-predict fitted (column 0 2 9)) '(only only only)))

(test-case "a class of one row has a variance of epsilon and is predicted at its row"
  (define fitted (gaussian-nb-fit (column 0 1 2 9) '(many many many one)))
  (match-define (list _ (list raw)) (rows-of-raw-var fitted))
  (match-define (list _ (list var)) (rows-of-var fitted))
  (check-equal? raw 0.0)
  (check-equal? var (gaussian-nb-result-epsilon fitted))
  (check-equal? (gaussian-nb-predict fitted (column 1 9)) '(many one)))

(test-case "a constant column has a variance of epsilon and tells the classes nothing"
  (define-values (rows y) (three-classes))
  (define (with-fives narrow)
    (map (lambda (row) (append row '(5.0))) narrow))
  (define fitted (fit-rows rows y))
  (define wider (fit-rows (with-fives rows) y))
  (define (last-column table)
    (append* (map (lambda (row) (take-right row 1)) table)))
  (check-equal? (last-column (rows-of-raw-var wider)) '(0.0 0.0 0.0))
  (check-equal? (last-column (rows-of-var wider)) (make-list 3 (gaussian-nb-result-epsilon wider)))
  (check-close (probabilities wider (list*->host-matrix (with-fives (host-matrix->list* queries))))
               (probabilities fitted queries)
               1e-9))

;; The count, mean and variance of a class's column over two parts of its rows.
(define (joined n-a mean-a var-a n-b mean-b var-b)
  (define n (+ n-a n-b))
  (list n
        (/ (+ (* n-a mean-a) (* n-b mean-b)) n)
        (/ (+ (* n-a var-a) (* n-b var-b) (* (/ (* n-a n-b) n) (sqr (- mean-a mean-b)))) n)))

(define (joined-fits a b var-smoothing)
  (define cells
    (for/list ([n-a (in-list (counts a))]
               [n-b (in-list (counts b))]
               [means-a (in-list (rows-of-theta a))]
               [means-b (in-list (rows-of-theta b))]
               [vars-a (in-list (rows-of-raw-var a))]
               [vars-b (in-list (rows-of-raw-var b))])
      (for/list ([mean-a (in-list means-a)]
                 [mean-b (in-list means-b)]
                 [var-a (in-list vars-a)]
                 [var-b (in-list vars-b)])
        (joined n-a mean-a var-a n-b mean-b var-b))))
  (define spreads
    (for/list ([column (in-list (apply map list cells))])
      (define total (apply + (map car column)))
      (define mean
        (/ (for/sum ([cell (in-list column)])
                    (match cell
                      [(list n m _) (* n m)]))
           total))
      (/ (for/sum ([cell (in-list column)])
                  (match cell
                    [(list n m v) (* n (+ v (sqr (- m mean))))]))
         total)))
  (define (part place)
    (for/list ([row (in-list cells)])
      (map (lambda (cell) (list-ref cell place)) row)))
  (values (map car (part 0)) (part 1) (part 2) (* var-smoothing (apply max spreads))))

(test-case "the fits of two parts of the rows hold what the fit of all rows needs"
  (define-values (rows y) (three-classes))
  ;; The last column's variance is far below epsilon, which a variance with it would hide.
  (define uneven
    (for/list ([row (in-list rows)])
      (match row
        [(list a b c d) (list a (* 100 b) (- c 40) (* 1e-9 d))])))
  (define whole (fit-rows uneven y))
  (for ([split (in-list '(5 37 45))])
    (define (part keep? xs)
      (for/list ([x (in-list xs)]
                 [place (in-naturals)]
                 #:when (keep? place split))
        x))
    (define-values (counted theta raw-var epsilon)
      (joined-fits (fit-rows (part < uneven) (part < y))
                   (fit-rows (part >= uneven) (part >= y))
                   1e-9))
    (check-equal? counted (counts whole))
    (check-relative theta (rows-of-theta whole) 1e-12)
    (check-relative raw-var (rows-of-raw-var whole) 1e-12)
    (check-relative (list epsilon) (list (gaussian-nb-result-epsilon whole)) 1e-12)))

(test-case "a class with a prior of 0 is never predicted"
  (define fitted (gaussian-nb-fit (column 0 1 3 4) '(a a b b) #:priors (floats 0 1)))
  (define asked (column 0 0.5 1 4))
  (check-equal? (gaussian-nb-predict fitted asked) '(b b b b))
  (check-equal? (probabilities fitted asked) (make-list 4 '(0.0 1.0)))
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
               [procedure (in-list (cons (cons 'gaussian-nb-fit #f) predictions))])
     (match-define (cons who predict) procedure)
     (cons (format "~a: X: expected finite values, got ~a at row 2, column 1" who value)
           (lambda ()
             (if predict
                 (predict fitted X)
                 (gaussian-nb-fit X '(a a b b))))))))

(define (label-refusal shown)
  (string-append "gaussian-nb-fit: y: expected an int64 host-vector, or a list of exact integers, "
                 "strings or symbols, got "
                 shown))

(test-case "what cannot be fitted is refused"
  (define y '(a a b b))
  (check-refusals
   ["gaussian-nb-fit: X: expected a host-matrix, got 5" (gaussian-nb-fit 5 y)]
   [(label-refusal "'(1.0 1.0 2.0 2.0)") (gaussian-nb-fit four '(1.0 1.0 2.0 2.0))]
   [(label-refusal "'(a \"a\" b b)") (gaussian-nb-fit four '(a "a" b b))]
   [(label-refusal "'()") (gaussian-nb-fit four '())]
   [(label-refusal "'a") (gaussian-nb-fit four 'a)]
   [(label-refusal (format "~e" (floats 0 0 1 1))) (gaussian-nb-fit four (floats 0 0 1 1))]
   ["gaussian-nb-fit: y: expected 4 elements, got 3" (gaussian-nb-fit four '(a a b))]
   ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got -1e-9"
    (gaussian-nb-fit four y #:var-smoothing -1e-9)]
   ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got +inf.0"
    (gaussian-nb-fit four y #:var-smoothing +inf.0)]
   ["gaussian-nb-fit: var-smoothing: expected a finite real of at least 0, got +nan.0"
    (gaussian-nb-fit four y #:var-smoothing +nan.0)]
   ["gaussian-nb-fit: priors: expected a host-vector, got '(0.5 0.5)"
    (gaussian-nb-fit four y #:priors '(0.5 0.5))]
   ["gaussian-nb-fit: priors: expected 2 elements, got 3" (fit-with-priors 0.25 0.25 0.5)]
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
    (gaussian-nb-fit (column -9e153 9e153) '(a a) #:var-smoothing 1.5)]
   ["gaussian-nb-fit: X: column 0 has no variance in class 'a, and var-smoothing adds none"
    (gaussian-nb-fit (column 7) '(a))]
   ["gaussian-nb-fit: X: column 0 has no variance in class \"a\", and var-smoothing adds none"
    (gaussian-nb-fit (list*->host-matrix '((5 1) (5 1) (5 1))) '("b" "a" "a"))]
   ["gaussian-nb-fit: X: column 1 has no variance in class 3, and var-smoothing adds none"
    (gaussian-nb-fit (list*->host-matrix '((0 1) (1 2) (0 5) (1 5) (2 5)))
                     '(1 1 3 3 3)
                     #:var-smoothing 0)]))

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
