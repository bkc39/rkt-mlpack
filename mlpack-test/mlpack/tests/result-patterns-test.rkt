#lang racket/base

(require (only-in racket/list append* range)
         (only-in racket/match == match-define)
         rackunit
         (only-in "private/model-probes.rkt" ->data probe-fit probe-name probes))

;; Each type, whether its struct is exported whole, and its pattern's keywords: a
;; whole type's in its fields' order.
(define types
  '((kmeans-result whole centroids labels inertia n-iter)
    (dbscan-result whole labels core-sample-indices)
    (mean-shift-result whole centroids labels n-iter)
    (single-linkage-result whole labels children distances)
    (pca-result whole
                components
                explained-variance
                explained-variance-ratio
                singular-values
                mean
                noise-variance)
    (tsvd-result whole components explained-variance explained-variance-ratio singular-values)
    (nmf-result whole components reconstruction-err n-iter)
    (kernel-pca-result whole eigenvalues eigenvectors)
    (nystroem-result whole components kernel gamma degree coef0)
    (radical-result whole components mixing mean)
    (standard-scaler-result whole mean scale with-mean)
    (min-max-scaler-result whole data-min data-max scale min)
    (max-abs-scaler-result whole scale)
    (kernel-density-result opaque n-samples-fit n-features-in bandwidth)
    (nearest-neighbors-result opaque n-samples-fit n-features-in)
    (kneighbors-classifier-result opaque classes n-samples-fit n-features-in)
    (kneighbors-regressor-result opaque n-samples-fit n-features-in)
    (decision-tree-classifier-result opaque classes n-features-in depth n-leaves feature-importances)
    (decision-tree-regressor-result opaque n-features-in depth n-leaves feature-importances)
    (random-forest-classifier-result opaque classes n-features-in feature-importances)
    (extra-trees-classifier-result opaque classes n-features-in feature-importances)
    (random-forest-regressor-result opaque n-features-in feature-importances)
    (extra-trees-regressor-result opaque n-features-in feature-importances)
    (adaboost-classifier-result opaque classes n-features-in estimator-weights)))

(define names (map car types))
(define whole-types (filter (lambda (type) (eq? (cadr type) 'whole)) types))
(define opaque-names (map car (filter (lambda (type) (eq? (cadr type) 'opaque)) types)))

(define-namespace-anchor here)

(define programs (namespace-anchor->empty-namespace here))

(parameterize ([current-namespace programs])
  (for-each namespace-require '(racket/base racket/match mlpack)))

(define (evaluate form)
  (parameterize ([current-namespace programs])
    (eval form)))

(define (matcher . clauses)
  (evaluate (cons 'match-lambda clauses)))

;; What a program's syntax error says, and the part of the program that it blames.
(define (refusal form)
  (with-handlers ([exn:fail:syntax? (lambda (e)
                                      (list (exn-message e)
                                            (syntax->datum (car (exn:fail:syntax-exprs e)))))])
    (parameterize ([error-print-source-location #f])
      (evaluate form))
    'accepted))

(define (key->keyword key)
  (string->keyword (symbol->string key)))

(define (accessor name key)
  (string->symbol (format "~a-~a" name key)))

(define (predicate name)
  (string->symbol (format "~a?" name)))

(define (fitted name)
  (define wanted (symbol->string name))
  ((probe-fit (findf (lambda (p) (equal? (probe-name p) wanted)) probes))))

(define (by-accessor name keys m)
  (for/list ([key (in-list keys)])
    ((evaluate (accessor name key)) m)))

(define (check-matched name keys pattern)
  (define m (fitted name))
  (define matched ((matcher (list pattern (cons 'list keys))) m))
  (check-equal? (map ->data matched) (map ->data (by-accessor name keys m)) (symbol->string name)))

(define (sorted symbols)
  (sort symbols symbol<?))

(define (exports-at-phase-0 exports)
  (map car (cdr (assv 0 exports))))

(define (matching-names rx symbols)
  (sorted (filter (lambda (name) (regexp-match? rx (symbol->string name))) symbols)))

(test-case "the table holds every result type that mlpack exports, and all its accessors"
  (define-values (variables syntaxes) (module->exports 'mlpack))
  (define values-exported (exports-at-phase-0 variables))
  (check-equal? (matching-names #rx"-result[?]$" values-exported) (sorted (map predicate names)))
  (check-equal? (matching-names #rx"-result$" (exports-at-phase-0 syntaxes)) (sorted names))
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (check-equal? (matching-names (regexp (format "^~a-" name)) values-exported)
                  (sorted (map (lambda (key) (accessor name key)) keys)))))

(test-case "a keyword matches what its accessor gives"
  (for* ([type (in-list types)]
         [key (in-list (cddr type))])
    (check-matched (car type) (list key) (list (car type) (key->keyword key) key))))

(test-case "all the keywords match together, in any order"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (define arguments
      (for/list ([key (in-list (reverse keys))])
        (list (key->keyword key) key)))
    (check-matched name keys (cons name (append* arguments)))))

(test-case "a keyword alone binds its own name"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (check-matched name keys (cons name (map key->keyword keys)))))

(test-case "a pattern without keywords matches every value of its own type and no other"
  (define matchers
    (for/list ([name (in-list names)])
      (matcher `[(,name) #t] `[_ #f])))
  (define (matching v)
    (for/list ([name (in-list names)]
               [matches? (in-list matchers)]
               #:when (matches? v))
      name))
  (for ([name (in-list names)])
    (check-equal? (matching (fitted name)) (list name)))
  (check-equal? (matching 5) '()))

(test-case "a keyword's pattern can refuse, and no accessor is given another type's value"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (define arguments (append* (map (lambda (key) (list (key->keyword key) '(? void?))) keys)))
    (define refuses (matcher (list (cons name arguments) ''matched) `[(,name) 'refused] `[_ 'other]))
    (check-equal? (refuses (fitted name)) 'refused (symbol->string name))
    (check-equal? (refuses 5) 'other (symbol->string name))))

(test-case "a type exported whole keeps its constructor, positional pattern and struct-copy"
  (for ([type (in-list whole-types)])
    (match-define (list* name _ fields) type)
    (define m (fitted name))
    (define stored (by-accessor name fields m))
    (define by-position (matcher (list (cons name fields) (cons 'list fields))))
    (define by-struct (matcher (list (list 'struct name fields) (cons 'list fields))))
    (define change (evaluate `(lambda (value) (struct-copy ,name value [,(car fields) 'changed]))))
    (define numbers (range (length fields)))
    (check-equal? (by-position m) stored (symbol->string name))
    (check-equal? (by-struct (apply (evaluate name) stored)) stored (symbol->string name))
    (check-equal? (by-position (evaluate (cons name numbers))) numbers (symbol->string name))
    (check-equal? (by-position (change m)) (cons 'changed (cdr stored)) (symbol->string name))))

(test-case "a module can export a type again whole, and its name keeps both patterns"
  (for-each evaluate
            '((module again racket/base
                (require mlpack)
                (provide (struct-out kmeans-result)))
              (module user racket/base
                (require 'again
                         racket/match)
                (provide found)
                (define found
                  (match (kmeans-result 'c 'l 0.5 3)
                    [(and (kmeans-result _ l _ _) (kmeans-result #:n-iter)) (list l n-iter)])))))
  (check-equal? (evaluate '(dynamic-require ''user 'found)) '(l 3)))

(define (keywords-of name)
  (map key->keyword (cddr (assq name types))))

(define (keyword-expected name)
  (format "~a: expected a keyword from ~s" name (keywords-of name)))

(define kmeans-keyword (keyword-expected 'kmeans-result))
(define density-keyword (keyword-expected 'kernel-density-result))
(define twice "kmeans-result: duplicate keyword")
(define mixed "kmeans-result: expected patterns by position or by keyword, not both")

(define refused-patterns
  `(((kmeans-result #:label l) ,kmeans-keyword #:label)
    ((kernel-density-result #:tree t) ,density-keyword #:tree)
    ((kernel-density-result t n) ,density-keyword t)
    ((kernel-density-result #:bandwidth h n) ,density-keyword n)
    ((kmeans-result #:labels #:inertia i #:labels l) ,twice #:labels)
    ((kmeans-result #:labels l i) ,mixed i)
    ((kmeans-result c #:labels l) ,mixed c)))

(test-case "a wrong pattern is refused, and the part that is wrong is blamed"
  (for ([row (in-list refused-patterns)])
    (match-define (cons pattern expected) row)
    (check-equal? (refusal (list 'match-lambda (list pattern 1))) expected)))

(test-case "every type's pattern refuses an unknown keyword with the ones it takes"
  (for ([name (in-list names)])
    (check-equal? (refusal (list 'match-lambda (list (list name '#:none) 1)))
                  (list (keyword-expected name) '#:none))))

(test-case "a type with a private field is a pattern only"
  (define message "only a match pattern: a result comes from a fit or a saved model")
  (for* ([name (in-list opaque-names)]
         [form (in-list (list name (list name 1 2)))])
    (check-equal? (refusal form) (list (format "~a: ~a" name message) form))))

(define (structure-uses name)
  (list (list 'struct-copy name 5)
        (list 'match-lambda (list (list 'struct name '_) 1))
        (list 'module 'whole 'racket/base '(require mlpack) (list 'provide (list 'struct-out name)))))

(test-case "a type with a private field is no structure type outside its module"
  (for* ([name (in-list opaque-names)]
         [form (in-list (structure-uses name))])
    (check-match (refusal form) (list (? string?) (== name)))))
