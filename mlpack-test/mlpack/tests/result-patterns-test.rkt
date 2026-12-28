#lang racket/base

(require (only-in mlpack/core exn:fail:mlpack? list->host-vector)
         (only-in mlpack/mixture
                  categorical-hmm-fit
                  gaussian-hmm-fit
                  gaussian-mixture-fit
                  gmm-hmm-fit)
         (only-in racket/list append-map filter-map remove-duplicates)
         (only-in racket/match == match match-define match-lambda)
         rackunit
         (only-in "private/model-probes.rkt" ->data probe-fit probe-name probes three-rows))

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
    (adaboost-classifier-result opaque classes n-features-in estimator-weights)
    (categorical-hmm-result whole startprob transmat emissionprob converged n-iter log-likelihood)
    (gaussian-hmm-result whole startprob transmat means covariances converged n-iter log-likelihood)
    (gmm-hmm-result whole
                    startprob
                    transmat
                    weights
                    means
                    covariances
                    converged
                    n-iter
                    log-likelihood)
    (gaussian-mixture-result whole weights means covariances converged n-iter lower-bound)
    (gaussian-nb-result opaque classes class-count class-prior theta var epsilon n-features-in)))

(define names (map car types))
(define whole-types
  (filter (match-lambda
            [(list* _ 'whole _) #t]
            [_ #f])
          types))
(define opaque-names
  (filter-map (match-lambda
                [(list* name 'opaque _) name]
                [_ #f])
              types))

(define-namespace-anchor here)

(define programs (namespace-anchor->empty-namespace here))

(parameterize ([current-namespace programs])
  (for-each namespace-require
            '(mlpack racket/base
                     racket/match
                     (for-syntax racket/base
                                 racket/match
                                 racket/struct-info))))

(define (evaluate form)
  (parameterize ([current-namespace programs])
    (eval form)))

(define (matcher . clauses)
  (evaluate (cons 'match-lambda clauses)))

;; What a program's syntax error says, and the part of the program that it blames.
(define (refusal form)
  (with-handlers ([exn:fail:syntax? (lambda (e)
                                      (match-define (cons blamed _) (exn:fail:syntax-exprs e))
                                      (list (exn-message e) (syntax->datum blamed)))])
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

(define (other-values name fields)
  (match name
    ['categorical-hmm-result
     (by-accessor name fields (categorical-hmm-fit (list->host-vector '(0 1 1)) #:n-components 2))]
    ['gaussian-hmm-result (by-accessor name fields (gaussian-hmm-fit three-rows #:n-components 2))]
    ['gmm-hmm-result (by-accessor name fields (gmm-hmm-fit three-rows #:n-components 2))]
    ['gaussian-mixture-result
     (by-accessor name fields (gaussian-mixture-fit three-rows #:n-components 2))]
    [_ fields]))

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
  ;; hmm-result? holds for each of several types.
  (check-equal? (matching-names #rx"-result[?]$" (remq 'hmm-result? values-exported))
                (sorted (map predicate names)))
  (check-equal? (matching-names #rx"-result$" (exports-at-phase-0 syntaxes))
                (sorted (cons 'let-result names)))
  (check-false (memq 'prop:accessors values-exported))
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (check-equal? (matching-names (regexp (format "^~a-" name)) values-exported)
                  (sorted (map (lambda (key) (accessor name key)) keys)))))

(test-case "a keyword matches what its accessor gives"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (for ([key (in-list keys)])
      (check-matched name (list key) (list name (key->keyword key) key)))))

(test-case "all the keywords match together, in any order"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (define arguments (append-map (lambda (key) (list (key->keyword key) key)) (reverse keys)))
    (check-matched name keys (cons name arguments))))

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
    (define arguments (append-map (lambda (key) (list (key->keyword key) '(? void?))) keys))
    (define refuses (matcher (list (cons name arguments) ''matched) `[(,name) 'refused] `[_ 'other]))
    (check-equal? (refuses (fitted name)) 'refused (symbol->string name))
    (check-equal? (refuses 5) 'other (symbol->string name))))

(test-case "a type exported whole keeps its constructor, positional pattern and struct-copy"
  (for ([type (in-list whole-types)])
    (match-define (list* name _ fields) type)
    (match-define (cons first-field _) fields)
    (define m (fitted name))
    (define stored (by-accessor name fields m))
    (match-define (cons _ kept) stored)
    (define by-position (matcher (list (cons name fields) (cons 'list fields))))
    (define by-struct (matcher (list (list 'struct name fields) (cons 'list fields))))
    (define change
      (evaluate `(lambda (value changed) (struct-copy ,name value [,first-field changed]))))
    (define others (other-values name fields))
    (match-define (cons changed _) others)
    (check-equal? (by-position m) stored (symbol->string name))
    (check-equal? (by-struct (apply (evaluate name) stored)) stored (symbol->string name))
    (check-equal? (by-position (apply (evaluate name) others)) others (symbol->string name))
    (check-equal? (by-position (change m changed)) (cons changed kept) (symbol->string name))))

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

(define (message-of form)
  (with-handlers ([exn:fail? exn-message])
    (evaluate form)
    'accepted))

(define (constructor-of name)
  (evaluate `(let-syntax ([constructor (lambda (_)
                                         (define info (syntax-local-value #',name))
                                         (match-define (list* _ id _) (extract-struct-info info))
                                         #`'#,id)])
               (constructor))))

(test-case "a whole type's constructor has the type's name"
  (for ([type (in-list whole-types)])
    (match-define (list* name _ _) type)
    (check-equal? (constructor-of name) name)
    (check-equal? (object-name (evaluate name)) name)
    (check-regexp-match (format "^~a: arity mismatch" name) (message-of (list name)))))

(define (with-contracted name fields contract)
  (define module-name (string->symbol (symbol->string (gensym name))))
  (evaluate `(module ,module-name racket/base
               (require mlpack
                        racket/contract/base)
               (provide (contract-out
                         (struct ,name ,(map (lambda (field) (list field contract)) fields))))))
  (lambda (form)
    `(let ()
       (local-require ',module-name)
       ,form)))

(define (message-under-contract name fields)
  (define program (with-contracted name fields 'number?))
  (message-of (program (cons name (map (lambda (_) ''wrong) fields)))))

(test-case "a result type exported again with contract-out has no keyword pattern"
  (for ([type (in-list whole-types)])
    (match-define (list* name _ fields) type)
    (define program (with-contracted name fields 'any/c))
    (define (matcher-program . clauses)
      (program (cons 'match-lambda clauses)))
    (define m (fitted name))
    (define others (other-values name fields))
    (define made (apply (evaluate (program name)) others))
    (define by-position (evaluate (matcher-program (list (cons name fields) (cons 'list fields)))))
    (check-equal? (by-position made) others)
    (check-equal? (map ->data (by-position m)) (map ->data (by-accessor name fields m)))
    (define keywords (map key->keyword fields))
    (define by-keyword (evaluate (matcher-program `[,(cons name keywords) 'matched] `[_ 'other])))
    (check-equal? (by-keyword made) 'other)
    (check-regexp-match #rx"^match: .* number of fields for structure"
                        (message-of (matcher-program (list (cons name (append keywords fields))
                                                           ''matched))))))

(test-case "after contract-out, a keyword pattern of as many items as fields matches no result"
  (define program (with-contracted 'kmeans-result '(centroids labels inertia n-iter) 'any/c))
  (define (inertia-by pattern)
    (evaluate (program `(match-lambda
                          [,pattern i]
                          [_ 'no-match]))))
  (define m (fitted 'kmeans-result))
  (check-equal? ((inertia-by '(kmeans-result #:inertia i #:labels l)) m) 'no-match)
  (check-equal? ((inertia-by '(kmeans-result _ _ i _)) m) ((evaluate 'kmeans-result-inertia) m)))

(test-case "a contract put on a whole type's fields names the type, and the place of its declaration"
  (for ([type (in-list whole-types)])
    (match-define (list* name _ fields) type)
    (define message (message-under-contract name fields))
    (check-regexp-match (format "^~a: contract violation" name) message)
    (check-regexp-match #rx"\n  at: [^\n]*/private/[a-z-]+[.]rkt:" message)
    (check-false (regexp-match? #rx"define-result[.]rkt" message) message)))

(define (keywords-of name)
  (match-define (list* _ _ keys) (assq name types))
  (map key->keyword keys))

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

(define (dotted-refusal name)
  (refusal (list 'match-lambda (list (cons name '(c . l)) 1))))

(test-case "a dotted pattern is refused as any structure type's is"
  (check-equal? (dotted-refusal 'kmeans-result) (dotted-refusal 'arity-at-least)))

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

(define never-public-fields '(averages n-neighbors radius rtol tree vector? votes weights))
(define public-names (remove-duplicates (append-map cddr types)))

(define (outcome proc . arguments)
  (with-handlers ([exn:fail:mlpack? exn-message])
    (->data (apply proc arguments))))

(define (binding clauses . body)
  `(lambda (fit) ;; noqa
     (let-result ,clauses
       ,@body)))

(test-case "let-result gives any type's accessor by its name, and refuses a name the type lacks"
  (define by-name
    (for/list ([key (in-list (append public-names never-public-fields))])
      (cons key (evaluate (binding `([(,key) fit]) key)))))
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (define m (fitted name))
    (for ([entry (in-list by-name)])
      (match-define (cons key get) entry)
      (check-equal? (outcome get m)
                    (if (memq key keys)
                        (->data ((evaluate (accessor name key)) m))
                        (format "let-result: ~a has no accessor ~a, only ~s" name key keys))))))

(test-case "let-result binds all of a type's accessors at once, each under its own name or another"
  (for ([type (in-list types)])
    (match-define (list* name _ keys) type)
    (define m (fitted name))
    (define given (map ->data (by-accessor name keys m)))
    (define new-names (map (lambda (key) (accessor 'new key)) keys))
    (define renamed (reverse (map list new-names keys)))
    (define (bound bindings wanted)
      (map ->data ((evaluate (binding `([,bindings fit]) (cons 'list wanted))) m)))
    (check-equal? (bound keys keys) given (symbol->string name))
    (check-equal? (bound renamed new-names) given (symbol->string name))))

(define not-results
  '(((labels [n n-iter]) 5 "let-result: (labels n-iter): expected a result, got 5")
    (() "fit" "let-result: (): expected a result, got \"fit\"")))

(test-case "let-result refuses a value that is no result, and says which clause gave it"
  (for ([row (in-list not-results)])
    (match-define (list bindings value message) row)
    (define bound (evaluate (binding `([([first labels]) fit] [,bindings ,value]) 'first)))
    (check-equal? (outcome bound (fitted 'kmeans-result)) message)))

(test-case "let-result takes a value of a user's subtype as one of its parent type"
  (define make
    (evaluate '(let ()
                 (struct noted kmeans-result ())
                 noted)))
  (check-equal? ((evaluate (binding '([(labels) fit]) 'labels)) (make 'c 'l 0.5 3)) 'l))

(define bad-clauses "let-result: expected clauses ([(name ...) result] ...)")
(define bad-clause "let-result: expected a clause [(name ...) result]")
(define bad-name "let-result: expected a name or [name accessor]")
(define duplicate "let-result: duplicate name")

(define refused-clauses
  `((([labels fit]) ,bad-clause [labels fit])
    (([(labels)]) ,bad-clause [(labels)])
    (([(labels) fit 3]) ,bad-clause [(labels) fit 3])
    ((labels fit) ,bad-clause labels)
    (fit ,bad-clauses fit)
    (([(labels) fit] . more) ,bad-clauses ([(labels) fit] . more))
    (([(labels #:n-iter) fit]) ,bad-name #:n-iter)
    (([([n]) fit]) ,bad-name [n])
    (([([n 5]) fit]) ,bad-name [n 5])
    (([([n n-iter more]) fit]) ,bad-name [n n-iter more])
    (([(labels inertia labels) fit]) ,duplicate labels)
    (([(labels) fit] [([labels n-iter]) fit]) ,duplicate labels)))

(test-case "a malformed let-result is refused, and the part that is wrong is blamed"
  (for ([row (in-list refused-clauses)])
    (match-define (cons clauses expected) row)
    (check-equal? (refusal `(let-result ,clauses
                              1))
                  expected))
  (define without-body (list 'let-result '([(labels) fit])))
  (check-equal? (refusal without-body) (list "let-result: expected a body" without-body))
  (define nothing '(define-values () (values)))
  (check-equal? (refusal `(let-result ()
                            ,nothing))
                (list "begin (possibly implicit): the last form is not an expression" nothing)))
