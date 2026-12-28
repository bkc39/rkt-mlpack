#lang racket/base

(require mlpack/core
         (only-in mlpack/core/private/labels encode-labels)
         (only-in (submod mlpack/tree/private/decision-tree-classifier model)
                  decision-tree-classifier-result)
         (only-in (submod mlpack/tree/private/decision-tree-regressor model)
                  decision-tree-regressor-result)
         (only-in mlpack/tree/private/flat-tree flat-tree)
         (only-in (submod mlpack/tree/private/forest model)
                  extra-trees-classifier-result
                  extra-trees-regressor-result
                  random-forest-classifier-result
                  random-forest-regressor-result)
         (only-in racket/match match-define)
         rackunit
         (only-in "private/laws.rkt" check-all-refusals check-cheap-refusals huge huge-shown))

;; Each tree is one leaf.
(define (leaves trees width)
  (define (each x)
    (list->host-vector (build-list trees (lambda (_) x))))
  (flat-tree 1
             width
             (list->host-vector (build-list (add1 trees) values))
             (each -2)
             (each -1)
             (each -1)
             (each 1)
             (each -2.0)
             (each 1.0)
             (each 0.0)
             (list*->host-matrix (build-list trees
                                             (lambda (_) (build-list width (lambda (_) 1.0)))))))

(define makers
  (hasheq 'decision-tree-classifier-result decision-tree-classifier-result
          'random-forest-classifier-result random-forest-classifier-result
          'extra-trees-classifier-result extra-trees-classifier-result
          'decision-tree-regressor-result (lambda (tree _) (decision-tree-regressor-result tree))
          'random-forest-regressor-result random-forest-regressor-result
          'extra-trees-regressor-result extra-trees-regressor-result))

(define (make-with name tree classes)
  ((hash-ref makers name) tree (and classes (encode-labels 'by-hand classes (length classes)))))

(define (make name trees width classes)
  (make-with name (leaves trees width) classes))

(define refused
  '((decision-tree-classifier-result 1 3 (a b) "the tree has 3 outputs for 2 classes")
    (decision-tree-classifier-result 1 3 (a b c d) "the tree has 3 outputs for 4 classes")
    (decision-tree-classifier-result 2 2 (a b) "2 trees, not 1")
    (random-forest-classifier-result 2 3 (a b) "the tree has 3 outputs for 2 classes")
    (random-forest-classifier-result 2 3 (a b c d) "the tree has 3 outputs for 4 classes")
    (extra-trees-classifier-result 2 3 (a b) "the tree has 3 outputs for 2 classes")
    (extra-trees-classifier-result 2 3 (a b c d) "the tree has 3 outputs for 4 classes")
    (decision-tree-regressor-result 1 2 #f "the tree has 2 outputs, not 1")
    (decision-tree-regressor-result 2 1 #f "2 trees, not 1")
    (random-forest-regressor-result 2 2 #f "the tree has 2 outputs, not 1")
    (extra-trees-regressor-result 2 2 #f "the tree has 2 outputs, not 1")))

(test-case "a result made by hand whose tree and labels disagree is refused where it is made"
  (check-all-refusals (for/list ([row (in-list refused)])
                        (match-define (list name trees width classes message) row)
                        (cons (format "~a: ~a" name message)
                              (lambda () (make name trees width classes))))))

(define accepted
  '((decision-tree-classifier-result 1 2 (a b)) (random-forest-classifier-result 2 2 (a b))
                                                (extra-trees-classifier-result 2 1 (a))
                                                (decision-tree-regressor-result 1 1 #f)
                                                (random-forest-regressor-result 2 1 #f)
                                                (extra-trees-regressor-result 2 1 #f)))

(test-case "a result made by hand whose tree and labels agree is made"
  (for ([row (in-list accepted)])
    (check-not-exn (lambda () (apply make row)) (format "~a" row))))

(test-case "a result made by hand whose tree is no flat-tree is refused in the field's name"
  (check-all-refusals (for/list ([row (in-list accepted)])
                        (match-define (list name _ _ classes) row)
                        (cons (format "~a: tree: expected a flat-tree, got 'a" name)
                              (lambda () (make-with name 'a classes))))))

(test-case "a result made by hand whose tree or labels are a huge number is refused with a short message"
  (check-cheap-refusals
   [(string-append "decision-tree-regressor-result: tree: expected a flat-tree, got " huge-shown)
    (decision-tree-regressor-result huge)]
   [(string-append "decision-tree-classifier-result: labels: expected a fit's labels, got "
                   huge-shown)
    (decision-tree-classifier-result (leaves 1 2) huge)]
   [(string-append "random-forest-regressor-result: labels: expected #f, got " huge-shown)
    (random-forest-regressor-result (leaves 2 1) huge)]))
