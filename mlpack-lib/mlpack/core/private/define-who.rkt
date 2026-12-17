#lang racket/base

(require (for-syntax racket/base
                     syntax/parse/pre)
         (only-in syntax/parse/define define-syntax-parse-rule)
         (only-in "hyperparameters.rkt" absent given-hash key->keyword table-id))

(provide define/who)

(begin-for-syntax
  (define-splicing-syntax-class
   (formal who)
   #:attributes ([spec 1] [binding 1])
   (pattern (~seq #:hyperparameters table:table-id)
     #:with (key ...) (for/list ([key (in-list (attribute table.keys))])
                        (datum->syntax #'table key #'table))
     #:with (keyword ...) (map key->keyword (attribute key))
     #:with (given ...) (generate-temporaries #'(key ...))
     #:with resolve (attribute table.resolve)
     #:with who-id who
     #:with (spec ...) #'((~@ keyword [given absent]) ... #:params [params #f])
     #:with (binding ...) #'([set (resolve who-id params (given-hash '(key ...) (list given ...)))]
                             [key (hash-ref set 'key)] ...))
   (pattern (~seq keyword:keyword [id:id default:expr])
     #:with (spec ...) #'(keyword [id default])
     #:with (binding ...) #'())
   (pattern (~or* id:id [id:id default:expr])
     #:with (spec ...) #'((~? [id default] id))
     #:with (binding ...) #'())))

;; Binds who to the procedure's name, and #:hyperparameters to the table's
;; keywords, its keys and #:params.
(define-syntax-parse-rule (define/who (name:id who:id (~var f (formal #'who)) ...)
                            body:expr ...+)
  (define (name f.spec ... ...)
    (let* ([who 'name]
           f.binding ...
           ...)
      body ...)))
