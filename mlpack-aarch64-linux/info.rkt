#lang info

#|review: ignore|#

(define collection "mlpack-aarch64-linux")
(define version "0.2")
(define deps '("base"))
(define pkg-desc "libmlpackrkt, the native library of mlpack, for aarch64 Linux")
(define pkg-authors '(bkc))
(define license
  '((((Apache-2.0 AND BSD-3-Clause) AND BSD-3-Clause-Open-MPI) AND BSD-2-Clause-Views)
    AND
    ((Zlib AND BSD-3-Clause-Clear) AND (GPL-3.0-or-later WITH GCC-exception-3.1))))
