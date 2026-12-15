;; Gates for the racket-dev plugin's runner (hooks/gate.rkt) and pre-push hook.
;; nix reads the git-tracked tree, so stage new files before any gate.

((shell "nix develop --max-jobs 1 --cores 4 --command")
 (base-ref "master")
 (gates
  (format "nix fmt --max-jobs 1 --cores 4 -- --ci")
  (check  "nix flake check --max-jobs 1 --cores 4"))
 (push-gates (format)))
