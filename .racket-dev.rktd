;; Gates for the racket-dev plugin's runner (hooks/gate.rkt) and pre-push hook.
;; nix reads the git-tracked tree, so stage new files before any gate.

((shell "nix develop --max-jobs 1 --cores 4 --command")
 (base-ref "master")
 (gates
  (format "nix fmt --max-jobs 1 --cores 4 -- --ci")
  (native "nix run --max-jobs 1 --cores 4 .#copy-native-libs")
  (review "nix build --max-jobs 1 --cores 4 --no-link .#checks.x86_64-linux.review")
  (racket "nix build --max-jobs 1 --cores 4 --no-link --print-build-logs .#checks.x86_64-linux.racket")
  (docs   "nix build --max-jobs 1 --cores 4 --no-link --print-build-logs .#checks.x86_64-linux.docs")
  (check  "nix flake check --max-jobs 1 --cores 4"))
 (push-gates (format review racket docs)))
