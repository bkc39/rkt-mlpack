# Installs the packages as a user would and runs their tests.
{
  lib,
  stdenvNoCC,
  racket,
  shim,
  pythonTwins,
}:

let
  packages = [
    "mlpack-aarch64-macosx"
    "mlpack-lib"
    "mlpack-test"
    "mlpack-x86_64-linux"
  ];
in
stdenvNoCC.mkDerivation {
  name = "rkt-mlpack-racket";
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions (map (p: ../. + "/${p}") packages);
  };
  nativeBuildInputs = [ racket ];
  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR/home
    export PLTADDONDIR=$out
    export MLPACK_NATIVE_LIB_PATH=${shim}
    mkdir -p "$HOME" "$PLTADDONDIR"
    raco pkg install --jobs 4 --batch --copy --no-docs --deps fail --scope user ./*/
    raco setup --jobs 4 --no-docs --check-pkg-deps --unused-pkg-deps --pkgs ${toString packages} 2>&1 | tee setup.log
    if grep -A9 "unused dependenc" setup.log; then exit 1; fi
    runHook postBuild
  '';
  doCheck = true;
  # stdenv sets one thread; the default is worth testing too.
  checkPhase = ''
    runHook preCheck
    export OMP_NUM_THREADS=4
    export MLPACK_TWIN_PYTHON=${pythonTwins}/bin/python3
    raco test --process --timeout 300 --package mlpack-test
    runHook postCheck
  '';
  dontInstall = true;
}
