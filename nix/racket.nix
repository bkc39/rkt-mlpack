# Installs the packages as a user would and runs their tests.
{
  lib,
  stdenvNoCC,
  datasetsCore,
  racket,
  shim,
  nativePackage,
  pythonTwins,
}:

let
  packages = [
    "mlpack-lib"
    "mlpack-extras"
    "mlpack-test"
    nativePackage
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
    mkdir -p "$HOME" "$PLTADDONDIR" ${nativePackage}/native-libs
    cp ${shim}/lib/libmlpackrkt.* ${nativePackage}/native-libs/
    cp -r ${datasetsCore} datasets-core && chmod -R u+w datasets-core
    raco pkg install --jobs 4 --batch --copy --no-docs --deps fail --scope user ./*/
    raco setup --jobs 4 --no-docs --check-pkg-deps --unused-pkg-deps --pkgs ${toString packages} 2>&1 | tee setup.log
    # compiler-lib has `raco exe`, and brings zo-lib.
    bash ${../scripts/unused-dependencies.sh} setup.log ${nativePackage} compiler-lib zo-lib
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
