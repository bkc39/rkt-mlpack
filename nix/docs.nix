# Builds the manual as a user's `raco setup` would, which runs its examples, and
# checks its links, that it covers every export, and the README's example. The
# output is the rendered manual.
{
  lib,
  stdenvNoCC,
  makeFontsConf,
  dejavu_fonts,
  datasetsCore,
  racket,
  shim,
  nativePackage,
}:

stdenvNoCC.mkDerivation {
  name = "rkt-mlpack-docs";
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../README.md
      ../mlpack
      ../mlpack-doc
      ../mlpack-extras
      ../mlpack-lib
      (../. + "/${nativePackage}")
      ./docs-check.rkt
    ];
  };
  nativeBuildInputs = [ racket ];
  env.FONTCONFIG_FILE = makeFontsConf { fontDirectories = [ dejavu_fonts ]; };
  buildPhase = ''
    runHook preBuild
    export HOME=$TMPDIR/home
    export PLTADDONDIR=$TMPDIR/addon
    mkdir -p "$HOME" "$PLTADDONDIR" ${nativePackage}/native-libs
    cp ${shim}/lib/libmlpackrkt.* ${nativePackage}/native-libs/
    cp -r ${datasetsCore} datasets-core && chmod -R u+w datasets-core
    raco pkg install --jobs 4 --batch --copy --no-docs --deps fail --scope user ./datasets-core ./mlpack ./mlpack-*/
    raco setup --jobs 4 --check-pkg-deps --unused-pkg-deps --pkgs datasets-core mlpack mlpack-doc 2>&1 | tee setup.log
    if grep -iE -A9 "undefined tag|multiple times|warning: " setup.log; then exit 1; fi
    bash ${../scripts/unused-dependencies.sh} setup.log ${nativePackage}
    racket nix/docs-check.rkt README.md
    runHook postBuild
  '';
  installPhase = ''
    runHook preInstall
    raco scribble +m --redirect-main https://docs.racket-lang.org/ --htmls --dest $out \
      mlpack-doc/mlpack/scribblings/mlpack.scrbl 2>&1 | tee render.log
    if grep -iE "undefined tag|warning: " render.log; then exit 1; fi
    if grep -rl 'class="badlink"' $out; then exit 1; fi
    runHook postInstall
  '';
}
