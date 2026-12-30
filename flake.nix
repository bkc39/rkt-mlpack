{
  description = "rkt-mlpack - Racket bindings to mlpack's classical machine learning algorithms";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/07e1d92cdc0ed416cfa11ff3ca40d17e61cfba7a";
    treefmt-nix.url = "github:numtide/treefmt-nix";
    treefmt-nix.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      treefmt-nix,
    }:
    let
      inherit (nixpkgs) lib;
      systems = [
        "x86_64-linux"
        "aarch64-darwin"
      ];

      perSystem =
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          inherit (pkgs.stdenv.hostPlatform) isDarwin isx86_64;

          ensmallen = pkgs.callPackage ./nix/ensmallen.nix { };
          mlpack = pkgs.callPackage ./nix/mlpack.nix { inherit ensmallen; };

          # Armadillo calls BLAS and LAPACK with 32-bit integers, so OpenBLAS
          # has to be the LP64 build: nixpkgs' plain `openblas` is ILP64.
          blases = {
            openblas = {
              inputs = [ pkgs.openblasCompat ];
              flags = "-lopenblas";
            };
          }
          // lib.optionalAttrs isDarwin {
            accelerate = {
              inputs = [ ];
              flags = "-framework Accelerate";
            };
          };
          shim = pkgs.callPackage ./nix/shim.nix { inherit mlpack; };
          compileFlags = lib.concatStringsSep " " (
            [
              "-std=c++17"
              "-O2"
              "-DNDEBUG"
              "-DARMA_DONT_USE_WRAPPER"
              "-DMLPACK_DISABLE_HTTPLIB"
            ]
            ++ lib.optional (!isDarwin) "-fopenmp"
            ++ lib.optional isx86_64 "-march=x86-64-v2"
          );

          toolchainCheck =
            name: blas:
            pkgs.stdenv.mkDerivation {
              name = "rkt-mlpack-toolchain-${name}";
              dontUnpack = true;
              buildInputs = [ mlpack ] ++ blas.inputs;
              buildPhase = ''
                runHook preBuild
                $CXX ${compileFlags} ${./nix/toolchain.cpp} -o toolchain ${blas.flags}
                runHook postBuild
              '';
              doCheck = true;
              checkPhase = ''
                runHook preCheck
                ./toolchain | tee report
                runHook postCheck
              '';
              installPhase = ''
                runHook preInstall
                cp report $out
                runHook postInstall
              '';
            };

          nativePackage = if isDarwin then "mlpack-aarch64-macosx" else "mlpack-x86_64-linux";
          datasetsCore = pkgs.callPackage ./nix/datasets.nix { };
          racketPackages = pkgs.callPackage ./nix/racket.nix {
            inherit
              datasetsCore
              nativePackage
              pythonTwins
              shim
              ;
          };
          docs = pkgs.callPackage ./nix/docs.nix { inherit datasetsCore nativePackage shim; };
          releaseSources = pkgs.callPackage ./nix/release-sources.nix { inherit ensmallen mlpack; };

          copyNativeLibs = pkgs.writeShellApplication {
            name = "copy-native-libs";
            text = ''
              dest=${nativePackage}/native-libs
              [ -d ${nativePackage} ] || { echo "run this from the repository root" >&2; exit 1; }
              mkdir -p "$dest"
              for lib in ${shim}/lib/libmlpackrkt.*; do
                install -m 755 "$lib" "$dest/.staging"
                mv "$dest/.staging" "$dest/$(basename "$lib")"
              done
              ls -l "$dest"
            '';
          };

          pythonTwins = pkgs.python3.withPackages (p: [
            # Its own tests turn NumPy's deprecations into errors.
            (p.hmmlearn.overridePythonAttrs { doCheck = false; })
            p.numpy
            p.scikit-learn
            p.scipy
          ]);

          racketTools = pkgs.callPackage ./nix/racket-tools.nix { };
          treefmt = treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix { inherit racketTools; });

          reviewInputs = {
            nativeBuildInputs = [
              pkgs.gitMinimal
              pkgs.jq
              racketTools
            ]
            ++ lib.optional (!isDarwin) pkgs.binutils;
          };
          review = pkgs.runCommand "rkt-mlpack-review" reviewInputs ''
            export HOME=$TMPDIR
            cp -r ${self} src && chmod -R u+w src && cd src
            find lint mlpack-* -name '*.rkt' -not -path 'lint/tests/*' -print0 | xargs -0 raco-review
            for file in lint/tests/*.rkt; do
              { raco-review "$file" || true; } | sed "s|^$PWD/||" | diff "$file.out" -
            done
            bash scripts/release/check-tag-test.sh
            bash scripts/release/draft-test.sh
            ${lib.optionalString (!isDarwin) "bash scripts/release/package-test.sh"}
            touch $out
          '';

          lineCount = pkgs.runCommand "rkt-mlpack-line-count" { src = self; } ''
            failed=0
            while IFS= read -r file; do
              lines=$(wc -l < "$file")
              if [ "$lines" -gt 500 ]; then
                echo "ERROR: $file has $lines lines; the limit is 500" >&2
                failed=1
              fi
            done < <(find $src -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \
                       -o -name '*.rkt' -o -name '*.scrbl' \))
            [ "$failed" = 0 ] || exit 1
            touch $out
          '';

          devShell = pkgs.mkShell {
            packages = [
              pkgs.clang-tools
              pkgs.cmake
              pkgs.gtest
              pkgs.ninja
              pkgs.racket
              pythonTwins
              treefmt.config.build.wrapper
            ];
            env.MLPACK_TWIN_PYTHON = "${pythonTwins}/bin/python3";
            buildInputs = [ mlpack ] ++ lib.concatMap (b: b.inputs) (lib.attrValues blases);
          };
        in
        {
          packages = {
            default = shim;
            copy-native-libs = copyNativeLibs;
            inherit
              docs
              ensmallen
              mlpack
              shim
              ;
            python-twins = pythonTwins;
            release-sources = releaseSources;
          };
          checks = {
            dev-shell = devShell;
            formatting = treefmt.config.build.check self;
            line-count = lineCount;
            racket = racketPackages;
            inherit docs review shim;
          }
          // lib.optionalAttrs (!isDarwin) {
            shim-sanitizers = shim.override { sanitize = "address,undefined"; };
          }
          // lib.mapAttrs' (
            name: blas: lib.nameValuePair "toolchain-${name}" (toolchainCheck name blas)
          ) blases;
          devShells.default = devShell;
          formatter = treefmt.config.build.wrapper;
        };

      outputsBySystem = lib.genAttrs systems perSystem;
      collect = name: lib.mapAttrs (_: outputs: outputs.${name}) outputsBySystem;
    in
    {
      packages = collect "packages";
      # What build-linux.sh asks for on aarch64. No check evaluates legacyPackages.
      legacyPackages.aarch64-linux = {
        inherit ((perSystem "aarch64-linux").packages) release-sources;
      };
      checks = collect "checks";
      devShells = collect "devShells";
      formatter = collect "formatter";
    };
}
