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
          openmp = lib.optional isDarwin pkgs.llvmPackages.openmp;
          compileFlags = lib.concatStringsSep " " (
            [
              "-std=c++17"
              "-O2"
              "-DNDEBUG"
              "-fopenmp"
              "-DARMA_DONT_USE_WRAPPER"
            ]
            ++ lib.optional isx86_64 "-march=x86-64-v2"
          );

          toolchainCheck =
            name: blas:
            pkgs.stdenv.mkDerivation {
              name = "rkt-mlpack-toolchain-${name}";
              dontUnpack = true;
              buildInputs = [ mlpack ] ++ openmp ++ blas.inputs;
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

          pythonTwins = pkgs.python3.withPackages (p: [
            p.numpy
            p.scikit-learn
            p.scipy
          ]);

          racketTools = pkgs.callPackage ./nix/racket-tools.nix { };
          treefmt = treefmt-nix.lib.evalModule pkgs (import ./nix/treefmt.nix { inherit racketTools; });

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
            buildInputs = [ mlpack ] ++ openmp ++ lib.concatMap (b: b.inputs) (lib.attrValues blases);
          };
        in
        {
          packages = {
            default = mlpack;
            inherit ensmallen mlpack;
            python-twins = pythonTwins;
          };
          checks = {
            dev-shell = devShell;
            formatting = treefmt.config.build.check self;
            line-count = lineCount;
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
      checks = collect "checks";
      devShells = collect "devShells";
      formatter = collect "formatter";
    };
}
