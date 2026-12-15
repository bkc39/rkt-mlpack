{
  lib,
  stdenv,
  cmake,
  ninja,
  gtest,
  mlpack,
  llvmPackages,
  blas,
  sanitize ? "",
}:

stdenv.mkDerivation {
  pname = "mlpackrkt${lib.optionalString (sanitize != "") "-sanitized"}";
  version = "0.1";
  src = ../shim;
  nativeBuildInputs = [
    cmake
    ninja
  ];
  buildInputs = [
    gtest
    mlpack
  ]
  ++ blas.inputs
  ++ lib.optional stdenv.hostPlatform.isDarwin llvmPackages.openmp;
  cmakeFlags = [
    (lib.cmakeFeature "MLPACKRKT_BLAS" blas.link)
    (lib.cmakeFeature "MLPACKRKT_SANITIZE" sanitize)
  ];
  # Nix's _FORTIFY_SOURCE hides overflows from AddressSanitizer.
  hardeningDisable = lib.optional (sanitize != "") "all";
  doCheck = true;
  # Leaks come from gtest's and libgomp's globals; nothing here frees memory
  # that Racket must.
  env = lib.optionalAttrs (sanitize != "") {
    ASAN_OPTIONS = "detect_leaks=0";
  };
  checkPhase = ''
    runHook preCheck
    ctest --output-on-failure --timeout 300
    runHook postCheck
  '';
}
