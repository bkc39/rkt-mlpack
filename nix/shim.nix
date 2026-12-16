{
  lib,
  stdenv,
  cmake,
  ninja,
  gtest,
  mlpack,
  llvmPackages,
  openblasCompat,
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
  ++ (if stdenv.hostPlatform.isDarwin then [ llvmPackages.openmp ] else [ openblasCompat ]);
  cmakeFlags = [ (lib.cmakeFeature "MLPACKRKT_SANITIZE" sanitize) ];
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
