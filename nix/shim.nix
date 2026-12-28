{
  lib,
  stdenv,
  cmake,
  ninja,
  gtest,
  mlpack,
  openblasCompat,
  sanitize ? "",
}:

stdenv.mkDerivation {
  pname = "mlpackrkt${lib.optionalString (sanitize != "") "-sanitized"}";
  version = "0.2";
  src = ../shim;
  nativeBuildInputs = [
    cmake
    ninja
  ];
  buildInputs = [
    gtest
    mlpack
  ]
  ++ lib.optional (!stdenv.hostPlatform.isDarwin) openblasCompat;
  cmakeFlags = [ (lib.cmakeFeature "MLPACKRKT_SANITIZE" sanitize) ];
  # Nix's _FORTIFY_SOURCE hides overflows from AddressSanitizer.
  hardeningDisable = lib.optional (sanitize != "") "all";
  doCheck = true;
  # Leaks come from gtest's and libgomp's globals.
  env = lib.optionalAttrs (sanitize != "") {
    ASAN_OPTIONS = "detect_leaks=0";
  };
  checkPhase = ''
    runHook preCheck
    ctest --output-on-failure --timeout ${if sanitize == "" then "300" else "1800"}
    runHook postCheck
  '';
}
