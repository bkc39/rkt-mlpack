# Header-only, and not in nixpkgs. This installs what upstream's CMake
# installs (src/mlpack without bindings/ and tests/), with config.hpp as
# shipped: its CMake edits only turn on optional backtraces, downloads and
# system copies of bundled headers.
{
  lib,
  stdenvNoCC,
  fetchFromGitHub,
  armadillo,
  cereal,
  ensmallen,
}:

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "mlpack";
  version = "4.8.0";
  src = fetchFromGitHub {
    owner = "mlpack";
    repo = "mlpack";
    tag = finalAttrs.version;
    hash = "sha256-Ot54K1OB/nGP0zoy5ylYNA0s8XD+w3gzNdN7sC8waZA=";
  };
  dontConfigure = true;
  dontBuild = true;
  installPhase = ''
    runHook preInstall
    mkdir -p $out/include/mlpack $out/share/licenses/mlpack
    cp src/mlpack.hpp $out/include/
    cp -r src/mlpack/*.hpp src/mlpack/core src/mlpack/methods $out/include/mlpack/
    cp LICENSE.txt COPYRIGHT.txt $out/share/licenses/mlpack/
    runHook postInstall
  '';
  propagatedBuildInputs = [
    armadillo
    cereal
    ensmallen
  ];
  meta = {
    description = "Header-only C++ machine learning library";
    homepage = "https://www.mlpack.org";
    license = lib.licenses.bsd3;
  };
})
