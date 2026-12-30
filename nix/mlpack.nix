# Header-only, and not in nixpkgs. This installs what upstream's CMake
# installs (src/mlpack without bindings/ and tests/), with config.hpp as
# shipped. That leaves the bundled HTTP client on, which the shim turns off
# for itself (shim/CMakeLists.txt).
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
  version = "4.9.0";
  src = fetchFromGitHub {
    owner = "mlpack";
    repo = "mlpack";
    tag = finalAttrs.version;
    hash = "sha256-EmEqZLpxMD41M4NnU9IwXC4AxfKaHk2WGAGZWFmN0V0=";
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
