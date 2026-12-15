# Header-only, and not in nixpkgs.
{
  lib,
  stdenvNoCC,
  fetchFromGitHub,
  armadillo,
}:

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "ensmallen";
  version = "3.11.2";
  src = fetchFromGitHub {
    owner = "mlpack";
    repo = "ensmallen";
    tag = finalAttrs.version;
    hash = "sha256-TCLtCMI+g5gQO8McgADvgprv/XnsmI8tLiBGhuGgkbA=";
  };
  dontConfigure = true;
  dontBuild = true;
  installPhase = ''
    runHook preInstall
    mkdir -p $out/share/licenses/ensmallen
    cp -r include $out/include
    cp LICENSE.txt COPYRIGHT.txt $out/share/licenses/ensmallen/
    runHook postInstall
  '';
  propagatedBuildInputs = [ armadillo ];
  meta = {
    description = "Header-only C++ library for numerical optimization";
    homepage = "https://ensmallen.org";
    license = lib.licenses.bsd3;
  };
})
