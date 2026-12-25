# What scripts/release/build-linux.sh compiles outside Nix: the pinned headers,
# OpenBLAS, GoogleTest, and the licenses of what ends up in the library.
{
  runCommand,
  armadillo,
  cereal,
  ensmallen,
  gtest,
  mlpack,
  openblas,
  spdx-license-list-data,
}:

runCommand "rkt-mlpack-release-sources" { } ''
  mkdir -p $out/include $out/{gtest,openblas} $out/licenses/{armadillo,cereal,gcc,lapack,openblas}
  for package in ${armadillo} ${cereal} ${ensmallen} ${mlpack}; do
    cp -rL --no-preserve=mode $package/include/. $out/include/
  done
  cp -r --no-preserve=ownership ${openblas.src}/. $out/openblas/
  cp -r --no-preserve=ownership ${gtest.src}/. $out/gtest/

  cp -r ${mlpack}/share/licenses/. $out/licenses/
  cp $out/openblas/{LICENSE,GotoBLAS_00License.txt} $out/licenses/openblas/
  cp $out/openblas/lapack-netlib/LICENSE $out/licenses/lapack/
  mkdir unpacked
  tar -xf ${armadillo.src} -C unpacked --strip-components 1
  cp unpacked/{LICENSE,NOTICE}.txt $out/licenses/armadillo/
  cp ${cereal.src}/LICENSE $out/licenses/cereal/
  sed '/\*\//q' $out/include/cereal/external/base64.hpp > $out/licenses/cereal/base64.txt
  cp ${spdx-license-list-data.text}/text/{GPL-3.0-only,GCC-exception-3.1}.txt $out/licenses/gcc/
''
