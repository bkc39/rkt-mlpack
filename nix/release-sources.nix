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
  mkdir -p $out/include $out/{gtest,openblas} $out/licenses/{armadillo,cereal,gcc,openblas}
  for package in ${armadillo} ${cereal} ${ensmallen} ${mlpack}; do
    cp -rL --no-preserve=mode $package/include/. $out/include/
  done
  cp -r --no-preserve=ownership ${openblas.src}/. $out/openblas/
  cp -r --no-preserve=ownership ${gtest.src}/. $out/gtest/

  cp -r ${ensmallen}/share/licenses/. ${mlpack}/share/licenses/. $out/licenses/
  cp $out/openblas/LICENSE $out/licenses/openblas/
  mkdir unpacked
  tar -xf ${armadillo.src} -C unpacked --strip-components 1
  cp unpacked/{LICENSE,NOTICE}.txt $out/licenses/armadillo/
  cp ${cereal.src}/LICENSE $out/licenses/cereal/
  cp ${spdx-license-list-data.text}/text/{GPL-3.0-only,GCC-exception-3.1}.txt $out/licenses/gcc/
''
