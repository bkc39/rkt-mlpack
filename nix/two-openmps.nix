{
  runCommandCC,
  writeText,
  llvmPackages,
}:

let
  team = writeText "team.cpp" ''
    #include <omp.h>
    extern "C" int team_size(int threads) {
      int size = 0;
    #pragma omp parallel num_threads(threads) reduction(+ : size)
      size += 1;
      return size;
    }
  '';
in
runCommandCC "rkt-mlpack-two-openmps" { buildInputs = [ llvmPackages.openmp ]; } ''
  for copy in first second; do
    mkdir $copy
    cp ${llvmPackages.openmp}/lib/libomp.dylib $copy/
    chmod u+w $copy/libomp.dylib
    install_name_tool -id @loader_path/libomp.dylib $copy/libomp.dylib
    $CXX -fopenmp -dynamiclib ${team} -o $copy/libteam.dylib
    linked=$(otool -L $copy/libteam.dylib | awk '/libomp/ { print $1 }')
    install_name_tool -change "$linked" @loader_path/libomp.dylib $copy/libteam.dylib
    otool -L $copy/libteam.dylib
  done
  $CXX ${./two-openmps.cpp} -o two-openmps
  export OMP_NUM_THREADS=4
  for allow in FALSE TRUE; do
    echo "KMP_DUPLICATE_LIB_OK=$allow"
    KMP_DUPLICATE_LIB_OK=$allow ./two-openmps $PWD/first/libteam.dylib $PWD/second/libteam.dylib \
      && echo "exit 0" || echo "exit $?"
  done 2>&1 | tee $out
  grep -q "both copies ran" $out
''
