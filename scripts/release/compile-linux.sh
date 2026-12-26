#!/usr/bin/env bash
# The part of build-linux.sh that runs in the container.
set -euo pipefail

# OpenBLAS picks a kernel for the processor when it loads, and TARGET is the
# oldest one that the shim itself runs on.
cxx_flags="-isystem /sources/include"
case $(uname -m) in
  x86_64)
    kernels=(TARGET=NEHALEM DYNAMIC_LIST="NEHALEM HASWELL ZEN SKYLAKEX")
    also_test=""
    ;;
  aarch64)
    # ARMV8 has the same double kernels as the Cortex-A57 and A72. None is for
    # SVE: OpenBLAS tunes those for the building computer with a GCC before 10.4.
    # The bfloat16 kernels, on by default, need the single ones, which are off.
    also_test="NEOVERSEN1 CORTEXA53"
    kernels=(TARGET=ARMV8 DYNAMIC_LIST="$also_test" BUILD_BFLOAT16=0)
    # GCC fuses a product with its sum here, and not on x86-64, which has no such
    # instruction in x86-64-v2. The two round differently.
    cxx_flags+=" -ffp-contract=off"
    ;;
  *)
    echo "compile-linux: no kernels for $(uname -m)" >&2
    exit 1
    ;;
esac

build=$(mktemp -d)
cd "$build"

# NUM_PARALLEL is how many Racket threads can be in a threaded BLAS call before
# the next one waits. NOFORTRAN takes LAPACK from OpenBLAS's translation to C,
# because the image's Fortran runtime cannot go into a shared library. The
# translated dlaln2, for the eigenvectors of matrices that are not symmetric, is
# not safe to run twice at a time.
cp -r /sources/openblas openblas
chmod -R u+w openblas
make -C openblas -j "$JOBS" libs netlib \
  "${kernels[@]}" DYNAMIC_ARCH=1 \
  USE_OPENMP=1 NUM_THREADS=64 NUM_PARALLEL=8 BUILD_DOUBLE=1 \
  NO_SHARED=1 NO_CBLAS=1 NO_LAPACKE=1 NOFORTRAN=1 \
  >openblas.log 2>&1 || {
  tail -n 50 openblas.log
  exit 1
}

# The linker takes libraries from here before the compiler's own directories.
mkdir static
ln -s "$build/openblas/libopenblas.a" static/

cmake -S /sources/gtest -B gtest -DCMAKE_INSTALL_PREFIX="$build/installed" -DBUILD_GMOCK=OFF
cmake --build gtest --parallel "$JOBS" --target install

cmake -S /shim -B shim \
  -DCMAKE_PREFIX_PATH="$build/installed" \
  -DCMAKE_CXX_FLAGS="$cxx_flags" \
  -DCMAKE_SHARED_LINKER_FLAGS="-L$build/static -static-libgcc -static-libstdc++ -Wl,-z,defs" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$build/static" \
  -DMLPACKRKT_BLAS="-lopenblas"
cmake --build shim --parallel "$JOBS"

# The OpenMP runtime goes with the library under a name of its own, so that no
# other package gets this one when it asks for a newer libgomp.so.1.
gomp=libgomp-mlpackrkt.so.1
cp shim/libmlpackrkt.so /out/
cp -L /usr/lib64/libgomp.so.1 /out/$gomp
patchelf --set-soname $gomp /out/$gomp
patchelf --replace-needed libgomp.so.1 $gomp --set-rpath "\$ORIGIN" /out/libmlpackrkt.so
strip --strip-unneeded /out/*.so*
cp -r --no-preserve=mode /sources/licenses /out/

# The tests run on the finished library and its OpenMP runtime.
cp /out/*.so* shim/
patchelf --replace-needed libgomp.so.1 $gomp shim/mlpackrkt_tests
run_tests() {
  echo "compile-linux: the tests with OpenBLAS's ${OPENBLAS_CORETYPE:-own choice of} kernels"
  ctest --test-dir shim --output-on-failure --timeout 300
}
run_tests
for core in $also_test; do
  OPENBLAS_CORETYPE=$core run_tests
done
