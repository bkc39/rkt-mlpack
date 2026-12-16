#!/usr/bin/env bash
# The part of build-linux.sh that runs in the container.
set -euo pipefail

build=$(mktemp -d)
cd "$build"

# OpenBLAS picks a kernel for the processor when it loads. NEHALEM is the
# oldest one that the shim itself runs on. NUM_PARALLEL is how many Racket
# threads can be in a threaded BLAS call before the next one waits. NOFORTRAN
# takes LAPACK from OpenBLAS's translation to C, because the image's Fortran
# runtime cannot go into a shared library. The translated dlaln2, for the
# eigenvectors of matrices that are not symmetric, is not safe to run twice at
# a time.
cp -r /sources/openblas openblas
chmod -R u+w openblas
make -C openblas -j "$JOBS" libs netlib \
  TARGET=NEHALEM DYNAMIC_ARCH=1 DYNAMIC_LIST="NEHALEM HASWELL ZEN SKYLAKEX" \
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
  -DCMAKE_CXX_FLAGS="-isystem /sources/include" \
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
ctest --test-dir shim --output-on-failure --timeout 300
