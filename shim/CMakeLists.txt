cmake_minimum_required(VERSION 3.25)
project(mlpackrkt LANGUAGES CXX)

if(APPLE)
  set(default_blas "-framework Accelerate")
else()
  set(default_blas openblas)
endif()
set(MLPACKRKT_BLAS "${default_blas}" CACHE STRING "What to link for LP64 BLAS and LAPACK")
set(MLPACKRKT_SANITIZE "" CACHE STRING "Value for -fsanitize, e.g. address,undefined")
option(BUILD_TESTING "Build the tests" ON)
# See common/threads.hpp.
if(APPLE)
  set(openmp -fopenmp-simd)
else()
  set(openmp -fopenmp)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -O3 adds compile time and memory to mlpack's templates for no measured gain.
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")

add_library(mlpackrkt_options INTERFACE)
target_include_directories(mlpackrkt_options INTERFACE include common)
# mlpack compiles its HTTP client into whatever includes it, unless told not to.
target_compile_definitions(mlpackrkt_options
  INTERFACE ARMA_DONT_USE_WRAPPER ARMA_DONT_PRINT_ERRORS MLPACK_DISABLE_HTTPLIB)
target_compile_options(mlpackrkt_options INTERFACE ${openmp} -Wall -Wextra -Werror)
target_link_options(mlpackrkt_options INTERFACE ${openmp})
target_link_libraries(mlpackrkt_options INTERFACE ${MLPACKRKT_BLAS})
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  # x86-64-v2, which GCC 10 knows only by this processor's name.
  target_compile_options(mlpackrkt_options INTERFACE -march=nehalem -mtune=generic)
endif()
if(MLPACKRKT_SANITIZE)
  target_compile_options(mlpackrkt_options
    INTERFACE -fsanitize=${MLPACKRKT_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(mlpackrkt_options INTERFACE -fsanitize=${MLPACKRKT_SANITIZE})
endif()

add_library(mlpackrkt SHARED src/adaboost.cpp src/core.cpp src/dbscan.cpp src/decision_tree.cpp src/density.cpp
  src/hmm.cpp src/hmm_mixtures.cpp src/hmm_states.cpp src/kernel_pca.cpp
  src/kmeans.cpp src/mean_shift.cpp src/mixture.cpp src/naive_bayes.cpp src/neighbors.cpp src/nmf.cpp src/nystroem.cpp src/pca.cpp
  src/projection.cpp src/radical.cpp src/scalers.cpp src/single_linkage.cpp
  src/trees.cpp src/tsvd.cpp)
target_link_libraries(mlpackrkt PRIVATE mlpackrkt_options)
# Clang fuses a product with its sum on arm64, which rounds differently: not in
# the trees, mlpack's gains included, so that they are the same everywhere, nor
# in the mixtures and hidden Markov models, so that a test can hold them to
# mlpack's own steps.
set_source_files_properties(src/adaboost.cpp src/decision_tree.cpp src/hmm.cpp src/hmm_mixtures.cpp
  src/hmm_states.cpp src/mixture.cpp
  PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
set_target_properties(mlpackrkt PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
# Hidden visibility leaves the standard library's templates exported.
if(APPLE)
  target_link_options(mlpackrkt PRIVATE "LINKER:-exported_symbol,_mlpackrkt_*")
else()
  set(exports ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)
  target_link_options(mlpackrkt PRIVATE "LINKER:--version-script=${exports}")
  set_target_properties(mlpackrkt PROPERTIES LINK_DEPENDS ${exports})
endif()
install(TARGETS mlpackrkt LIBRARY DESTINATION lib)
install(FILES include/mlpackrkt.h include/mlpackrkt_hmm.h include/mlpackrkt_mixture.h include/mlpackrkt_naive_bayes.h DESTINATION include)

if(BUILD_TESTING)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(mlpackrkt_tests
    tests/adaboost_test.cpp tests/boosted_test.cpp tests/core_test.cpp tests/dbscan_test.cpp tests/deep_trees_test.cpp
    tests/density_test.cpp tests/kernel_test.cpp
    tests/hmm_mixture_test.cpp tests/hmm_test.cpp tests/kmeans_test.cpp tests/mean_shift_test.cpp tests/mixture_test.cpp tests/naive_bayes_test.cpp tests/neighbors_test.cpp tests/nmf_test.cpp
    tests/pca_test.cpp tests/radical_test.cpp tests/rebuild_test.cpp tests/scalers_test.cpp
    tests/forest_test.cpp tests/single_linkage_test.cpp tests/tree_on_stack_test.cpp tests/tree_test.cpp tests/tree_split_test.cpp tests/tsvd_test.cpp
    tests/turns_test.cpp)
  target_link_libraries(mlpackrkt_tests
    PRIVATE mlpackrkt mlpackrkt_options GTest::gtest_main)
  # The tests add up distances as common/ordered_distance.hpp does.
  target_compile_options(mlpackrkt_tests PRIVATE -ffp-contract=off)
  if(MLPACKRKT_SANITIZE)
    target_compile_definitions(mlpackrkt_tests PRIVATE MLPACKRKT_SANITIZED)
  endif()
  add_test(NAME mlpackrkt_tests COMMAND mlpackrkt_tests)
  # OpenBLAS uses no more threads than this, and Nix's builder sets it to 1.
  set_tests_properties(mlpackrkt_tests
    PROPERTIES ENVIRONMENT OMP_NUM_THREADS=4)
endif()
