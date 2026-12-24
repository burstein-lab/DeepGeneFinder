cmake_minimum_required(VERSION 3.25)
# VERSION is the single source of the engine version (dgf_cpp.__version__,
# dgf_infer --version); keep it equal to pyproject.toml's.
project(
  DeepGeneFinder
  VERSION 0.2.4
  LANGUAGES CXX CUDA)

# ============================================================================
# Options
# ============================================================================

option(DGF_BUILD_PYTHON "Build Python bindings" ON)
option(DGF_BUILD_CLI "Build command-line application" ON)
option(DGF_BUILD_TESTS "Build tests" ON)
option(DGF_WITH_PARQUET "Enable Parquet output support" OFF)
option(DGF_WITH_OPENMP "Enable OpenMP parallelization" ON)
option(DGF_MARCH_NATIVE
       "Use -march=native for CPU optimization (disable for portable builds)"
       ON)
option(DGF_WITH_NVTX
       "Emit NVTX ranges for nsys/ncu profiling (off in production builds)" OFF)

# pip wheel (deepgenefinder-cpp-cu12 / -cu13, built by scikit-build-core, which
# sets SKBUILD): dgf_infer alone, as a command, with the CUDA runtime linked in
# statically and libnvinfer loaded from pip's tensorrt_libs at run time (so the
# build needs the TensorRT headers only).
if(DEFINED SKBUILD)
  set(_dgf_wheel_default ON)
else()
  set(_dgf_wheel_default OFF)
endif()
option(DGF_WHEEL "Build the pip wheel layout" ${_dgf_wheel_default})
if(DGF_WHEEL)
  set(DGF_BUILD_TESTS
      OFF
      CACHE BOOL "" FORCE)
  set(DGF_MARCH_NATIVE
      OFF
      CACHE BOOL "" FORCE)
  set(DGF_BUILD_PYTHON
      OFF
      CACHE BOOL "" FORCE)
  # No NEEDED entry for libcuda: the CUDA runtime loads it.
  add_link_options(LINKER:--as-needed)
  # Source paths in messages (__FILE__) relative to gene_finder_cpp/, not the
  # build machine's
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>"
  )
endif()

# CUDA architectures to build. Default covers Turing-Hopper; set to a single
# arch (e.g. "86" or "90") or "native" for much faster local builds.
set(DGF_CUDA_ARCH
    "75;80;86;89;90"
    CACHE STRING "CUDA architectures to build (e.g. '86;90' or 'native')")

# ============================================================================
# C++ and CUDA Standards
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Position independent code for shared libraries
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Warnings: -Wall -Wextra on every first-party target (host C++ and the host
# side of nvcc), no -Werror. DGF_WARNINGS=OFF drops them.
option(DGF_WARNINGS "Build first-party targets with -Wall -Wextra" ON)
function(dgf_warnings target)
  if(DGF_WARNINGS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    target_compile_options(
      ${target}
      PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall
        -Wextra
        -Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
    )
  endif()
endfunction()

# ============================================================================
# Find Dependencies
# ============================================================================

# CUDA
find_package(CUDAToolkit REQUIRED)
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Include: ${CUDAToolkit_INCLUDE_DIRS}")

# TensorRT
find_path(
  TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
  PATH_SUFFIXES include)
find_library(
  TENSORRT_LIBRARY nvinfer
  HINTS ${TENSORRT_ROOT} ${CUDA_TOOLKIT_ROOT_DIR}
  PATH_SUFFIXES lib lib64 lib/x64)

if(DGF_WHEEL
   AND TENSORRT_INCLUDE_DIR
   AND NOT TENSORRT_LIBRARY)
  message(STATUS "TensorRT Include: ${TENSORRT_INCLUDE_DIR} (headers only: the "
                 "wheel loads pip's libnvinfer at run time)")
  set(TENSORRT_FOUND TRUE)
elseif(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(WARNING "TensorRT not found. Model inference will not be available.")
  message(STATUS "Set TENSORRT_ROOT to the TensorRT installation directory.")
else()
  message(STATUS "TensorRT Include: ${TENSORRT_INCLUDE_DIR}")
  message(STATUS "TensorRT Library: ${TENSORRT_LIBRARY}")
  set(TENSORRT_FOUND TRUE)
endif()

# pybind11 for Python bindings. One interpreter for everything: FindPython (an
# active virtualenv first; -DPython_EXECUTABLE=... to pick another), which
# pybind11 reuses (PYBIND11_FINDPYTHON) and which locates pybind11 itself when
# no pybind11 CMake package is visible.
if(DGF_BUILD_PYTHON)
  set(Python_FIND_VIRTUALENV FIRST)
  find_package(Python 3 COMPONENTS Interpreter Development.Module)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND AND Python_EXECUTABLE)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -c
              "import pybind11; print(pybind11.get_cmake_dir())"
      OUTPUT_VARIABLE pybind11_DIR
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(pybind11_DIR)
      find_package(pybind11 CONFIG)
    endif()
  endif()
  if(pybind11_FOUND)
    message(STATUS "pybind11 Found: ${pybind11_VERSION}")
  else()
    message(WARNING "pybind11 not found. Python bindings will not be built.")
    set(DGF_BUILD_PYTHON OFF)
  endif()
endif()

# Apache Arrow/Parquet (optional)
if(DGF_WITH_PARQUET)
  find_package(Arrow CONFIG)
  find_package(Parquet CONFIG)
  if(Arrow_FOUND AND Parquet_FOUND)
    message(STATUS "Arrow/Parquet Found")
    add_compile_definitions(DGF_WITH_PARQUET)
  else()
    message(
      WARNING "Arrow/Parquet not found. Parquet output will not be available.")
    set(DGF_WITH_PARQUET OFF)
  endif()
endif()

# OpenMP (optional but recommended for CPU parallelization)
if(DGF_WITH_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP Found: ${OpenMP_CXX_VERSION}")
  else()
    message(
      WARNING
        "OpenMP not found. Multi-threaded CPU operations will be disabled.")
    set(DGF_WITH_OPENMP OFF)
  endif()
endif()

# JSON library for config loading (header-only)
include(FetchContent)
FetchContent_Declare(
  json
  GIT_REPOSITORY https://github.com/nlohmann/json.git
  GIT_TAG v3.11.3
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(json)
message(STATUS "nlohmann/json: Fetched for config loading")

# ============================================================================
# Core Library
# ============================================================================

# Source files
set(DGF_CORE_SOURCES
    src/config.cpp
    src/orf_finder.cu
    src/logits_to_scores.cu
    src/sequence_encoder.cpp
    src/fasta_reader.cpp
    src/pinned_host.cpp
    src/fused_encoder.cu
    src/fused_head.cu
    src/fused_start_pool.cu
    src/fused_head_wide.cu
    src/output_writer.cpp
    src/protein.cpp
    src/post_processing.cpp
    src/partial_genes.cpp
    src/partial_genes_assets.cpp
    src/partial_genes_contig.cpp
    src/partial_genes_gbm.cu
    src/codon_classifier.cpp
    src/codon_classifier_gpu.cu
    src/n_filter_gpu.cu
    src/canon_sort_gpu.cu
    src/open3_gpu.cu
    src/coding_reranker.cu
    src/coding_reranker_kernels.cu
    src/coding_reranker_batch.cu)

if(DGF_WITH_PARQUET)
  list(APPEND DGF_CORE_SOURCES src/output_writer_parquet.cpp)
endif()

if(TENSORRT_FOUND)
  list(
    APPEND
    DGF_CORE_SOURCES
    src/pipeline.cpp
    src/pipeline_predict.cpp
    src/pipeline_candidates.cpp
    src/pipeline_single_pass.cpp
    src/pipeline_output.cpp
    src/pipeline_stream.cpp
    src/single_pass.cpp
    src/single_pass_encoder.cpp
    src/single_pass_kernels.cu
    src/trt_loader.cpp)
endif()

# Create static library
add_library(dgf_core STATIC ${DGF_CORE_SOURCES})
dgf_warnings(dgf_core)

# Partial genes: bit-exact parity with the numpy reference needs every double
# expression rounded as written (no FMA contraction under gnu++17).
set_source_files_properties(
  src/partial_genes.cpp src/partial_genes_assets.cpp
  src/partial_genes_contig.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
# GPU GBM: bit-identical double add chain / compares (no FMA contraction).
set_source_files_properties(src/partial_genes_gbm.cu PROPERTIES COMPILE_OPTIONS
                                                                "-fmad=false")

# zlib (optional): gzipped partial-gene parity dumps (--partial-dump f.gz).
find_package(ZLIB)
if(ZLIB_FOUND)
  target_link_libraries(dgf_core PUBLIC ZLIB::ZLIB)
  target_compile_definitions(dgf_core PRIVATE DGF_WITH_ZLIB)
endif()

# Include directories (scoped to targets, not global)
target_include_directories(dgf_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(dgf_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
if(TENSORRT_FOUND)
  target_include_directories(dgf_core PRIVATE ${TENSORRT_INCLUDE_DIR})
endif()

# CUDA architecture (from DGF_CUDA_ARCH cache option)
set_target_properties(dgf_core PROPERTIES CUDA_ARCHITECTURES "${DGF_CUDA_ARCH}")

target_compile_definitions(dgf_core PUBLIC DGF_VERSION="${PROJECT_VERSION}")

# Link libraries
if(DGF_WHEEL)
  # The CUDA runtime linked in: the wheel needs the driver and pip's
  # tensorrt_libs only.
  target_link_libraries(dgf_core PUBLIC CUDA::cudart_static CUDA::cuda_driver)
else()
  target_link_libraries(dgf_core PUBLIC CUDA::cudart CUDA::cuda_driver)
endif()
# JSON is parsed inside dgf_core only (src/config.cpp and the partial-gene /
# re-ranker loaders); the public headers do not expose it.
target_link_libraries(dgf_core PRIVATE nlohmann_json::nlohmann_json)

# TensorRT: dlopen'ed at run time by default (src/trt_loader.cpp), so its
# load/relocation can overlap CUDA context creation instead of delaying main().
# DGF_TRT_DLOPEN=OFF links libnvinfer directly.
option(DGF_TRT_DLOPEN "Load libnvinfer with dlopen (overlaps CUDA init)" ON)
if(TENSORRT_FOUND)
  if(DGF_WHEEL)
    # src/trt_loader.cpp looks for pip's tensorrt_libs relative to dgf_infer.
    target_compile_definitions(dgf_core PRIVATE DGF_TRT_DLOPEN
                                                DGF_TRT_PIP_LAYOUT)
    target_link_libraries(dgf_core PUBLIC ${CMAKE_DL_LIBS})
  elseif(DGF_TRT_DLOPEN)
    get_filename_component(DGF_TRT_LIB_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
    target_compile_definitions(
      dgf_core PRIVATE DGF_TRT_DLOPEN DGF_TRT_LIB_DIR="${DGF_TRT_LIB_DIR}")
    target_link_libraries(dgf_core PUBLIC ${CMAKE_DL_LIBS})
  else()
    target_link_libraries(dgf_core PUBLIC ${TENSORRT_LIBRARY})
  endif()
endif()

if(DGF_WITH_PARQUET)
  # The Arrow / Parquet code is a plugin (libdgf_parquet.so, next to dgf_infer)
  # that ParquetWriter loads with dlopen on first use: runs that write other
  # formats do not load Arrow, Parquet and their dependencies at start-up.
  add_library(dgf_parquet SHARED src/parquet_plugin.cpp)
  target_link_libraries(dgf_parquet PRIVATE Arrow::arrow_shared
                                            Parquet::parquet_shared)
  set_target_properties(dgf_parquet PROPERTIES CXX_VISIBILITY_PRESET hidden)
  target_compile_definitions(
    dgf_core PRIVATE DGF_PARQUET_PLUGIN_DIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(dgf_core PUBLIC ${CMAKE_DL_LIBS})
  install(TARGETS dgf_parquet LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)
endif()

if(DGF_WITH_OPENMP AND OpenMP_CXX_FOUND)
  target_link_libraries(dgf_core PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(dgf_core PUBLIC DGF_WITH_OPENMP)
endif()

# NVTX ranges for nsys/ncu profiling. Header-only; the library (nvToolsExt) is
# provided by the CUDA toolkit.
if(DGF_WITH_NVTX)
  target_compile_definitions(dgf_core PUBLIC DGF_WITH_NVTX)
  target_link_libraries(dgf_core PUBLIC CUDA::nvtx3)
  message(STATUS "NVTX ranges enabled (DGF_WITH_NVTX=ON)")
endif()

# Compiler optimizations for better vectorization
if(DGF_MARCH_NATIVE)
  target_compile_options(
    dgf_core
    PRIVATE $<$<CXX_COMPILER_ID:GNU>:-march=native -ftree-vectorize>
            $<$<CXX_COMPILER_ID:Clang>:-march=native -fvectorize>
            $<$<CXX_COMPILER_ID:AppleClang>:-march=native>)
else()
  target_compile_options(
    dgf_core PRIVATE $<$<CXX_COMPILER_ID:GNU>:-ftree-vectorize>
                     $<$<CXX_COMPILER_ID:Clang>:-fvectorize>)
endif()

# Compile definitions
target_compile_definitions(
  dgf_core PUBLIC $<$<BOOL:${TENSORRT_FOUND}>:DGF_WITH_TENSORRT>)

if(TENSORRT_FOUND AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
  target_compile_options(
    dgf_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>)
endif()

# ============================================================================
# Python Module
# ============================================================================

if(DGF_BUILD_PYTHON)
  pybind11_add_module(
    dgf_cpp
    python/bindings.cpp
    python/bind_types.cpp
    python/bind_postprocess.cpp
    python/bind_config.cpp
    python/bind_pipeline.cpp
    python/bind_io.cpp
    python/bind_encoding.cpp
    python/bind_engine.cpp
    python/bind_classifier.cpp)
  target_link_libraries(dgf_cpp PRIVATE dgf_core)
  dgf_warnings(dgf_cpp)

  # Install Python module to proper site-packages location
  if(DGF_WHEEL)
    install(TARGETS dgf_cpp LIBRARY DESTINATION ${SKBUILD_PLATLIB_DIR})
  elseif(Python_SITEARCH)
    install(TARGETS dgf_cpp LIBRARY DESTINATION ${Python_SITEARCH})
  else()
    # Fallback to manual path
    install(TARGETS dgf_cpp
            LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib/python)
  endif()
endif()

# ============================================================================
# CLI Application
# ============================================================================

# Argument parsing + output helpers of dgf_infer: a library of their own (no
# TensorRT needed) so the CPU tests can link them.
if(DGF_BUILD_CLI)
  add_library(dgf_infer_cli STATIC apps/dgf_infer_args.cpp
                                   apps/dgf_infer_output.cpp)
  target_link_libraries(dgf_infer_cli PUBLIC dgf_core)
  target_include_directories(dgf_infer_cli
                             PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/apps)
  dgf_warnings(dgf_infer_cli)
endif()

if(DGF_BUILD_CLI AND TENSORRT_FOUND)
  add_executable(dgf_infer apps/dgf_infer.cpp apps/dgf_infer_run.cpp
                           apps/dgf_infer_teardown.cpp)
  target_link_libraries(dgf_infer PRIVATE dgf_infer_cli dgf_core)
  # src/: the private omp_budget.hpp / profiling.hpp helpers
  target_include_directories(dgf_infer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  dgf_warnings(dgf_infer)

  # Install CLI
  if(DGF_WHEEL)
    install(TARGETS dgf_infer RUNTIME DESTINATION ${SKBUILD_SCRIPTS_DIR})
  else()
    install(TARGETS dgf_infer RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin)
  endif()
endif()

# ============================================================================
# Tests
# ============================================================================

if(DGF_BUILD_TESTS)
  enable_testing()

  # Find GTest, fall back to FetchContent
  find_package(GTest CONFIG QUIET)

  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(
      googletest
      GIT_REPOSITORY https://github.com/google/googletest.git
      GIT_TAG v1.14.0)
    set(gtest_force_shared_crt
        ON
        CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
    set(GTest_FOUND TRUE)
  endif()

  if(GTest_FOUND)
    include(GoogleTest) # gtest_discover_tests

    # dgf_add_gtest(<name> [INTERNAL] [SOURCES f...] [LINK lib...] [DEFS d...]
    # [OPTIONS o...] [PROPERTIES p...]) builds tests/<name>.cpp (or SOURCES)
    # against dgf_core (or LINK) + gtest_main with the project warnings;
    # INTERNAL also sees the private headers in src/. Every gtest case becomes
    # its own ctest test "<name>.<Suite>.<Case>" (gtest_discover_tests), so a
    # GTEST_SKIP case is reported as skipped, not passed. PROPERTIES are extra
    # ctest properties of every case.
    function(dgf_add_gtest name)
      cmake_parse_arguments(T "INTERNAL" ""
                            "SOURCES;LINK;DEFS;OPTIONS;PROPERTIES" ${ARGN})
      if(NOT T_SOURCES)
        set(T_SOURCES tests/${name}.cpp)
      endif()
      if(NOT T_LINK)
        set(T_LINK dgf_core)
      endif()
      add_executable(${name} ${T_SOURCES})
      target_link_libraries(${name} PRIVATE ${T_LINK} GTest::gtest_main
                                            nlohmann_json::nlohmann_json)
      if(T_INTERNAL)
        target_include_directories(${name} PRIVATE src)
      endif()
      if(T_DEFS)
        target_compile_definitions(${name} PRIVATE ${T_DEFS})
      endif()
      if(T_OPTIONS)
        target_compile_options(${name} PRIVATE ${T_OPTIONS})
      endif()
      dgf_warnings(${name})
      gtest_discover_tests(
        ${name}
        TEST_PREFIX "${name}." DISCOVERY_MODE PRE_TEST
        PROPERTIES SKIP_REGULAR_EXPRESSION "\\[  SKIPPED \\]" ${T_PROPERTIES})
    endfunction()

    # Unit suites (without a CUDA device their GPU cases skip or fall back to
    # the CPU)
    dgf_add_gtest(test_orf_finder INTERNAL)
    if(TENSORRT_FOUND) # tests the single-pass kernels, built only with TensorRT
      dgf_add_gtest(test_fused_encoder INTERNAL)
    endif()
    dgf_add_gtest(test_fused_head INTERNAL)
    dgf_add_gtest(test_fused_start_pool INTERNAL)
    dgf_add_gtest(test_fused_head_wide INTERNAL)
    dgf_add_gtest(test_device_buffer)
    dgf_add_gtest(test_logits_to_scores INTERNAL)
    dgf_add_gtest(test_post_processing)
    dgf_add_gtest(test_codon_classifier INTERNAL)
    dgf_add_gtest(test_codon_features)
    dgf_add_gtest(test_output_writer)
    dgf_add_gtest(test_protein)
    dgf_add_gtest(test_candidate_rows INTERNAL)
    dgf_add_gtest(test_config INTERNAL)
    dgf_add_gtest(test_gbm_loaders INTERNAL)
    if(ZLIB_FOUND)
      dgf_add_gtest(test_fasta_reader DEFS DGF_TEST_HAVE_ZLIB)
    else()
      dgf_add_gtest(test_fasta_reader)
    endif()
    # E2E: relies on cached FASTAs the Python E2E test downloads from NCBI
    # (DGF_NETWORK=1); skipped while the cache is empty
    dgf_add_gtest(test_codon_classifier_e2e)

    # Partial-gene module (reference semantics of the Python partial-gene
    # module; one test also runs the CUDA GBM backend when a GPU is present).
    # Needs a partial-gene assets directory:
    # models/genemodel/lean_cl1_edge.partial (the bundle the golden records
    # belong to), else the first models/genemodel/*.partial/ holding a
    # v3_bundle.json (override with -DDGF_PARTIAL_ASSETS_DIR=... or
    # $DGF_PARTIAL_ASSETS). A configured directory that does not load fails the
    # tests; without one they skip.
    if(NOT DGF_PARTIAL_ASSETS_DIR)
      set(_pg_shipped
          "${CMAKE_CURRENT_SOURCE_DIR}/../models/genemodel/lean_cl1_edge.partial"
      )
      if(EXISTS "${_pg_shipped}/v3_bundle.json")
        get_filename_component(DGF_PARTIAL_ASSETS_DIR "${_pg_shipped}" ABSOLUTE)
      else()
        file(
          GLOB
          _pg_bundles
          "${CMAKE_CURRENT_SOURCE_DIR}/../models/genemodel/*.partial/v3_bundle.json"
        )
        if(_pg_bundles)
          list(SORT _pg_bundles)
          list(GET _pg_bundles 0 _pg_first)
          get_filename_component(DGF_PARTIAL_ASSETS_DIR "${_pg_first}"
                                 DIRECTORY)
        endif()
      endif()
    endif()
    set(DGF_PARTIAL_ASSETS_DIR
        "${DGF_PARTIAL_ASSETS_DIR}"
        CACHE PATH "partial-gene assets (v3_bundle.json) for the tests")
    if(DGF_PARTIAL_ASSETS_DIR AND NOT EXISTS
                                  "${DGF_PARTIAL_ASSETS_DIR}/v3_bundle.json")
      message(
        WARNING
          "DGF_PARTIAL_ASSETS_DIR=${DGF_PARTIAL_ASSETS_DIR} has no v3_bundle.json: "
          "test_partial_genes will fail")
    elseif(NOT DGF_PARTIAL_ASSETS_DIR)
      message(
        WARNING
          "No partial-gene assets found: test_partial_genes will skip its "
          "bundle tests (set -DDGF_PARTIAL_ASSETS_DIR)")
    endif()
    dgf_add_gtest(
      test_partial_genes
      INTERNAL
      OPTIONS
      -ffp-contract=off
      DEFS
      DGF_PARTIAL_ASSETS_DEFAULT="${DGF_PARTIAL_ASSETS_DIR}"
      PROPERTIES
      ENVIRONMENT
      "DGF_PARTIAL_ASSETS=${DGF_PARTIAL_ASSETS_DIR}")

    # dgf_infer argument parsing / output helpers (CPU-only), and the binary's
    # --help / --version / usage-error exit codes + the wiki's copy of --help
    if(TARGET dgf_infer_cli)
      dgf_add_gtest(test_cli LINK dgf_infer_cli DEFS
                    DGF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    endif()
    if(TARGET dgf_infer)
      add_test(
        NAME dgf_infer_cli_exit_codes
        COMMAND
          ${CMAKE_COMMAND} -DDGF_INFER=$<TARGET_FILE:dgf_infer>
          -DWIKI=${CMAKE_CURRENT_SOURCE_DIR}/../wiki/CLI-Reference.md -P
          ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli.cmake)
      # no GPU needed: every case exits before CUDA start-up
      set_tests_properties(dgf_infer_cli_exit_codes
                           PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=")
    endif()

    # Opt-in GPU checks (DGF_GPU_TESTS=1): dgf_infer byte identity across
    # --pipelines / sharding / packing / streaming / ORF-buffer regrowth, gzip
    # and record-less inputs, an optional baseline build (DGF_BASELINE_INFER)
    # and a --serve smoke test (tests/gpu_checks.py). Skipped otherwise.
    if(TARGET dgf_infer AND Python_EXECUTABLE)
      get_filename_component(_dgf_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/.."
                             ABSOLUTE)
      add_test(
        NAME gpu_checks
        COMMAND
          ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu_checks.py
          --dgf-infer $<TARGET_FILE:dgf_infer> --repo ${_dgf_repo_root})
      set_tests_properties(gpu_checks PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT
                                                 7200 LABELS gpu)
      # C++ <-> Python parity (tests/test_cpp_python_comparison.py, opt-in:
      # DGF_PARITY=1): the bindings of this build and its dgf_infer.
      if(TARGET dgf_cpp)
        add_test(
          NAME cpp_python_parity
          COMMAND
            ${CMAKE_COMMAND} -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:dgf_cpp>:${_dgf_repo_root}"
            DGF_INFER=$<TARGET_FILE:dgf_infer> ${Python_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_opt_in.py DGF_PARITY --
            ${Python_EXECUTABLE} -m unittest discover -s tests -t tests -p
            test_cpp_python_comparison.py -v
          WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(
          cpp_python_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 7200 LABELS
                                       gpu)
      endif()
    endif()

    # Coding-potential re-ranker parity (rescore_batch) vs the Python reference
    # on tests/data/reranker_parity.jsonl. Needs the re-ranker sidecar those
    # records were made with: -DDGF_RERANKER_BIN=... (default
    # models/genemodel/lean_cl1_edge.reranker.bin when present, else skipped).
    if(NOT DGF_RERANKER_BIN)
      set(_rr_shipped
          "${CMAKE_CURRENT_SOURCE_DIR}/../models/genemodel/lean_cl1_edge.reranker.bin"
      )
      if(EXISTS "${_rr_shipped}")
        get_filename_component(DGF_RERANKER_BIN "${_rr_shipped}" ABSOLUTE)
      endif()
    endif()
    set(DGF_RERANKER_BIN
        "${DGF_RERANKER_BIN}"
        CACHE FILEPATH "re-ranker sidecar (.reranker.bin) for the parity test")
    dgf_add_gtest(
      test_coding_reranker_parity
      INTERNAL
      DEFS
      DGF_RERANKER_BIN_DEFAULT="${DGF_RERANKER_BIN}"
      DGF_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
      PROPERTIES
      ENVIRONMENT
      "DGF_RERANKER_BIN=${DGF_RERANKER_BIN}")

    if(TENSORRT_FOUND)
      # Engine tests: a deployed single-pass sidecar
      # (-DDGF_TEST_SP_ENGINE=<x.singlepass.json>; default: the deployed
      # lean_cl1_edge engine for the GPU the test runs on, looked up at run time
      # under outputs/rt_engines/ of DGF_REPO_DIR; $DGF_TEST_SP_ENGINE
      # overrides). Without one those cases are reported as skipped.
      set(DGF_TEST_SP_ENGINE
          ""
          CACHE FILEPATH "single-pass sidecar for test_pipeline")
      get_filename_component(_dgf_repo "${CMAKE_CURRENT_SOURCE_DIR}/.."
                             ABSOLUTE)
      dgf_add_gtest(
        test_pipeline DEFS DGF_TEST_SP_ENGINE_DEFAULT="${DGF_TEST_SP_ENGINE}"
        DGF_REPO_DIR="${_dgf_repo}")
    endif()
  else()
    message(STATUS "GTest not found. Tests will not be built.")
  endif()
endif()

# ============================================================================
# Link-Time Optimization (Release only)
# ============================================================================

include(CheckIPOSupported)
check_ipo_supported(
  RESULT DGF_IPO_OK
  OUTPUT DGF_IPO_ERR
  LANGUAGES CXX)
if(DGF_IPO_OK)
  set_property(TARGET dgf_core PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  if(TARGET dgf_cpp)
    set_property(TARGET dgf_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE
                                         ON)
  endif()
  if(TARGET dgf_infer_cli)
    set_property(TARGET dgf_infer_cli
                 PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  endif()
  if(TARGET dgf_infer)
    set_property(TARGET dgf_infer PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE
                                           ON)
  endif()
  message(STATUS "LTO/IPO: enabled for Release")
else()
  message(STATUS "LTO/IPO: unsupported (${DGF_IPO_ERR})")
endif()

# ============================================================================
# Installation
# ============================================================================

if(NOT DGF_WHEEL)
  # Install headers
  install(DIRECTORY include/dgf DESTINATION ${CMAKE_INSTALL_PREFIX}/include)

  # Install library
  install(TARGETS dgf_core ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
endif()

# ============================================================================
# Summary
# ============================================================================

message(STATUS "")
message(STATUS "DeepGeneFinder C++/CUDA Configuration Summary")
message(STATUS "=============================================")
message(STATUS "  CUDA Version:     ${CUDAToolkit_VERSION}")
message(STATUS "  TensorRT:         ${TENSORRT_FOUND}")
message(STATUS "  OpenMP:           ${DGF_WITH_OPENMP}")
message(STATUS "  Python bindings:  ${DGF_BUILD_PYTHON}")
message(STATUS "  CLI application:  ${DGF_BUILD_CLI}")
message(STATUS "  Tests:            ${DGF_BUILD_TESTS}")
message(STATUS "  Parquet support:  ${DGF_WITH_PARQUET}")
message(STATUS "  -march=native:    ${DGF_MARCH_NATIVE}")
message(STATUS "")
