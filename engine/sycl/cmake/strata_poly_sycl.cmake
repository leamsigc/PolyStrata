# engine/sycl/cmake/strata_poly_sycl.cmake - strata-poly (engine/src/poly) on SYCL, for Qwen3.6-35B-A3B on Intel GPUs.
# EXPERIMENTAL. engine/sycl/CMakeLists.txt includes it when -DSTRATA_SYCL_POLY=ON, before its own targets and flags, and
# returns after it: such a build directory has strata-poly and its tests, not the Flash-Next engine `strata`.
#
# The Metal port's approach (engine/metal/CMakeLists.txt, STRATA_METAL_POLY): the shared host sources from engine/src
# compile UNCHANGED as plain C++ (icpx without -fsycl), with include/poly_compat (Metal's metal_compat for Linux and
# glibc) first on their include path, so their CUDA runtime calls reach strata::gpu, which src/poly/runtime.cpp
# implements on SYCL. The kernels the host code calls (include/strata/poly/kernels.hpp, strata/kernels/native_mmvq.hpp,
# src/poly/mmq.hpp, ...) are src/poly's SYCL code; an entry point with none stops the run with its name and exit status
# 3 (src/poly/unported.cpp, written by tools/gen_poly_unported.py).
#
#   cmake -S engine/sycl -B build-poly-sycl -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_SYCL_POLY=ON
#   cmake --build build-poly-sycl --target strata-poly && ctest --test-dir build-poly-sycl -L poly
#
# The kernels keep icpx's default floating-point model and pick their sub-group size each (16 or 32), unlike the
# Flash-Next engine's -fp-model=precise and sub-group 32 everywhere; their tests and the engine's checks were made so.

set(_poly_dir ${CMAKE_CURRENT_LIST_DIR}/..)   # engine/sycl
set(_poly_src ${STRATA_ROOT}/src)
set(STRATA_POLY_SYCL_AOT "" CACHE STRING "AOT device for strata-poly's SYCL kernels, e.g. ptl-h (empty: SPIR-V, JIT at run time)")

find_package(Threads REQUIRED)

# the Strata quant layer (the CPU experts, the tensor types read on the host): engine/cmake/backends/quant.cmake
set(STRATA_QUANT_ROOT ${STRATA_ROOT})
set(STRATA_CPU_X86 ON)
include(${STRATA_ROOT}/cmake/backends/quant.cmake)
strata_quant_layer()

# the speculation components that need no GPU (engine/cmake/backends/cpu.cmake's strata_spec)
add_library(strata_spec STATIC ${_poly_src}/spec/suffix_drafter.cpp ${_poly_src}/spec/controller.cpp
            ${_poly_src}/spec/draft_policy.cpp ${_poly_src}/spec/draft_source.cpp)
target_include_directories(strata_spec PUBLIC ${STRATA_ROOT}/include)

set(_poly_sycl_flags -fsycl)
if(STRATA_POLY_SYCL_AOT)
  list(APPEND _poly_sycl_flags -fsycl-targets=spir64_gen,spir64)
  set(_poly_sycl_link -fsycl -fsycl-targets=spir64_gen,spir64 "SHELL:-Xsycl-target-backend=spir64_gen \"-device ${STRATA_POLY_SYCL_AOT}\"")
else()
  set(_poly_sycl_link -fsycl)
endif()
# the SPIR-V extensions of the Xe built-ins some kernels take (2D block loads, dpas with registers, dp4a)
list(APPEND _poly_sycl_link "SHELL:-Xspirv-translator -spirv-ext=+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_KHR_integer_dot_product")

# strata::gpu on SYCL, and the CUDA runtime names over it; strata/gpu/runtime.hpp is the Metal port's backend-neutral
# runtime interface, taken from metal/include as it is
add_library(strata_poly_sycl_gpu STATIC ${_poly_dir}/src/poly/runtime.cpp)
target_include_directories(strata_poly_sycl_gpu BEFORE PUBLIC ${_poly_dir}/include/poly_compat ${STRATA_ROOT}/metal/include)
target_include_directories(strata_poly_sycl_gpu PRIVATE ${_poly_dir}/include)   # dpct's default queue
target_compile_definitions(strata_poly_sycl_gpu PUBLIC STRATA_GPU_SYCL=1)
target_compile_options(strata_poly_sycl_gpu PRIVATE ${_poly_sycl_flags})
target_link_options(strata_poly_sycl_gpu PUBLIC ${_poly_sycl_link})

# the kernels strata-poly calls
set(_poly_kernels ${_poly_dir}/src/poly/basic.cpp ${_poly_dir}/src/poly/blas.cpp ${_poly_dir}/src/poly/mmvq.cpp
                  ${_poly_dir}/src/poly/inkling.cpp ${_poly_dir}/src/poly/inkling_attend.cpp
                  ${_poly_dir}/src/poly/inkling_draft.cpp ${_poly_dir}/src/poly/qwen4.cpp
                  ${_poly_dir}/src/poly/qwen4_qsa.cpp ${_poly_dir}/src/poly/qwen4_gdn.cpp ${_poly_dir}/src/poly/qwen4_extra.cpp
                  ${_poly_dir}/src/poly/dflash2_kernels.cpp ${_poly_dir}/src/poly/draft_head_q4.cpp
                  ${_poly_dir}/src/poly/draft_head_screen.cpp)
# Qwen4's DFlash2 drafter: dflash2.cpp is dflash2_poly.cu's host code over poly_compat (plain C++, as the shared host
# files are), dflash2_kernels.cpp its kernels
add_library(strata_poly_sycl_kernels STATIC ${_poly_dir}/src/poly/host.cpp ${_poly_dir}/src/poly/unported.cpp
            ${_poly_dir}/src/poly/dflash2.cpp ${_poly_dir}/src/poly/dmtp_unported.cpp ${_poly_kernels})
target_include_directories(strata_poly_sycl_kernels PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
set_source_files_properties(${_poly_kernels} PROPERTIES COMPILE_OPTIONS "${_poly_sycl_flags}")
# Inkling 2's kernels at -fp-model=precise: every operation as written, no reciprocal or approximate division and no
# multiply-add fused across statements.  Under the default model the compiler chose differently in different kernels:
# a fused kernel (ink_conv_mix(), ink_moe_conv_mix(), what a whole recorded pass runs) did not give the bits of the
# kernels it replaces, and the qk clip's scale in ink_qkv() (a token) and ink_qkv_win() (a window of guesses) differed
# wherever the clip took effect, so a window's checked tokens were not what one token at a time computed.
set_source_files_properties(${_poly_dir}/src/poly/inkling.cpp ${_poly_dir}/src/poly/inkling_attend.cpp
                            ${_poly_dir}/src/poly/qwen4.cpp ${_poly_dir}/src/poly/qwen4_qsa.cpp
                            ${_poly_dir}/src/poly/qwen4_gdn.cpp ${_poly_dir}/src/poly/qwen4_extra.cpp
                            ${_poly_dir}/src/poly/draft_head_q4.cpp ${_poly_dir}/src/poly/draft_head_screen.cpp
                            PROPERTIES COMPILE_OPTIONS "${_poly_sycl_flags};-fp-model=precise")
target_link_libraries(strata_poly_sycl_kernels PUBLIC strata_poly_sycl_gpu)
find_package(MKL CONFIG REQUIRED)   # oneMKL's SYCL BLAS: gemm_f32 and a prompt's attention (src/poly/blas.cpp)
target_link_libraries(strata_poly_sycl_kernels PUBLIC MKL::MKL_SYCL::BLAS)

# the engine: engine/cmake/strata_poly.cmake's strata-poly without its .cu files; Qwen4's PLE reader (--ple-direct) with it
add_library(strata_poly_sycl_engine OBJECT ${_poly_src}/poly/engine.cpp ${_poly_src}/poly/expert_card.cpp
            ${_poly_src}/poly/glm5next.cpp ${_poly_src}/poly/qwen35.cpp ${_poly_src}/poly/gemma4.cpp
            ${_poly_src}/poly/deepseek4.cpp ${_poly_src}/poly/lfm2moe.cpp ${_poly_src}/poly/flint.cpp ${_poly_src}/poly/nanbeige.cpp
            ${_poly_src}/poly/kolibri1.cpp ${_poly_src}/poly/spark25.cpp ${_poly_src}/poly/laguna.cpp ${_poly_src}/poly/qwen4.cpp ${_poly_src}/poly/inkling2.cpp
            ${_poly_src}/poly/inkling2_pictures.cpp ${_poly_src}/poly/cpu_experts.cpp ${_poly_src}/poly/spill.cpp
            ${_poly_src}/poly/basinkv.cpp ${_poly_src}/poly/cold_lut_cache.cpp ${_poly_src}/poly/win_direct_io.cpp ${_poly_src}/ngram/ple_reader.cpp ${_poly_src}/platform/direct_file.cpp
            ${_poly_src}/core/conversation_memory.cpp ${_poly_src}/core/conversation_file.cpp
            ${_poly_src}/platform/memory.cpp)
# BasinKV (--basinkv) is CUDA's and HIP's (basinkv.cu): its host-only pool says so, and the engine refuses it at load
set_source_files_properties(${_poly_src}/poly/basinkv.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_BASINKV_HOST_ONLY=1)
target_include_directories(strata_poly_sycl_engine PUBLIC ${STRATA_ROOT}/include)
target_compile_definitions(strata_poly_sycl_engine PUBLIC STRATA_VERSION="${PROJECT_VERSION}-sycl-poly")
target_compile_options(strata_poly_sycl_engine PUBLIC -Wno-unused-parameter -Wno-deprecated-declarations)
if(STRATA_CPU_X86)
  target_sources(strata_poly_sycl_engine PRIVATE ${_poly_src}/poly/cpu_iq2xs_avx2.cpp)
  set_source_files_properties(${_poly_src}/poly/cpu_iq2xs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_property(SOURCE ${_poly_src}/poly/cpu_experts.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_POLY_HAVE_IQ2XS_AVX2=1)
endif()
target_link_libraries(strata_poly_sycl_engine PUBLIC strata_poly_sycl_kernels strata_poly_sycl_gpu strata_spec strata_quant
                      Threads::Threads ${CMAKE_DL_LIBS})

# named strata-poly, as the CUDA, HIP and Metal builds name it: the server knows the engine by that name
if(NOT TARGET strata_poly_xgrammar)
  add_subdirectory(${STRATA_ROOT}/third_party/xgrammar ${CMAKE_CURRENT_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)
endif()
add_executable(strata-poly ${_poly_src}/poly/main.cpp ${_poly_src}/poly/grammar.cpp)
target_link_libraries(strata-poly PRIVATE strata_poly_sycl_engine strata_poly_xgrammar)
# the engine's logits for a list of tokens, to hold against llama.cpp's, run by hand as on CUDA (cmake/strata_poly.cmake)
add_executable(poly_logits_dump ${_poly_src}/poly/logits_dump.cpp)
target_link_libraries(poly_logits_dump PRIVATE strata_poly_sycl_engine)

include(CTest)
if(BUILD_TESTING)
  add_executable(poly_grammar_test ${_poly_src}/poly/grammar_test.cpp ${_poly_src}/poly/grammar.cpp)
  target_link_libraries(poly_grammar_test PRIVATE strata_poly_xgrammar Threads::Threads)
  add_test(NAME poly_grammar_test COMMAND poly_grammar_test)
  set_tests_properties(poly_grammar_test PROPERTIES LABELS "sycl;poly;cpu")
  add_executable(think_budget_test ${_poly_src}/poly/think_budget_test.cpp)
  target_include_directories(think_budget_test PRIVATE ${_poly_src}/poly)
  target_link_libraries(think_budget_test PRIVATE Threads::Threads)
  add_test(NAME think_budget_test COMMAND think_budget_test)
  set_tests_properties(think_budget_test PROPERTIES LABELS "sycl;poly;cpu")
  add_test(NAME poly_sycl_usage COMMAND strata-poly)   # no arguments: the usage, and the end
  set_tests_properties(poly_sycl_usage PROPERTIES PASS_REGULAR_EXPRESSION "usage: strata-poly" LABELS "sycl;poly")
  # the kernels against the host (they need the GPU)
  foreach(t mmvq attend gdn mmq gemv q4small pattn gdn_sig qsa_score)
    add_executable(poly_sycl_${t}_test ${_poly_dir}/poly_tests/${t}_test.cpp)
    target_compile_options(poly_sycl_${t}_test PRIVATE ${_poly_sycl_flags})
    target_include_directories(poly_sycl_${t}_test PRIVATE ${STRATA_ROOT}/include ${_poly_src})
    target_link_libraries(poly_sycl_${t}_test PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
    add_test(NAME poly_sycl_${t} COMMAND poly_sycl_${t}_test)
    set_tests_properties(poly_sycl_${t} PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu)
  endforeach()
  # the DFlash2 drafter's XMX attention: both query tiles a work-group = a tile a work-group, bitwise
  add_executable(poly_sycl_df2_attn_test ${_poly_dir}/poly_tests/df2_attn_test.cpp)
  target_compile_options(poly_sycl_df2_attn_test PRIVATE ${_poly_sycl_flags})
  target_include_directories(poly_sycl_df2_attn_test PRIVATE ${STRATA_ROOT}/include ${_poly_src} ${_poly_dir}/src/poly)
  target_link_libraries(poly_sycl_df2_attn_test PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
  add_test(NAME poly_sycl_df2_attn COMMAND poly_sycl_df2_attn_test)
  set_tests_properties(poly_sycl_df2_attn PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77)
  # DIAGNOSTIC (not a ctest): native_mmvq time per call on Qwen4's dense Q8_0 shapes, 1..8 columns
  add_executable(poly_sycl_mmvq_bench ${_poly_dir}/poly_tests/mmvq_bench.cpp)
  target_compile_options(poly_sycl_mmvq_bench PRIVATE ${_poly_sycl_flags})
  target_include_directories(poly_sycl_mmvq_bench PRIVATE ${STRATA_ROOT}/include ${_poly_src})
  target_link_libraries(poly_sycl_mmvq_bench PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
  # route_test.cu from src/poly: host code only (CUDA runtime calls and route_rows()), so it compiles unchanged as C++
  # over poly_compat, as the engine does, against this port's route_rows(); with rows of NaN or -inf scores, which
  # never give the sentinel id
  set_source_files_properties(${_poly_src}/poly/route_test.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
  add_executable(poly_sycl_route_test ${_poly_src}/poly/route_test.cu)
  target_include_directories(poly_sycl_route_test PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
  target_compile_options(poly_sycl_route_test PRIVATE -Wno-unused-parameter -fp-model=precise)
  target_link_libraries(poly_sycl_route_test PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
  add_test(NAME poly_sycl_route COMMAND poly_sycl_route_test)
  set_tests_properties(poly_sycl_route PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu)
  # route_rows() with gate 4 (--cache-bias) against Engine::route_cached()'s host math, also host code over poly_compat
  add_executable(poly_sycl_route_cache_bias_test ${_poly_dir}/poly_tests/route_cache_bias_test.cpp)
  target_include_directories(poly_sycl_route_cache_bias_test PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
  target_compile_options(poly_sycl_route_cache_bias_test PRIVATE -Wno-unused-parameter -fp-model=precise)
  target_link_libraries(poly_sycl_route_cache_bias_test PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
  add_test(NAME poly_sycl_route_cache_bias COMMAND poly_sycl_route_cache_bias_test)
  set_tests_properties(poly_sycl_route_cache_bias PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu
                       SKIP_RETURN_CODE 77)
  # the lifetimes of events and graphs in runtime.cpp (capture, fork and join, destruction), host code over poly_compat
  add_executable(poly_sycl_graph_events_test ${_poly_dir}/poly_tests/graph_events_test.cpp)
  target_include_directories(poly_sycl_graph_events_test PRIVATE ${STRATA_ROOT}/include ${_poly_src})
  target_compile_options(poly_sycl_graph_events_test PRIVATE -Wno-unused-parameter)
  target_link_libraries(poly_sycl_graph_events_test PRIVATE strata_poly_sycl_gpu)
  add_test(NAME poly_sycl_graph_events COMMAND poly_sycl_graph_events_test)
  set_tests_properties(poly_sycl_graph_events PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77)
  # the same from two threads: waits on an event while its capture ends and its graph goes (capture_mu)
  add_executable(poly_sycl_graph_threads_test ${_poly_dir}/poly_tests/graph_threads_test.cpp)
  target_include_directories(poly_sycl_graph_threads_test PRIVATE ${STRATA_ROOT}/include ${_poly_src})
  target_compile_options(poly_sycl_graph_threads_test PRIVATE -Wno-unused-parameter)
  target_link_libraries(poly_sycl_graph_threads_test PRIVATE strata_poly_sycl_gpu Threads::Threads)
  add_test(NAME poly_sycl_graph_threads COMMAND poly_sycl_graph_threads_test)
  set_tests_properties(poly_sycl_graph_threads PROPERTIES LABELS "sycl;gpu;poly" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77)
  # Inkling 2's kernel tests from src/poly: host code only (CUDA runtime calls and the kernels' entry points), so they
  # compile unchanged as C++ over poly_compat, as the engine does, against this port's kernels
  foreach(t inkling2 inkling2_attend qwen4 dflash2_poly draft_head_screen)
    set_source_files_properties(${_poly_src}/poly/${t}_test.cu PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
    add_executable(poly_sycl_${t}_test ${_poly_src}/poly/${t}_test.cu)
    target_include_directories(poly_sycl_${t}_test PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
    # -fp-model=precise: the host references round every operation as written, as g++ and nvcc's host compiler do.
    # At icpx's default model the convolutions' "CUDA-rounded references" (h_conv_f32()) came out with other bits.
    target_compile_options(poly_sycl_${t}_test PRIVATE -Wno-unused-parameter -fp-model=precise)
    target_link_libraries(poly_sycl_${t}_test PRIVATE strata_poly_sycl_kernels strata_poly_sycl_gpu strata_quant)
  endforeach()
  # As on CUDA, poly_sycl_inkling2_attend_test is run by hand; poly_sycl_inkling2_test has a label of its own,
  # `ctest -L inkling`
  add_test(NAME poly_sycl_inkling2 COMMAND poly_sycl_inkling2_test)
  set_tests_properties(poly_sycl_inkling2 PROPERTIES LABELS "sycl;gpu;inkling" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77)
  add_test(NAME poly_sycl_qwen4 COMMAND poly_sycl_qwen4_test)
  set_tests_properties(poly_sycl_qwen4 PROPERTIES LABELS "sycl;gpu;poly;qwen4" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77)
  # the DFlash2 drafter's synthetic suite (CPU reference parity in BF16, Q8_0 and Q4_0, causal and not, graphs on and
  # off, the tap bounds); with --model-dir DIR it loads a real drafter and times it, as on CUDA
  add_test(NAME poly_sycl_dflash2 COMMAND poly_sycl_dflash2_poly_test)
  set_tests_properties(poly_sycl_dflash2 PROPERTIES LABELS "sycl;gpu;poly;qwen4" RESOURCE_LOCK sycl_gpu SKIP_RETURN_CODE 77
                       TIMEOUT 600)
  # the 2-bit screen draft head against a full-vocab float reference, its top-1, and Leviathan's rejection sampling
  # (draft_head_screen.cpp); its timing section's limit is the CUDA build's
  target_link_libraries(poly_sycl_draft_head_screen_test PRIVATE strata_spec)
  add_test(NAME poly_sycl_draft_head_screen COMMAND poly_sycl_draft_head_screen_test)
  set_tests_properties(poly_sycl_draft_head_screen PROPERTIES LABELS "sycl;gpu;poly;qwen4" RESOURCE_LOCK sycl_gpu
                       SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_executable(poly_spark25_test ${_poly_src}/poly/spark25_test.cpp)
  target_include_directories(poly_spark25_test PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly)
  target_link_libraries(poly_spark25_test PRIVATE strata_poly_sycl_engine)
  add_test(NAME poly_spark25_test COMMAND poly_spark25_test)
  set_tests_properties(poly_spark25_test PROPERTIES LABELS "sycl;gpu;poly;synthetic" RESOURCE_LOCK sycl_gpu
                       SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(poly_nanbeige_dflash2_test ${_poly_src}/poly/nanbeige_dflash2_test.cpp)
  target_include_directories(poly_nanbeige_dflash2_test PRIVATE ${STRATA_ROOT}/include ${_poly_src}/poly)
  target_compile_options(poly_nanbeige_dflash2_test PRIVATE -Wno-unused-parameter -fp-model=precise)
  target_link_libraries(poly_nanbeige_dflash2_test PRIVATE strata_poly_sycl_engine)
  add_test(NAME poly_nanbeige_dflash2_test COMMAND poly_nanbeige_dflash2_test)
  set_tests_properties(poly_nanbeige_dflash2_test PROPERTIES LABELS "sycl;gpu;poly;synthetic" RESOURCE_LOCK sycl_gpu
                       SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
