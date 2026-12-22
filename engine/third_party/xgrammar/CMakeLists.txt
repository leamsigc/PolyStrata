cmake_minimum_required(VERSION 3.18)

if(TARGET strata_poly_xgrammar)
  return()
endif()

find_package(Threads REQUIRED)

add_library(strata_poly_xgrammar STATIC
  cpp/compiled_grammar.cc
  cpp/config.cc
  cpp/converter_ext/cohere.cc
  cpp/converter_ext/deepseek.cc
  cpp/converter_ext/gemma.cc
  cpp/converter_ext/glm.cc
  cpp/converter_ext/kimi_k3.cc
  cpp/converter_ext/minimax.cc
  cpp/converter_ext/minimax_m3.cc
  cpp/converter_ext/qwen.cc
  cpp/earley_parser.cc
  cpp/fsm.cc
  cpp/fsm_builder.cc
  cpp/grammar.cc
  cpp/grammar_builder.cc
  cpp/grammar_compiler.cc
  cpp/grammar_functor.cc
  cpp/grammar_matcher.cc
  cpp/grammar_parser.cc
  cpp/grammar_printer.cc
  cpp/json_schema_converter.cc
  cpp/lark_converter.cc
  cpp/regex_converter.cc
  cpp/structural_tag.cc
  cpp/suffix_automata.cc
  cpp/support/logging.cc
  cpp/support/recursion_guard.cc
  cpp/tokenizer_info.cc
)

set_target_properties(strata_poly_xgrammar PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(strata_poly_xgrammar PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(strata_poly_xgrammar SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/dlpack/include
)
target_include_directories(strata_poly_xgrammar SYSTEM PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/picojson
)

target_compile_definitions(strata_poly_xgrammar PUBLIC
  XGRAMMAR_ENABLE_CPPTRACE=0
  XGRAMMAR_ENABLE_INTERNAL_CHECK=0
)

if(WIN32)
  target_compile_definitions(strata_poly_xgrammar PRIVATE
    _CRT_SECURE_NO_WARNINGS
    NOMINMAX
  )
endif()

if(MSVC)
  target_compile_options(strata_poly_xgrammar PRIVATE /W2 /EHsc /utf-8)
else()
  target_compile_options(strata_poly_xgrammar PRIVATE
    -Wno-unused-parameter
    -Wno-sign-compare
    -Wno-missing-field-initializers
  )
endif()

target_link_libraries(strata_poly_xgrammar PUBLIC Threads::Threads)
