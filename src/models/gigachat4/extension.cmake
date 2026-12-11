gufo_extension_target(
  NAME gufo_gigachat4
  SOURCES extension.cpp text.cpp validation.cpp giga_tools.cpp giga_schema.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo::qwen_family ICU::i18n)

gufo_extension_target(
  NAME gufo_gigachat4_hip
  SOURCES provider.cpp runner.cpp
  LINK_LIBRARIES gufo_gigachat4 gufo_ext_hip gufo::qwen_family hip::host ICU::i18n)

if(TARGET gufo_gigachat4_hip)
  gufo_extension_hip_sources(gufo_gigachat4_hip SOURCES
    native/down_vec.hip.cpp
    kernels/gigachat_moe.hip
    kernels/gigachat_pair.hip
    kernels/gigachat_norm.hip
    kernels/gigachat_gdn.hip
    kernels/gigachat_mla.hip
    kernels/gigachat_dsa.hip
    kernels/gigachat_dsa_long.hip
    kernels/gigachat_transform.hip
    kernels/gigachat_mla_wmma.hip)
  target_include_directories(gufo_gigachat4_hip PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_definitions(gufo_gigachat4_hip PRIVATE GGML_HIP_NO_VMM)
  target_compile_options(gufo_gigachat4_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffp-contract=off>)
  # Targets live in generated extension directories: a relative source property
  # misses the actual file. Match the shared MMVQ dot-product arithmetic.
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/native/down_vec.hip.cpp" PROPERTIES COMPILE_OPTIONS
    "${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only")
endif()

gufo_extension_target(
  NAME gigachat4_mtp_parity_test
  SOURCES tests/mtp_parity.cpp
  LINK_LIBRARIES gufo_gigachat4_hip gufo_gigachat4 gufo_ext_hip gufo::qwen_family hip::host ICU::i18n)
if(TARGET gigachat4_mtp_parity_test)
  target_include_directories(gigachat4_mtp_parity_test PRIVATE ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gigachat4_text_test
  SOURCES tests/text_test.cpp
  LINK_LIBRARIES gufo_gigachat4 ICU::i18n)
if(TARGET gigachat4_text_test)
  add_test(NAME gigachat4.tool_parser COMMAND gigachat4_text_test --tool-parser)
  target_include_directories(gigachat4_text_test PRIVATE ${PROJECT_SOURCE_DIR})
  if(DEFINED ENV{GUFO_GIGA_MODEL} AND DEFINED ENV{GUFO_LLAMA_TOKENIZE})
    add_test(NAME gigachat4.text_reference
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/gigachat4/check_text_frontend.py
        --native $<TARGET_FILE:gigachat4_text_test>
        --model "$ENV{GUFO_GIGA_MODEL}" --llama-tokenize "$ENV{GUFO_LLAMA_TOKENIZE}"
        --output ${CMAKE_BINARY_DIR}/gigachat4-text-reference)
    set_tests_properties(gigachat4.text_reference PROPERTIES LABELS "gigachat4;cpu" TIMEOUT 180)
  endif()
endif()
