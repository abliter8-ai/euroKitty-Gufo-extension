# NemoChonk Nano 95B-A7B mixed-width EXL3 extension for Gufo:
# - CPU target `gufo_nemochonk_exl3`: probe, safetensors pack reader, scalar
#   EXL3 mul1 reference, Tekken BPE tokenizer, V15 chat renderer and tool
#   dialect.
# - HIP target `gufo_nemochonk_exl3_hip`: gfx1151 wave32 mixed-width + half-bit
#   EXL3 linears, 40-block GDP + Sparse DSA + Shortcut Latent MoE engine,
#   embedded s125 MTP drafter, lazy 6 bpw EXL3 / GGUF Pixtral vision encoder,
#   continuation cache adapter, and PEFT rank-3 LoRA capability.

gufo_extension_target(
  NAME gufo_nemochonk_exl3
  SOURCES
    src/extension.cpp
    src/probe.cpp
    src/exl3/pack.cpp
    src/exl3/reference.cpp
    src/text/json.cpp
    src/text/unicode_tables.cpp
    src/text/unicode.cpp
    src/text/pretokenizer.cpp
    src/text/tokenizer.cpp
    src/text/chat_template.cpp
    src/text/gufo_adapter.cpp
    src/text/tool_dialect.cpp
  LINK_LIBRARIES
    gufo_ext_core
    gufo_ext_runtime
)

if(TARGET gufo_nemochonk_exl3)
  target_include_directories(gufo_nemochonk_exl3 PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>"
  )
endif()

gufo_extension_target(
  NAME gufo_nemochonk_exl3_hip
  SOURCES
    src/provider.cpp
    src/runner.cpp
    src/vision/vision_image.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    gufo_ext_runtime
    hip::host
)

if(TARGET gufo_nemochonk_exl3_hip)
  gufo_extension_hip_sources(gufo_nemochonk_exl3_hip
    SOURCES
      src/exl3/rocm/exl3.hip.cpp
      src/vision/vision_encoder.hip
      src/engine.hip
  )
  target_compile_definitions(gufo_nemochonk_exl3_hip PRIVATE
    ENGINE_ENABLE_HIP=1
  )
  target_compile_options(gufo_nemochonk_exl3_hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-O3>
    $<$<COMPILE_LANGUAGE:HIP>:-ffast-math>
    $<$<COMPILE_LANGUAGE:HIP>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>
  )
endif()

set(_nemochonk_exl3_test_libs gufo_ext_core gufo_ext_cache)
if(ENGINE_ENABLE_HIP)
  list(APPEND _nemochonk_exl3_test_libs gufo_ext_hip)
endif()

gufo_extension_target(
  NAME nemochonk_exl3_format_test
  SOURCES
    tests/exl3_format_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3
    gufo_ext_runtime
    ${_nemochonk_exl3_test_libs}
)
if(TARGET nemochonk_exl3_format_test)
  add_test(NAME nemochonk_exl3.format COMMAND nemochonk_exl3_format_test)
  set_tests_properties(nemochonk_exl3.format PROPERTIES
    LABELS "nemochonk_exl3;cpu")
endif()

gufo_extension_target(
  NAME nemochonk_exl3_pack_test
  SOURCES
    tests/exl3_pack_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3
    gufo_ext_runtime
    ${_nemochonk_exl3_test_libs}
)
if(TARGET nemochonk_exl3_pack_test)
  add_test(NAME nemochonk_exl3.pack COMMAND nemochonk_exl3_pack_test)
  set_tests_properties(nemochonk_exl3.pack PROPERTIES
    LABELS "nemochonk_exl3;cpu")
endif()

gufo_extension_target(
  NAME nemochonk_exl3_probe_test
  SOURCES
    tests/probe_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3
    gufo_ext_runtime
    ${_nemochonk_exl3_test_libs}
)
if(TARGET nemochonk_exl3_probe_test)
  add_test(NAME nemochonk_exl3.probe COMMAND nemochonk_exl3_probe_test)
  set_tests_properties(nemochonk_exl3.probe PROPERTIES
    LABELS "nemochonk_exl3;cpu")
endif()

gufo_extension_target(
  NAME nemochonk_exl3_text_test
  SOURCES
    tests/text_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3
    gufo_ext_runtime
    ${_nemochonk_exl3_test_libs}
)
if(TARGET nemochonk_exl3_text_test)
  add_test(NAME nemochonk_exl3.text COMMAND nemochonk_exl3_text_test)
  set_tests_properties(nemochonk_exl3.text PROPERTIES
    LABELS "nemochonk_exl3;cpu")
endif()

gufo_extension_target(
  NAME nemochonk_exl3_ops_test
  SOURCES
    tests/exl3_ops_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk_exl3_hip
    gufo_nemochonk_exl3
    gufo_ext_runtime
    ${_nemochonk_exl3_test_libs}
    hip::host
)
if(TARGET nemochonk_exl3_ops_test)
  add_test(NAME nemochonk_exl3.ops COMMAND nemochonk_exl3_ops_test)
  set_tests_properties(nemochonk_exl3.ops PROPERTIES
    LABELS "nemochonk_exl3;hip")
endif()
