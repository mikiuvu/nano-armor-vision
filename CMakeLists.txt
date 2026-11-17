cmake_minimum_required(VERSION 3.20)
project(NanoArmorVision VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(NANO_ARMOR_VISION_WITH_PNP "Enable OpenCV/Eigen four-corner PnP and calibration support" ON)
option(NANO_ARMOR_VISION_WITH_WORKER "Enable single/two-slot asynchronous VisionWorker" ON)
option(NANO_ARMOR_VISION_WITH_JSON "Enable nlohmann_json configuration parsing" ON)
option(NANO_ARMOR_VISION_BUILD_TESTS "Build regression tests" ON)
option(NANO_ARMOR_VISION_BUILD_EXAMPLES "Build PPM->JSON CLI example" ON)
option(NANO_ARMOR_VISION_DEFER_TEST_HOOKS "Enable defer-decode lifecycle test hooks" OFF)
option(NANO_ARMOR_VISION_C906_RVV07 "Enable C906FDV RVV 0.7 BF16 preprocessing and decode fast path" OFF)

set(CVI_SDK_INCLUDE_DIR "" CACHE PATH
  "Directory containing external CVITEK runtime headers (cviruntime.h, cvitpu_debug.h)")

if(NOT CVI_SDK_INCLUDE_DIR AND DEFINED ENV{CVI_SDK_INCLUDE_DIR})
  set(CVI_SDK_INCLUDE_DIR "$ENV{CVI_SDK_INCLUDE_DIR}" CACHE PATH
    "Directory containing external CVITEK runtime headers (cviruntime.h, cvitpu_debug.h)" FORCE)
endif()

if(NOT CVI_SDK_INCLUDE_DIR OR NOT EXISTS "${CVI_SDK_INCLUDE_DIR}/cviruntime.h" OR
   NOT EXISTS "${CVI_SDK_INCLUDE_DIR}/cvitpu_debug.h")
  message(FATAL_ERROR
    "CVITEK runtime headers not found (need cviruntime.h and cvitpu_debug.h). "
    "Pass -DCVI_SDK_INCLUDE_DIR=<path> or run scripts/fetch_cvi_headers.py first.")
endif()

if(NANO_ARMOR_VISION_DEFER_TEST_HOOKS AND
   (NOT NANO_ARMOR_VISION_BUILD_TESTS OR NOT NANO_ARMOR_VISION_WITH_WORKER))
  message(FATAL_ERROR
    "NANO_ARMOR_VISION_DEFER_TEST_HOOKS requires NANO_ARMOR_VISION_BUILD_TESTS and NANO_ARMOR_VISION_WITH_WORKER")
endif()

# --- Core (pure C++17 stdlib + dlopen + external CVI SDK include) ---
add_library(nano_armor_vision_core STATIC
  src/ppm.cpp
  src/armor_decode.cpp
  src/npu_runtime.cpp
  src/armor_detector.cpp
)
add_library(NanoArmorVision::core ALIAS nano_armor_vision_core)
set_target_properties(nano_armor_vision_core PROPERTIES EXPORT_NAME core POSITION_INDEPENDENT_CODE ON)

target_include_directories(nano_armor_vision_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    "${CVI_SDK_INCLUDE_DIR}"
)
target_compile_features(nano_armor_vision_core PUBLIC cxx_std_17)
target_compile_options(nano_armor_vision_core PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
)
target_link_libraries(nano_armor_vision_core PRIVATE ${CMAKE_DL_LIBS})

if(NANO_ARMOR_VISION_C906_RVV07)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    message(FATAL_ERROR "NANO_ARMOR_VISION_C906_RVV07=ON requires a riscv64 target")
  endif()
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "NANO_ARMOR_VISION_C906_RVV07=ON requires the GNU C906FDV toolchain")
  endif()
  include(CheckCXXSourceCompiles)
  function(_nav_check_c906_rvv07 result_variable)
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -mcpu=c906fdv")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles([=[
      #include <stdint.h>
      #include <riscv_vector.h>
      #if !defined(__riscv_v) || __riscv_v != 7000
      #error "requires Xuantie RVV 0.7"
      #endif
      int check_c906_rvv07(const uint8_t *source, uint16_t *destination,
                           const uint16_t *lut) {
        const word_type vl = vsetvl_e8m2(8);
        const vuint8m2_t samples = vlse8_v_u8m2(source, 3, vl);
        const vuint16m4_t indexes = vwcvtu_x_x_v_u16m4(samples, vl);
        const vuint16m4_t offsets = vsll_vx_u16m4(indexes, 1, vl);
        const vuint16m4_t converted = vloxei16_v_u16m4(lut, offsets, vl);
        vse16_v_u16m4(destination, converted, vl);
        return 0;
      }
    ]=] _nav_has_c906_rvv07)
    set(${result_variable} "${_nav_has_c906_rvv07}" PARENT_SCOPE)
  endfunction()
  _nav_check_c906_rvv07(NANO_ARMOR_VISION_HAS_C906_RVV07)
  if(NOT NANO_ARMOR_VISION_HAS_C906_RVV07)
    message(FATAL_ERROR
      "NANO_ARMOR_VISION_C906_RVV07=ON requires Xuantie RVV 0.7 (__riscv_v == 7000)")
  endif()
  target_compile_definitions(nano_armor_vision_core PRIVATE NANO_ARMOR_VISION_C906_RVV07=1)
  target_compile_options(nano_armor_vision_core PRIVATE -mcpu=c906fdv)
endif()

set(_nav_install_targets nano_armor_vision_core)

# --- Optional PnP (Eigen3 + OpenCV core/calib3d) ---
if(NANO_ARMOR_VISION_WITH_PNP)
  find_package(Eigen3 3.3 REQUIRED NO_MODULE)
  find_package(OpenCV REQUIRED COMPONENTS core calib3d)

  add_library(nano_armor_vision_pnp STATIC src/armor_pnp.cpp)
  add_library(NanoArmorVision::pnp ALIAS nano_armor_vision_pnp)
  set_target_properties(nano_armor_vision_pnp PROPERTIES EXPORT_NAME pnp POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nano_armor_vision_pnp
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  target_include_directories(nano_armor_vision_pnp SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(nano_armor_vision_pnp
    PUBLIC nano_armor_vision_core Eigen3::Eigen ${OpenCV_LIBS}
  )
  target_compile_features(nano_armor_vision_pnp PUBLIC cxx_std_17)
  target_compile_definitions(nano_armor_vision_pnp PUBLIC NANO_ARMOR_VISION_HAS_PNP=1)
  target_compile_options(nano_armor_vision_pnp PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
  )
  list(APPEND _nav_install_targets nano_armor_vision_pnp)
endif()

# --- Optional Async Worker (Threads + optional PnP) ---
if(NANO_ARMOR_VISION_WITH_WORKER)
  find_package(Threads REQUIRED)

  add_library(nano_armor_vision_worker STATIC src/vision_worker.cpp)
  add_library(NanoArmorVision::worker ALIAS nano_armor_vision_worker)
  set_target_properties(nano_armor_vision_worker PROPERTIES EXPORT_NAME worker POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nano_armor_vision_worker
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  target_link_libraries(nano_armor_vision_worker PUBLIC nano_armor_vision_core Threads::Threads)
  if(NANO_ARMOR_VISION_WITH_PNP)
    target_link_libraries(nano_armor_vision_worker PUBLIC nano_armor_vision_pnp)
  endif()
  target_compile_features(nano_armor_vision_worker PUBLIC cxx_std_17)
  target_compile_definitions(nano_armor_vision_worker PUBLIC NANO_ARMOR_VISION_HAS_WORKER=1)
  if(NANO_ARMOR_VISION_DEFER_TEST_HOOKS)
    target_compile_definitions(nano_armor_vision_worker PUBLIC NANO_ARMOR_VISION_DEFER_TEST_HOOKS=1)
  endif()
  target_compile_options(nano_armor_vision_worker PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
  )
  list(APPEND _nav_install_targets nano_armor_vision_worker)
endif()

# --- Optional JSON config parser (nlohmann_json) ---
if(NANO_ARMOR_VISION_WITH_JSON)
  find_package(nlohmann_json 3.10 REQUIRED)

  add_library(nano_armor_vision_json STATIC src/config_json.cpp)
  add_library(NanoArmorVision::json ALIAS nano_armor_vision_json)
  set_target_properties(nano_armor_vision_json PROPERTIES EXPORT_NAME json POSITION_INDEPENDENT_CODE ON)
  target_include_directories(nano_armor_vision_json
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  target_link_libraries(nano_armor_vision_json PUBLIC nano_armor_vision_core nlohmann_json::nlohmann_json)
  if(NANO_ARMOR_VISION_WITH_PNP)
    target_link_libraries(nano_armor_vision_json PUBLIC nano_armor_vision_pnp)
  endif()
  if(NANO_ARMOR_VISION_WITH_WORKER)
    target_link_libraries(nano_armor_vision_json PUBLIC nano_armor_vision_worker)
  endif()
  target_compile_features(nano_armor_vision_json PUBLIC cxx_std_17)
  target_compile_definitions(nano_armor_vision_json PUBLIC NANO_ARMOR_VISION_HAS_JSON=1)
  target_compile_options(nano_armor_vision_json PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
  )
  list(APPEND _nav_install_targets nano_armor_vision_json)
endif()

# --- Umbrella target ---
add_library(nano_armor_vision INTERFACE)
add_library(NanoArmorVision::nano_armor_vision ALIAS nano_armor_vision)
set_target_properties(nano_armor_vision PROPERTIES EXPORT_NAME nano_armor_vision)
target_link_libraries(nano_armor_vision INTERFACE ${_nav_install_targets})
list(APPEND _nav_install_targets nano_armor_vision)

# --- CLI example ---
if(NANO_ARMOR_VISION_BUILD_EXAMPLES)
  add_executable(nano_armor_detect examples/ppm_detect_cli.cpp)
  target_link_libraries(nano_armor_detect PRIVATE nano_armor_vision)
  target_compile_options(nano_armor_detect PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>
  )
  install(TARGETS nano_armor_detect RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# --- Package install & find_package export ---
install(DIRECTORY include/nano_armor_vision DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS ${_nav_install_targets}
  EXPORT NanoArmorVisionTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(EXPORT NanoArmorVisionTargets
  FILE NanoArmorVisionTargets.cmake
  NAMESPACE NanoArmorVision::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NanoArmorVision
)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NanoArmorVisionConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/NanoArmorVisionConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NanoArmorVision
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/NanoArmorVisionConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/NanoArmorVisionConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/NanoArmorVisionConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NanoArmorVision
)

# --- Host regression tests ---
if(NANO_ARMOR_VISION_BUILD_TESTS)
  enable_testing()
  find_package(Threads REQUIRED)

  add_library(mock_cviruntime SHARED tests/mock_cviruntime.cpp)
  target_include_directories(mock_cviruntime PRIVATE "${CVI_SDK_INCLUDE_DIR}")
  target_link_libraries(mock_cviruntime PRIVATE nano_armor_vision_core Threads::Threads)
  target_compile_options(mock_cviruntime PRIVATE -Wall -Wextra -Wpedantic)

  add_library(mock_cviruntime_incomplete SHARED tests/mock_cviruntime.cpp)
  target_include_directories(mock_cviruntime_incomplete PRIVATE "${CVI_SDK_INCLUDE_DIR}")
  target_compile_definitions(mock_cviruntime_incomplete PRIVATE MOCK_CVIRUNTIME_OMIT_FORWARD=1)
  target_link_libraries(mock_cviruntime_incomplete PRIVATE nano_armor_vision_core Threads::Threads)
  target_compile_options(mock_cviruntime_incomplete PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(test_ppm tests/test_ppm.cpp)
  target_link_libraries(test_ppm PRIVATE nano_armor_vision_core)
  target_compile_options(test_ppm PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
  add_test(NAME ppm COMMAND test_ppm)

  add_executable(test_armor_decode tests/test_armor_decode.cpp)
  target_link_libraries(test_armor_decode PRIVATE nano_armor_vision_core)
  target_compile_options(test_armor_decode PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
  add_test(NAME armor_decode COMMAND test_armor_decode)

  add_executable(test_npu_runtime tests/test_npu_runtime.cpp)
  target_link_libraries(test_npu_runtime PRIVATE nano_armor_vision_core)
  add_dependencies(test_npu_runtime mock_cviruntime mock_cviruntime_incomplete)
  target_compile_definitions(test_npu_runtime PRIVATE
    MOCK_CVIRUNTIME_PATH="$<TARGET_FILE:mock_cviruntime>"
    MOCK_CVIRUNTIME_INCOMPLETE_PATH="$<TARGET_FILE:mock_cviruntime_incomplete>")
  target_compile_options(test_npu_runtime PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
  add_test(NAME npu_runtime COMMAND test_npu_runtime
           "${CMAKE_CURRENT_BINARY_DIR}/npu_runtime_mock_trace.log")

  add_executable(test_armor_detector tests/test_armor_detector.cpp)
  target_link_libraries(test_armor_detector PRIVATE nano_armor_vision_core Threads::Threads)
  add_dependencies(test_armor_detector mock_cviruntime)
  target_compile_definitions(test_armor_detector PRIVATE
    MOCK_CVIRUNTIME_PATH="$<TARGET_FILE:mock_cviruntime>")
  target_compile_options(test_armor_detector PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
  add_test(NAME armor_detector COMMAND test_armor_detector
           "${CMAKE_CURRENT_BINARY_DIR}/armor_detector_mock_trace.log")

  if(NANO_ARMOR_VISION_WITH_PNP)
    add_executable(test_armor_pnp tests/test_armor_pnp.cpp)
    target_link_libraries(test_armor_pnp PRIVATE nano_armor_vision_pnp)
    target_compile_options(test_armor_pnp PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
    add_test(NAME armor_pnp COMMAND test_armor_pnp)
  endif()

  if(NANO_ARMOR_VISION_WITH_WORKER)
    add_executable(test_vision_worker tests/test_vision_worker.cpp)
    target_link_libraries(test_vision_worker PRIVATE nano_armor_vision)
    add_dependencies(test_vision_worker mock_cviruntime)
    target_compile_definitions(test_vision_worker PRIVATE
      MOCK_CVIRUNTIME_PATH="$<TARGET_FILE:mock_cviruntime>")
    target_compile_options(test_vision_worker PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
    add_test(NAME vision_worker COMMAND test_vision_worker)

    if(NANO_ARMOR_VISION_DEFER_TEST_HOOKS)
      add_executable(test_defer_decode tests/test_defer_decode.cpp)
      target_link_libraries(test_defer_decode PRIVATE nano_armor_vision_worker)
      add_dependencies(test_defer_decode mock_cviruntime)
      target_compile_definitions(test_defer_decode PRIVATE
        MOCK_CVIRUNTIME_PATH="$<TARGET_FILE:mock_cviruntime>")
      target_compile_options(test_defer_decode PRIVATE -Wall -Wextra -Wpedantic -UNDEBUG)
      foreach(defer_case
          normal
          last_empty
          invalid_next
          begin_infer_validation_reject
          forward_failure
          file_backed_next
          release_wait_race_locked
          release_wait_race_unlocked_control
          decode_failure
          no_free_slot
          stop
          fatal)
        add_test(NAME defer_${defer_case} COMMAND test_defer_decode ${defer_case})
        set_tests_properties(defer_${defer_case} PROPERTIES TIMEOUT 30)
      endforeach()
    endif()
  endif()

  if(NANO_ARMOR_VISION_BUILD_EXAMPLES)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      add_test(NAME cli_e2e COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli_e2e.py"
        --cli "$<TARGET_FILE:nano_armor_detect>"
        --mock-lib "$<TARGET_FILE:mock_cviruntime>"
        --example-config "${CMAKE_CURRENT_SOURCE_DIR}/examples/calibration.example.json"
        --with-pnp "$<BOOL:${NANO_ARMOR_VISION_WITH_PNP}>"
        --with-json "$<BOOL:${NANO_ARMOR_VISION_WITH_JSON}>")
      set_tests_properties(cli_e2e PROPERTIES TIMEOUT 60)
    endif()
  endif()
endif()
