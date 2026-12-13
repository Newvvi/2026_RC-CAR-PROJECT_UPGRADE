cmake_minimum_required(VERSION 3.20)
project(rc_car_v2 VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(RC_BUILD_TESTS "Build unit/integration tests" ON)
set(RC_WITH_ORT "AUTO" CACHE STRING "ONNX Runtime backend: AUTO | ON | OFF")
set(RC_BUILD_QT "AUTO" CACHE STRING "Qt6 Widgets UI: AUTO | ON | OFF")
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime install dir (contains include/ and lib/)")

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio imgcodecs)

# Sanitizer build for the concurrency tests (ARCHITECTURE_V3 §10): -DRC_SANITIZE=thread | address | undefined
set(RC_SANITIZE "" CACHE STRING "Sanitizer for every target ('' = none)")
if(RC_SANITIZE)
  add_compile_options(-fsanitize=${RC_SANITIZE} -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${RC_SANITIZE})
endif()

# Build id for the telemetry meta.json: git short hash, or -DRC_GIT_HASH=... for a copied (non-git) tree.
set(RC_GIT_HASH "" CACHE STRING "Override the build id (default: git rev-parse --short HEAD)")
set(_rc_build_id "${RC_GIT_HASH}")
if(NOT _rc_build_id)
  find_package(Git QUIET)
  if(GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                    OUTPUT_VARIABLE _rc_build_id OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT _rc_build_id)
    set(_rc_build_id "unknown")
  endif()
endif()

# ---------------------------------------------------------------- ONNX Runtime (optional)
set(RC_HAVE_ORT OFF)
if(NOT RC_WITH_ORT STREQUAL "OFF")
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS ${ONNXRUNTIME_ROOT}/include ${ONNXRUNTIME_ROOT}/include/onnxruntime
    PATHS /usr/include/onnxruntime /usr/local/include/onnxruntime)
  find_library(ORT_LIBRARY onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib PATHS /usr/lib /usr/local/lib)
  if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
    set(RC_HAVE_ORT ON)
    message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")
  elseif(RC_WITH_ORT STREQUAL "ON")
    message(FATAL_ERROR "RC_WITH_ORT=ON but ONNX Runtime not found (set -DONNXRUNTIME_ROOT=...)")
  else()
    message(WARNING "ONNX Runtime not found: AI will report ABSENT. Set -DONNXRUNTIME_ROOT=... to enable.")
  endif()
endif()

# ---------------------------------------------------------------- core library
add_library(rc_core STATIC
  src/core/DeviceHealth.cpp
  src/core/Json.cpp
  src/core/Log.cpp
  src/hal/Bno055.cpp
  src/hal/GpioLine.cpp
  src/hal/I2cDevice.cpp
  src/hal/RobotHat.cpp
  src/gps/Nmea.cpp
  src/gps/GpsService.cpp
  src/devices/CameraService.cpp
  src/devices/DriveService.cpp
  src/devices/FrameHub.cpp
  src/devices/ImuService.cpp
  src/devices/Vehicle.cpp
  src/ai/AiService.cpp
  src/ai/GroundProjector.cpp
  src/ai/PersonDetector.cpp
  src/ai/Preprocess.cpp
  src/app/AppConfig.cpp
  src/app/AppCore.cpp
  # V3
  src/ai/InferenceEngine.cpp
  src/ai/ModelCard.cpp
  src/ai/ModelManager.cpp
  src/ai/RoiPlanner.cpp
  src/app/PfcLoop.cpp
  src/control/AebSupervisor.cpp
  src/control/CommandShaper.cpp
  src/control/GapController.cpp
  src/control/PolicyEngine.cpp
  src/control/PurePursuit.cpp
  src/fusion/EgoEstimator.cpp
  src/fusion/WorldState.cpp
  src/perception/GroundEkf.cpp
  src/perception/KalmanBox.cpp
  src/perception/Tracker.cpp
  src/rt/CpuAffinity.cpp
  src/rt/FramePool.cpp
  src/telemetry/Profiler.cpp
  src/telemetry/SysMonitor.cpp
  src/telemetry/TelemetryWriter.cpp
  src/telemetry/VideoRecorder.cpp
)
set_source_files_properties(src/app/AppCore.cpp PROPERTIES COMPILE_DEFINITIONS RC_GIT_HASH="${_rc_build_id}")
if(RC_HAVE_ORT)
  target_sources(rc_core PRIVATE src/ai/OrtEngine.cpp)
  target_include_directories(rc_core PRIVATE ${ORT_INCLUDE_DIR})
  target_link_libraries(rc_core PUBLIC ${ORT_LIBRARY})
  get_filename_component(ORT_LIB_DIR ${ORT_LIBRARY} DIRECTORY)
  set(CMAKE_BUILD_RPATH ${ORT_LIB_DIR})
  set(CMAKE_INSTALL_RPATH ${ORT_LIB_DIR})
else()
  target_sources(rc_core PRIVATE src/ai/OrtStub.cpp)
endif()
target_include_directories(rc_core PUBLIC src)
target_link_libraries(rc_core PUBLIC Threads::Threads ${OpenCV_LIBS})
target_include_directories(rc_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_compile_options(rc_core PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(rc_core PUBLIC RC_HAVE_ORT=$<BOOL:${RC_HAVE_ORT}>)

# ---------------------------------------------------------------- apps
add_executable(rc_headless apps/headless/main.cpp)
target_link_libraries(rc_headless PRIVATE rc_core)
target_compile_options(rc_headless PRIVATE -Wall -Wextra)

add_executable(rc_bench tools/bench.cpp)
target_link_libraries(rc_bench PRIVATE rc_core)

add_executable(rc_mount_test tools/mount_test.cpp)
target_link_libraries(rc_mount_test PRIVATE rc_core)

# Qt6 UI is Phase 2 (apps/qt). Detected here so the build summary shows whether it can be built.
set(RC_HAVE_QT OFF)
if(NOT RC_BUILD_QT STREQUAL "OFF")
  find_package(Qt6 QUIET COMPONENTS Widgets)
  if(Qt6_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/apps/qt/CMakeLists.txt)
    set(RC_HAVE_QT ON)
    add_subdirectory(apps/qt)
  elseif(RC_BUILD_QT STREQUAL "ON")
    message(FATAL_ERROR "RC_BUILD_QT=ON but Qt6 Widgets not found (sudo apt install qt6-base-dev)")
  endif()
endif()

# ---------------------------------------------------------------- tests
if(RC_BUILD_TESTS)
  enable_testing()
  foreach(t test_json test_nmea test_letterbox test_vehicle test_gps_hotplug test_no_hardware test_mount)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE rc_core)
    target_include_directories(${t} PRIVATE tests)
    target_compile_definitions(${t} PRIVATE RC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 60)
  endforeach()
  target_link_libraries(test_gps_hotplug PRIVATE util)   # openpty

  # V3 (ARCHITECTURE_V3 §10). unit: no hardware; pi: needs ONNX Runtime + a model (exit 77 = SKIP); stress: threads.
  foreach(t test_spsc_ring test_seqlock test_frame_pool test_affinity test_preprocess_fused test_unletterbox_dynamic
            test_model_contract test_tracker test_ground_ekf test_ego_estimator test_controller_safety
            test_policy_modes test_vehicle_autonomy)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE rc_core)
    target_include_directories(${t} PRIVATE tests)
    target_compile_options(${t} PRIVATE -Wall -Wextra)
    target_compile_definitions(${t} PRIVATE RC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME ${t} COMMAND ${t})
    set_tests_properties(${t} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 LABELS unit)
  endforeach()
  set_tests_properties(test_spsc_ring test_seqlock test_frame_pool PROPERTIES LABELS "unit;stress")
  set_tests_properties(test_model_contract PROPERTIES LABELS "unit;pi" TIMEOUT 300)   # loads every configured model
  # Timing-sensitive tests never overlap each other under ctest -j4 on the 4-core Pi.
  set_tests_properties(test_spsc_ring test_seqlock test_frame_pool test_affinity test_model_contract
                       test_controller_safety test_vehicle_autonomy test_vehicle test_mount test_gps_hotplug
                       test_no_hardware PROPERTIES RESOURCE_LOCK rc_timing)
  if(RC_HAVE_ORT)
    target_include_directories(test_model_contract PRIVATE ${ORT_INCLUDE_DIR})
  endif()
endif()

message(STATUS "rc_car_v2: ORT=${RC_HAVE_ORT} Qt=${RC_HAVE_QT} tests=${RC_BUILD_TESTS} build=${_rc_build_id} sanitize='${RC_SANITIZE}'")
