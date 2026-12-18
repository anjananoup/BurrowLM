cmake_minimum_required(VERSION 3.22)
project(burrowlm_jni LANGUAGES C CXX)

# Build the burrowlm core statically into libburrowlm_jni.so.
set(BRW_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(BRW_BUILD_TOOLS  OFF CACHE BOOL "" FORCE)
set(BRW_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
get_filename_component(BRW_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
add_subdirectory(${BRW_ROOT} burrowlm)

add_library(burrowlm_jni SHARED burrowlm_jni.cpp)
target_link_libraries(burrowlm_jni PRIVATE burrowlm)

if(ANDROID)
    target_link_libraries(burrowlm_jni PRIVATE log android)
    # 16 KB page size support (required for Android 15+ devices on Play).
    target_link_options(burrowlm_jni PRIVATE "-Wl,-z,max-page-size=16384")
else()
    # Desktop JVM build (used for testing the bridge on Linux/macOS/Windows).
    find_package(JNI REQUIRED)
    target_include_directories(burrowlm_jni PRIVATE ${JNI_INCLUDE_DIRS})
endif()

if(NOT APPLE AND NOT WIN32)
    target_link_options(burrowlm_jni PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/jni.map")
endif()
