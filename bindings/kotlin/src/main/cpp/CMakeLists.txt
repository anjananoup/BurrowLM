cmake_minimum_required(VERSION 3.22)
project(odl_jni LANGUAGES C CXX)

# Build the odl core statically into libodl_jni.so.
set(ODL_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ODL_BUILD_TOOLS  OFF CACHE BOOL "" FORCE)
set(ODL_BUILD_TESTS  OFF CACHE BOOL "" FORCE)
get_filename_component(ODL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
add_subdirectory(${ODL_ROOT} odl)

add_library(odl_jni SHARED odl_jni.cpp)
target_link_libraries(odl_jni PRIVATE odl)

if(ANDROID)
    target_link_libraries(odl_jni PRIVATE log android)
    # 16 KB page size support (required for Android 15+ devices on Play).
    target_link_options(odl_jni PRIVATE "-Wl,-z,max-page-size=16384")
else()
    # Desktop JVM build (used for testing the bridge on Linux/macOS/Windows).
    find_package(JNI REQUIRED)
    target_include_directories(odl_jni PRIVATE ${JNI_INCLUDE_DIRS})
endif()

if(NOT APPLE AND NOT WIN32)
    target_link_options(odl_jni PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/jni.map")
endif()
