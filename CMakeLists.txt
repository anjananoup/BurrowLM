cmake_minimum_required(VERSION 3.21)
project(odl VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ODL_BUILD_SHARED "Build libodl as a shared library (needed by Swift/Kotlin/C# bindings)" ON)
option(ODL_BUILD_TOOLS  "Build the odl command-line tool" ON)
option(ODL_BUILD_TESTS  "Build tests" ON)
set(ODL_LLAMA_TAG "v1.2.0" CACHE STRING "llama.cpp git tag to build against")
# To use a local llama.cpp checkout instead of downloading:
#   -DFETCHCONTENT_SOURCE_DIR_LLAMA=/path/to/llama.cpp

include(FetchContent)

# ---- llama.cpp (static, linked into libodl) ---------------------------------
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP       OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS    OFF CACHE BOOL "" FORCE)
# GPU backends are chosen per platform by the build scripts, e.g.
#   -DGGML_METAL=ON (Apple, default on), -DGGML_VULKAN=ON, -DGGML_CUDA=ON

FetchContent_Declare(llama
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG        ${ODL_LLAMA_TAG}
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(llama)

# ---- Monocypher (encryption) ------------------------------------------------
FetchContent_Declare(monocypher
    GIT_REPOSITORY https://github.com/LoupVaillant/Monocypher.git
    GIT_TAG        4.0.3
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  _no_cmake_)
FetchContent_MakeAvailable(monocypher)
add_library(odl_monocypher STATIC ${monocypher_SOURCE_DIR}/src/monocypher.c)
target_include_directories(odl_monocypher PUBLIC ${monocypher_SOURCE_DIR}/src)

# ---- libodl -------------------------------------------------------------------
set(ODL_SOURCES
    src/odl.cpp
    src/crypto.cpp
    src/device.cpp
    src/grammar.cpp
    src/rag.cpp)

# Object library so tests can reach internal symbols hidden in the shared lib.
add_library(odl_obj OBJECT ${ODL_SOURCES})
target_include_directories(odl_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(odl_obj PRIVATE ODL_BUILD ODL_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(odl_obj PUBLIC llama ggml odl_monocypher)
set_target_properties(odl_obj PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

if(ODL_BUILD_SHARED)
    add_library(odl SHARED $<TARGET_OBJECTS:odl_obj>)
    target_compile_definitions(odl INTERFACE ODL_SHARED)
else()
    add_library(odl STATIC $<TARGET_OBJECTS:odl_obj>)
endif()

target_include_directories(odl PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(odl PRIVATE llama ggml odl_monocypher)
set_target_properties(odl PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR})

# Export only the odl_* C API from the shared library.
if(ODL_BUILD_SHARED)
    if(APPLE)
        target_link_options(odl PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/cmake/odl.exported")
    elseif(NOT WIN32)
        target_link_options(odl PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/odl.map")
    endif()
endif()

if(WIN32)
    # Keep <windows.h> from defining min/max macros (they break std::min/std::max).
    target_compile_definitions(odl_obj PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(odl_obj PUBLIC bcrypt)
    target_link_libraries(odl PRIVATE bcrypt) # odl takes odl_obj's objects, not its link deps
elseif(ANDROID)
    target_link_libraries(odl_obj PUBLIC log)
    target_link_libraries(odl PRIVATE log)
endif()

install(TARGETS odl LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES include/odl/odl.h DESTINATION include/odl)

# ---- tools / tests ---------------------------------------------------------------
if(ODL_BUILD_TOOLS AND NOT IOS AND NOT ANDROID)
    add_executable(odl-cli tools/odl_cli.cpp)
    target_link_libraries(odl-cli PRIVATE odl)
endif()

if(ODL_BUILD_TESTS AND NOT IOS AND NOT ANDROID)
    enable_testing()
    add_executable(odl-tests tests/test_odl.cpp)
    target_include_directories(odl-tests PRIVATE src)
    target_link_libraries(odl-tests PRIVATE odl_obj)
    add_test(NAME odl-tests COMMAND odl-tests)
endif()
