cmake_minimum_required(VERSION 3.21)
project(burrowlm VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BRW_BUILD_SHARED "Build libburrowlm as a shared library (needed by Swift/Kotlin/C# bindings)" ON)
option(BRW_BUILD_TOOLS  "Build the burrowlm command-line tool" ON)
option(BRW_BUILD_TESTS  "Build tests" ON)
set(BRW_LLAMA_TAG "v1.2.0" CACHE STRING "llama.cpp git tag to build against")
# To use a local llama.cpp checkout instead of downloading:
#   -DFETCHCONTENT_SOURCE_DIR_LLAMA=/path/to/llama.cpp

include(FetchContent)

# ---- llama.cpp (static, linked into libburrowlm) ---------------------------------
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
    GIT_TAG        ${BRW_LLAMA_TAG}
    GIT_SHALLOW    TRUE)
FetchContent_MakeAvailable(llama)

# ---- Monocypher (encryption) ------------------------------------------------
FetchContent_Declare(monocypher
    GIT_REPOSITORY https://github.com/LoupVaillant/Monocypher.git
    GIT_TAG        4.0.3
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  _no_cmake_)
FetchContent_MakeAvailable(monocypher)
add_library(burrowlm_monocypher STATIC ${monocypher_SOURCE_DIR}/src/monocypher.c)
target_include_directories(burrowlm_monocypher PUBLIC ${monocypher_SOURCE_DIR}/src)

# ---- libburrowlm -------------------------------------------------------------------
set(BRW_SOURCES
    src/burrowlm.cpp
    src/crypto.cpp
    src/device.cpp
    src/grammar.cpp
    src/rag.cpp)

# Object library so tests can reach internal symbols hidden in the shared lib.
add_library(burrowlm_obj OBJECT ${BRW_SOURCES})
target_include_directories(burrowlm_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(burrowlm_obj PRIVATE BRW_BUILD BRW_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(burrowlm_obj PUBLIC llama ggml burrowlm_monocypher)
set_target_properties(burrowlm_obj PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

if(BRW_BUILD_SHARED)
    add_library(burrowlm SHARED $<TARGET_OBJECTS:burrowlm_obj>)
    target_compile_definitions(burrowlm INTERFACE BRW_SHARED)
else()
    add_library(burrowlm STATIC $<TARGET_OBJECTS:burrowlm_obj>)
endif()

target_include_directories(burrowlm PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(burrowlm PRIVATE llama ggml burrowlm_monocypher)
set_target_properties(burrowlm PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR})

# Export only the brw_* C API from the shared library.
if(BRW_BUILD_SHARED)
    if(APPLE)
        target_link_options(burrowlm PRIVATE "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/cmake/burrowlm.exported")
    elseif(NOT WIN32)
        target_link_options(burrowlm PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/burrowlm.map")
    endif()
endif()

if(WIN32)
    # Keep <windows.h> from defining min/max macros (they break std::min/std::max).
    target_compile_definitions(burrowlm_obj PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(burrowlm_obj PUBLIC bcrypt)
    target_link_libraries(burrowlm PRIVATE bcrypt) # burrowlm takes burrowlm_obj's objects, not its link deps
elseif(ANDROID)
    target_link_libraries(burrowlm_obj PUBLIC log)
    target_link_libraries(burrowlm PRIVATE log)
endif()

install(TARGETS burrowlm LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
install(FILES include/burrowlm/burrowlm.h DESTINATION include/burrowlm)

# ---- tools / tests ---------------------------------------------------------------
if(BRW_BUILD_TOOLS AND NOT IOS AND NOT ANDROID)
    add_executable(burrowlm-cli tools/burrowlm_cli.cpp)
    target_link_libraries(burrowlm-cli PRIVATE burrowlm)
endif()

if(BRW_BUILD_TESTS AND NOT IOS AND NOT ANDROID)
    enable_testing()
    add_executable(burrowlm-tests tests/test_burrowlm.cpp)
    target_include_directories(burrowlm-tests PRIVATE src)
    target_link_libraries(burrowlm-tests PRIVATE burrowlm_obj)
    add_test(NAME burrowlm-tests COMMAND burrowlm-tests)
endif()
