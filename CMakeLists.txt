cmake_minimum_required(VERSION 3.21)

project(low-ban LANGUAGES CXX VERSION 1.0.0)

# Windows builds with MSVC over Media Foundation, Linux with GCC over V4L2 and libdesktop's SDL3 backend.
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR "low-ban on Windows requires MSVC; no other toolchain is supported.")
endif()
if(NOT WIN32 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT APPLE)
    message(FATAL_ERROR "low-ban builds on Windows, Linux, and macOS.")
endif()
if(APPLE)
    enable_language(OBJCXX)
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "low-ban is 64-bit only; configure with an x64 toolchain.")
endif()

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    foreach(_lang IN ITEMS C CXX)
        if(DEFINED CMAKE_${_lang}_FLAGS_RELWITHDEBINFO)
            string(REGEX REPLACE "(^| )/Ob1( |$)" "\\1/Ob2\\2"
                CMAKE_${_lang}_FLAGS_RELWITHDEBINFO "${CMAKE_${_lang}_FLAGS_RELWITHDEBINFO}")
        endif()
    endforeach()
else()
    # A Debug build checks what MSVC's Debug library checks - an index past the end, a clamp whose bounds have
    # crossed - with libstdc++'s assertions, in libdesktop and libmug as in low-ban.
    add_compile_definitions($<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
endif()

# libdesktop's and libmug's pins are in cmake/dd-dependencies.json. A sibling ../libdesktop or ../libmug checkout is
# built in its place when there is one, so a change there can be tried here before it is committed; CI and a fresh
# clone build the pins. Faces are detection alone: low-ban never recognises anyone, so libmug neither fetches nor
# builds SFace.
set(LIBMUG_RECOGNITION OFF)
option(DD_SIBLINGS "Build a dependency from the sibling checkout its declaration names, where one exists" ON)
include(FetchContent)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dependencies.cmake")
dd_load_dependencies("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dd-dependencies.json")

set(low_ban_sources
    src/capture.cpp
    src/codec.cpp
    src/engine.cpp
    src/entropy.cpp
    src/evaluate.cpp
    src/expression-prior.cpp
    src/face.cpp
    src/image.cpp
    src/landmarks.cpp
    src/main.cpp
    src/selftest.cpp
    src/session.cpp
    src/warp.cpp
)

# Windows' camera, clips and H.264 are Media Foundation's. Linux's camera is V4L2's; it has no H.264 codec, so neither
# the baseline nor clip recording. Stills are libdesktop's on both.
if(WIN32)
    list(APPEND low_ban_sources src/baseline.cpp src/capture-windows.cpp)
elseif(APPLE)
    list(APPEND low_ban_sources src/baseline-linux.cpp src/capture-macos.mm)
    set_source_files_properties(src/capture-macos.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
else()
    list(APPEND low_ban_sources src/baseline-linux.cpp src/capture-linux.cpp)
endif()

libdesktop_add_app(low-ban
    SOURCES     ${low_ban_sources}
    ICON        src/app.ico
    DESCRIPTION "low-ban - low bandwidth video experiment"
    OUTPUT_NAME low-ban-64
)

target_sources(low-ban PRIVATE
    src/baseline.h
    src/capture.h
    src/capture-backend.h
    src/codec.h
    src/engine.h
    src/entropy.h
    src/face.h
    src/image.h
    src/landmarks.h
    src/session.h
    src/warp.h
)

target_compile_features(low-ban PRIVATE cxx_std_23)
target_include_directories(low-ban PRIVATE src)
if(MSVC)
    target_compile_definitions(low-ban PRIVATE WIN32 _WINDOWS NOMINMAX UNICODE _UNICODE)
    target_compile_options(low-ban PRIVATE /W4 /EHsc /MP /permissive-)
else()
    target_compile_options(low-ban PRIVATE -Wall -Wextra)
endif()
target_link_libraries(low-ban PRIVATE libdesktop::ui libmug::libmug)
if(APPLE)
    target_link_libraries(low-ban PRIVATE
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework Foundation"
    )
endif()

set_target_properties(low-ban PROPERTIES
    DEBUG_POSTFIX d
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/exe"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_SOURCE_DIR}/exe"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/exe"
)

include(CTest)
if(BUILD_TESTING)
    add_executable(low_ban_tests tests/smoke.cpp)
    target_compile_features(low_ban_tests PRIVATE cxx_std_23)
    if(MSVC)
        target_compile_options(low_ban_tests PRIVATE /W4)
    else()
        target_compile_options(low_ban_tests PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME low_ban_unit COMMAND low_ban_tests)
    set_tests_properties(low_ban_unit PROPERTIES TIMEOUT 30 LABELS "low-ban;headless")

    add_test(NAME low_ban_selftest COMMAND low-ban /test)
    set_tests_properties(low_ban_selftest PROPERTIES
        TIMEOUT 120 LABELS "low-ban;headless" WORKING_DIRECTORY "$<TARGET_FILE_DIR:low-ban>")
    if(NOT WIN32)
        # /test opens no window, and SDL's offscreen driver keeps anything that reaches for a display off the screen.
        set_tests_properties(low_ban_selftest PROPERTIES ENVIRONMENT "SDL_VIDEODRIVER=offscreen")
    endif()

    # The app's agent session (docs/mcp.md and libdesktop's docs/mcp.md), driven as an agent drives it with its window out of sight.
    # A session leaves the camera off until camera_start, so the test films no one.
    libdesktop_add_agent_test(low-ban NAME low_ban_agent LABELS "low-ban;headless")
    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME low_ban_mcp
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/tests/test_mcp_session.py"
                    "${libdesktop_SOURCE_DIR}/tools" "$<TARGET_FILE:low-ban>")
        set_tests_properties(low_ban_mcp PROPERTIES LABELS "low-ban;headless" TIMEOUT 120)
    endif()
    if(NOT WIN32)
        # Folders of its own keep the settings a session saves from the user's.
        set(home "${CMAKE_CURRENT_BINARY_DIR}/agent-home")
        file(MAKE_DIRECTORY "${home}/config" "${home}/data" "${home}/cache")
        if(TEST low_ban_agent)
            set_property(TEST low_ban_agent APPEND PROPERTY ENVIRONMENT
                "XDG_CONFIG_HOME=${home}/config;XDG_DATA_HOME=${home}/data;XDG_CACHE_HOME=${home}/cache")
        endif()
        if(TEST low_ban_mcp)
            set_tests_properties(low_ban_mcp PROPERTIES ENVIRONMENT
                "SDL_VIDEODRIVER=offscreen;XDG_CONFIG_HOME=${home}/config;XDG_DATA_HOME=${home}/data;XDG_CACHE_HOME=${home}/cache")
        endif()
    endif()

    # The application manifest is Windows'.
    if(WIN32)
        add_test(NAME low_ban_manifest COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:low-ban>" -P "${PROJECT_SOURCE_DIR}/tests/manifest.cmake")
        set_tests_properties(low_ban_manifest PROPERTIES TIMEOUT 30 LABELS "low-ban;headless")
    endif()
endif()
