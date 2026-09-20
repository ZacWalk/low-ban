cmake_minimum_required(VERSION 3.21)

project(low-ban LANGUAGES C VERSION 1.1.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Windows builds with MSVC over Media Foundation, Linux with GCC over V4L2 and macOS with Clang over AVFoundation,
# using libdesktop's Win32 or SDL3 backend.
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR "low-ban on Windows requires MSVC; no other toolchain is supported.")
endif()
if(NOT WIN32 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT APPLE)
    message(FATAL_ERROR "low-ban builds on Windows, Linux, and macOS.")
endif()
if(APPLE)
    enable_language(OBJC)
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "low-ban is 64-bit only; configure with an x64 toolchain.")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/dd-c.cmake")

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    foreach(_lang IN ITEMS C CXX)
        if(DEFINED CMAKE_${_lang}_FLAGS_RELWITHDEBINFO)
            string(REGEX REPLACE "(^| )/Ob1( |$)" "\\1/Ob2\\2"
                CMAKE_${_lang}_FLAGS_RELWITHDEBINFO "${CMAKE_${_lang}_FLAGS_RELWITHDEBINFO}")
        endif()
    endforeach()
endif()

option(LOW_BAN_SANITIZE "Build with AddressSanitizer (and fatal UBSan with GCC)" OFF)
if(LOW_BAN_SANITIZE)
    if(MSVC)
        foreach(_lang IN ITEMS C CXX)
            string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_${_lang}_FLAGS_DEBUG "${CMAKE_${_lang}_FLAGS_DEBUG}")
        endforeach()
        set(CMAKE_MSVC_RUNTIME_CHECKS "")
        add_compile_options(/fsanitize=address)
        add_link_options(/INCREMENTAL:NO)
    elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    else()
        add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address)
    endif()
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

set(low_ban_core_sources
    src/baseline.h
    src/capture.c
    src/capture.h
    src/capture_internal.h
    src/codec.h
    src/codec_blocks.c
    src/codec_internal.h
    src/codec_wire.c
    src/engine.c
    src/engine.h
    src/entropy.c
    src/entropy.h
    src/expression_prior.c
    src/face.c
    src/face.h
    src/image.c
    src/image.h
    src/landmarks.c
    src/landmarks.h
    src/mode.c
    src/mode.h
    src/samples.c
    src/samples.h
    src/score.c
    src/score.h
    src/session.c
    src/session.h
    src/warp.c
    src/warp.h
)

# Windows' camera, clips and H.264 are Media Foundation's. Linux's camera is V4L2's and macOS's is AVFoundation's;
# neither ships an H.264 codec low-ban drives, so neither records clips nor runs the baseline. Stills are libdesktop's
# everywhere.
if(WIN32)
    list(APPEND low_ban_core_sources src/baseline_win.c src/capture_win.c)
elseif(APPLE)
    list(APPEND low_ban_core_sources src/baseline_none.c src/capture_macos.m src/clip_posix.c)
    set_source_files_properties(src/capture_macos.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
else()
    list(APPEND low_ban_core_sources src/baseline_none.c src/capture_linux.c src/clip_posix.c)
endif()

add_library(low_ban_core STATIC ${low_ban_core_sources})
dd_c_target(low_ban_core)
target_include_directories(low_ban_core PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
    "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(low_ban_core PUBLIC libdesktop::platform libmug::libmug)
if(NOT MSVC)
    target_link_libraries(low_ban_core PUBLIC m)
endif()
if(WIN32)
    target_compile_definitions(low_ban_core PRIVATE WIN32 _WINDOWS UNICODE _UNICODE)
    target_link_libraries(low_ban_core PRIVATE mf mfplat mfreadwrite mfuuid ole32)
elseif(APPLE)
    target_link_libraries(low_ban_core PUBLIC
        "-framework AVFoundation"
        "-framework CoreMedia"
        "-framework CoreVideo"
        "-framework Foundation"
    )
endif()

libdesktop_add_app(low-ban
    SOURCES
        src/agent.c
        src/app.h
        src/console.c
        src/evaluate.c
        src/main.c
        src/views.c
    ICON        src/app.ico
    DESCRIPTION "low-ban - low bandwidth video experiment"
    OUTPUT_NAME low-ban-64
)
dd_c_target(low-ban)
target_link_libraries(low-ban PRIVATE low_ban_core)
if(WIN32)
    target_compile_definitions(low-ban PRIVATE WIN32 _WINDOWS UNICODE _UNICODE)
endif()

set_target_properties(low-ban PROPERTIES
    DEBUG_POSTFIX d
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/exe"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${PROJECT_SOURCE_DIR}/exe"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${PROJECT_SOURCE_DIR}/exe"
)
if(LOW_BAN_SANITIZE)
    set_target_properties(low-ban PROPERTIES DEBUG_POSTFIX "-asan")
endif()
# macOS ends an app that opens the camera without saying why: the bundle's Info.plist, libdesktop's, gains the reason.
if(APPLE)
    get_target_property(low_ban_plist low-ban MACOSX_BUNDLE_INFO_PLIST)
    if(low_ban_plist AND EXISTS "${low_ban_plist}")
        file(READ "${low_ban_plist}" low_ban_plist_text)
        if(NOT low_ban_plist_text MATCHES "NSCameraUsageDescription")
            string(REPLACE "</dict>"
                "\t<key>NSCameraUsageDescription</key>\n\t<string>low-ban films you to compare how each codec sends your picture.</string>\n</dict>"
                low_ban_plist_text "${low_ban_plist_text}")
        endif()
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/low-ban-Info.plist" CONTENT "${low_ban_plist_text}" @ONLY)
        set_target_properties(low-ban PROPERTIES MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_BINARY_DIR}/low-ban-Info.plist")
    else()
        message(FATAL_ERROR "low-ban: libdesktop made no Info.plist to add the camera's usage description to")
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(low_ban_tests
        tests/app_tests.c
        tests/codec_tests.c
        tests/dd_test.h
        tests/face_tests.c
        tests/image_tests.c
        tests/low_ban_test.c
        tests/low_ban_test.h
        tests/low_ban_tests_main.c
        tests/media_tests.c
        tests/warp_tests.c
    )
    dd_c_target(low_ban_tests)
    target_link_libraries(low_ban_tests PRIVATE low_ban_core)
    target_include_directories(low_ban_tests PRIVATE "${PROJECT_SOURCE_DIR}/src" "${PROJECT_SOURCE_DIR}/tests")
    set_target_properties(low_ban_tests PROPERTIES
        DEBUG_POSTFIX d
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/exe"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${PROJECT_SOURCE_DIR}/exe"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${PROJECT_SOURCE_DIR}/exe"
    )
    if(LOW_BAN_SANITIZE)
        set_target_properties(low_ban_tests PROPERTIES DEBUG_POSTFIX "-asan")
    endif()

    set(low_ban_suites image codec warp media face app)
    foreach(suite IN LISTS low_ban_suites)
        add_test(NAME low_ban-${suite}
            COMMAND low_ban_tests --data "${PROJECT_SOURCE_DIR}/samples" "${suite}.*")
        set_tests_properties(low_ban-${suite} PROPERTIES LABELS "low-ban;headless" TIMEOUT 120)
    endforeach()

    # The vendored dd.h and dd_test.h are dd's own (cmake/dd-h.cmake).
    add_test(NAME dd-h COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -P ${PROJECT_SOURCE_DIR}/cmake/dd-h.cmake)
    set_tests_properties(dd-h PROPERTIES LABELS "low-ban;headless")

    # The application takes its allocator from libdesktop's sys heap; no low-ban C file calls the runtime allocator.
    add_test(NAME alloc-sites COMMAND "${CMAKE_COMMAND}" "-DROOT=${PROJECT_SOURCE_DIR}" "-DDIRS=src;include"
        "-DALLOWED=" -P "${PROJECT_SOURCE_DIR}/cmake/alloc-sites.cmake")
    set_tests_properties(alloc-sites PROPERTIES LABELS "low-ban;headless" TIMEOUT 60
        PASS_REGULAR_EXPRESSION "alloc-sites: [1-9][0-9]* C files checked, none allocates outside the base")

    add_test(NAME low_ban_selftest COMMAND low-ban /test)
    set_tests_properties(low_ban_selftest PROPERTIES
        TIMEOUT 120 LABELS "low-ban;headless" WORKING_DIRECTORY "$<TARGET_FILE_DIR:low-ban>")
    if(APPLE)
        set_tests_properties(low_ban_selftest PROPERTIES
            ENVIRONMENT "SDL_VIDEODRIVER=dummy;SDL_AUDIO_DRIVER=dummy")
    elseif(NOT WIN32)
        # /test opens no window, and SDL's offscreen driver keeps anything that reaches for a display off the screen.
        set_tests_properties(low_ban_selftest PROPERTIES
            ENVIRONMENT "SDL_VIDEODRIVER=offscreen;SDL_AUDIO_DRIVER=dummy")
    endif()

    # The app's agent session (docs/mcp.md and libdesktop's docs/mcp.md), driven as an agent drives it with its window out of sight.
    # A session leaves the camera off until camera_start, so the test films no one.
    libdesktop_add_agent_test(low-ban NAME low_ban_agent LABELS "low-ban;headless")
    find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME low_ban_mcp
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/test_mcp_session.py"
                    "${LIBDESKTOP_CMAKE_DIR}/../tools" "$<TARGET_FILE:low-ban>")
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
            if(APPLE)
                set_tests_properties(low_ban_mcp PROPERTIES ENVIRONMENT
                    "SDL_VIDEODRIVER=dummy;SDL_AUDIO_DRIVER=dummy;XDG_CONFIG_HOME=${home}/config;XDG_DATA_HOME=${home}/data;XDG_CACHE_HOME=${home}/cache")
            else()
                set_tests_properties(low_ban_mcp PROPERTIES ENVIRONMENT
                    "SDL_VIDEODRIVER=offscreen;SDL_AUDIO_DRIVER=dummy;XDG_CONFIG_HOME=${home}/config;XDG_DATA_HOME=${home}/data;XDG_CACHE_HOME=${home}/cache")
            endif()
        endif()
    endif()

    # The application manifest is Windows'.
    if(WIN32)
        add_test(NAME low_ban_manifest COMMAND "${CMAKE_COMMAND}"
            "-DEXE=$<TARGET_FILE:low-ban>" -P "${PROJECT_SOURCE_DIR}/tests/manifest.cmake")
        set_tests_properties(low_ban_manifest PROPERTIES TIMEOUT 30 LABELS "low-ban;headless")
    endif()
endif()
