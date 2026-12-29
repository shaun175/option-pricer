cmake_minimum_required(VERSION 3.20)
# Give a platform error before looking for a Unix compiler or Make.
if(SKBUILD AND NOT CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "option-pricer requires x86-64 Linux with glibc")
endif()
project(option_pricer LANGUAGES CXX)

if(NOT SKBUILD)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG 2b60af89e23d28eefc081bc930831ee9d45ea58b # v3.8.1
    )
    FetchContent_MakeAvailable(Catch2)

    option(PRICER_WARNINGS_AS_ERRORS "Treat project warnings as errors" OFF)
    if(PRICER_WARNINGS_AS_ERRORS)
        # Catch2 already has its own flags. Exclude its headers from our warnings too.
        set_property(TARGET Catch2 PROPERTY SYSTEM ON)
        add_compile_options(-Werror)
    endif()
else()
    # libmvec's four-double ABI is specific to this target.
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles("
        #include <features.h>
        #if !defined(__linux__) || !defined(__x86_64__) || !defined(__GLIBC__)
        #error unsupported platform
        #endif
        static_assert(sizeof(void*) == 8);
        int main() {}" PRICER_SUPPORTED_PLATFORM)
    if(NOT PRICER_SUPPORTED_PLATFORM)
        message(FATAL_ERROR "option-pricer requires x86-64 Linux with glibc")
    endif()
    find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 3.1.0 EXACT CONFIG REQUIRED)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wall -Wextra -Wpedantic "$<$<CONFIG:Debug>:-O0>")
# Some compilers default to x86-64-v3, which allows AVX2 and FMA everywhere. FMA
# rounds differently, so fix the baseline. simd.cpp adds its own flags below.
add_compile_options(-march=x86-64)

find_package(Threads REQUIRED)
add_library(pricer cpp/src/formulas.cpp cpp/src/simulation.cpp)
target_link_libraries(pricer PUBLIC Threads::Threads)
target_include_directories(pricer PUBLIC cpp/include)

# Only this translation unit may emit AVX2 instructions.
set_source_files_properties(cpp/src/simd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
target_sources(pricer PRIVATE cpp/src/simd.cpp)
target_link_libraries(pricer PRIVATE mvec)

if(SKBUILD)
    # Keep simd.cpp a separate machine-code object even in Release builds.
    pybind11_add_module(_core NO_EXTRAS python/bindings.cpp)
    set_target_properties(pricer _core PROPERTIES
        POSITION_INDEPENDENT_CODE ON INTERPROCEDURAL_OPTIMIZATION OFF)
    target_compile_options(pricer PRIVATE -fno-lto)
    target_compile_options(_core PRIVATE -fno-lto)
    target_link_libraries(_core PRIVATE pricer)
    install(TARGETS _core LIBRARY DESTINATION option_pricer)
    return()
endif()

add_executable(option_pricer cpp/src/main.cpp)
target_link_libraries(option_pricer PRIVATE pricer)

enable_testing()
add_executable(test_formulas cpp/tests/test_formulas.cpp)
target_link_libraries(test_formulas PRIVATE pricer Catch2::Catch2WithMain)
add_executable(test_simulation cpp/tests/test_simulation.cpp)
target_link_libraries(test_simulation PRIVATE pricer Catch2::Catch2WithMain)

add_test(NAME formulas_and_inputs COMMAND test_formulas)
add_test(NAME simulation COMMAND test_simulation)
add_test(NAME zero_payoff_warning COMMAND option_pricer --paths 2 --sigma 0 --strike 1000000)
set_tests_properties(zero_payoff_warning PROPERTIES
    PASS_REGULAR_EXPRESSION "All payoffs are zero. The error estimate is unreliable")

add_test(NAME control_zero_payoff_warning COMMAND option_pricer --method control
    --paths 2 --seed 7 --dates 4 --strike 120)
set_tests_properties(control_zero_payoff_warning PROPERTIES
    PASS_REGULAR_EXPRESSION "All payoffs are zero. The error estimate is unreliable")
add_test(NAME control_counts COMMAND option_pricer --method control
    --paths 100 --pilot-paths 501 --dates 3)
set_tests_properties(control_counts PROPERTIES
    PASS_REGULAR_EXPRESSION "Paths: 100[\r\n]+Pilot paths: 501[\r\n]+b: [1-9]")
add_test(NAME plain_rejects_pilot COMMAND option_pricer --method plain --pilot-paths 100)
set_tests_properties(plain_rejects_pilot PROPERTIES WILL_FAIL TRUE)

add_executable(test_threaded cpp/tests/test_threaded.cpp)
target_link_libraries(test_threaded PRIVATE pricer Catch2::Catch2WithMain)
add_test(NAME threaded COMMAND test_threaded)
add_test(NAME threaded_counts COMMAND option_pricer --method threaded
    --threads 8 --paths 1025 --pilot-paths 501 --dates 3)
set_tests_properties(threaded_counts PROPERTIES
    PASS_REGULAR_EXPRESSION "Paths: 1025[\r\n]+Pilot paths: 501[\r\n]+b: [1-9].*Threads: 8")
add_test(NAME missing_threads COMMAND option_pricer --method threaded)
add_test(NAME zero_threads COMMAND option_pricer --method threaded --threads 0)
add_test(NAME control_rejects_threads COMMAND option_pricer --method control --threads 2)
add_test(NAME plain_rejects_threads COMMAND option_pricer --threads 2)
set_tests_properties(missing_threads zero_threads control_rejects_threads plain_rejects_threads
    PROPERTIES WILL_FAIL TRUE)

# The probes exercise the same kernels without exposing them in the pricing binary.
add_library(simd_probes OBJECT cpp/src/simd.cpp)
target_compile_definitions(simd_probes PRIVATE PRICER_SIMD_PROBES)

add_executable(profile_simd cpp/src/profile_simd.cpp)
target_link_libraries(profile_simd PRIVATE simd_probes pricer)

add_executable(test_simd cpp/tests/test_simd.cpp cpp/tests/test_normals.cpp)
target_link_libraries(test_simd PRIVATE simd_probes pricer Catch2::Catch2WithMain)
add_test(NAME simd COMMAND test_simd)
add_test(NAME simd_counts COMMAND option_pricer --method simd
    --threads 8 --paths 1025 --pilot-paths 501 --dates 3)
set_tests_properties(simd_counts PROPERTIES
    PASS_REGULAR_EXPRESSION "Paths: 1025[\r\n]+Pilot paths: 501[\r\n]+b: [1-9].*Threads: 8")
add_test(NAME simd_missing_threads COMMAND option_pricer --method simd)
set_tests_properties(simd_missing_threads PROPERTIES WILL_FAIL TRUE)
