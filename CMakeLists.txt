cmake_minimum_required(VERSION 3.25)
project(ayano VERSION 0.11.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The C++ runtime goes inside the executable: it starts on PCs without Visual C++ installed.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

option(AYANO_NATIVE "Usar AVX2 + BMI2/PEXT (CPUs modernas)" ON)
option(AYANO_PEXT "Usar PEXT para las piezas deslizantes (lento en AMD Zen 1 y 2)" ON)
option(AYANO_TUNE "Exponer los parametros de busqueda como opciones UCI" OFF)
set(AYANO_PGO "OFF" CACHE STRING "Optimizacion guiada por perfil: OFF, GENERATE o USE")
set(AYANO_HIDDEN 1024 CACHE STRING "Neuronas de la capa oculta; la red integrada exige 1024")

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()

add_library(ayano_flags INTERFACE)
target_include_directories(ayano_flags INTERFACE src)

if(MSVC)
  target_compile_options(ayano_flags INTERFACE
    /W4 /permissive- /utf-8 /EHsc /Zc:__cplusplus /wd4324
    $<$<CONFIG:Release>:/O2 /Oi /Ot /Gy /DNDEBUG>)
  if(AYANO_NATIVE)
    target_compile_options(ayano_flags INTERFACE /arch:AVX2)
  endif()
else()
  # No implicit FMA: that way the network's deep head gives the same number on every CPU.
  target_compile_options(ayano_flags INTERFACE -Wall -Wextra -Wpedantic -ffp-contract=off
    $<$<CONFIG:Release>:-O3 -DNDEBUG>)
  if(AYANO_NATIVE)
    target_compile_options(ayano_flags INTERFACE -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt)
  endif()
endif()

if(AYANO_NATIVE AND AYANO_PEXT)
  target_compile_definitions(ayano_flags INTERFACE AYANO_USE_PEXT)
endif()

if(AYANO_TUNE)
  target_compile_definitions(ayano_flags INTERFACE AYANO_TUNE)
endif()

target_compile_definitions(ayano_flags INTERFACE AYANO_HIDDEN=${AYANO_HIDDEN})

# The recursive search keeps a move list per node: with MAX_PLY levels it exceeds the 1 MB stack
# that Windows gives each thread by default.
if(MSVC)
  target_link_options(ayano_flags INTERFACE /STACK:16777216)
endif()

find_package(Threads REQUIRED)

# --- Engine library (shared by the executable, the tests and the tools)
file(GLOB_RECURSE AYANO_SOURCES CONFIGURE_DEPENDS src/*.cpp)
list(REMOVE_ITEM AYANO_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)
add_library(ayano_lib STATIC ${AYANO_SOURCES})
target_link_libraries(ayano_lib PUBLIC ayano_flags Threads::Threads)

# --- NNUE network embedded in the executable. It would not fit another layer size, so that build
# embeds none and the network is loaded with EvalFile.
set(AYANO_NET ${CMAKE_CURRENT_SOURCE_DIR}/nets/default.nnue)
if(EXISTS ${AYANO_NET} AND AYANO_HIDDEN EQUAL 1024)
  add_executable(embed_net tools/embed_net.cpp)
  set(AYANO_NET_CPP ${CMAKE_CURRENT_BINARY_DIR}/embedded_net.cpp)
  add_custom_command(
    OUTPUT ${AYANO_NET_CPP}
    COMMAND embed_net ${AYANO_NET} ${AYANO_NET_CPP}
    DEPENDS embed_net ${AYANO_NET}
    COMMENT "Integrando la red NNUE")
  target_sources(ayano_lib PRIVATE ${AYANO_NET_CPP})
  target_compile_definitions(ayano_lib PRIVATE AYANO_HAS_EMBEDDED_NET)
else()
  message(WARNING "Sin red integrada: el motor usara la evaluacion clasica salvo que se "
                  "cargue una con EvalFile (AYANO_HIDDEN=${AYANO_HIDDEN}).")
endif()

# --- UCI engine
add_executable(ayano src/main.cpp)
target_link_libraries(ayano PRIVATE ayano_lib)
if(MSVC AND AYANO_PGO STREQUAL "GENERATE")
  target_link_options(ayano PRIVATE /GENPROFILE:PGD=${CMAKE_BINARY_DIR}/ayano.pgd)
elseif(MSVC AND AYANO_PGO STREQUAL "USE")
  target_link_options(ayano PRIVATE /USEPROFILE:PGD=${CMAKE_BINARY_DIR}/ayano.pgd)
endif()

# --- Tests
enable_testing()
file(GLOB AYANO_TESTS CONFIGURE_DEPENDS tests/*.cpp)
add_executable(ayano_tests ${AYANO_TESTS})
target_include_directories(ayano_tests PRIVATE tests)
target_link_libraries(ayano_tests PRIVATE ayano_lib)
add_test(NAME unit COMMAND ayano_tests)

# --- Tools (matches, data generation, training)
file(GLOB AYANO_TOOLS CONFIGURE_DEPENDS tools/*.cpp)
list(REMOVE_ITEM AYANO_TOOLS ${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_net.cpp)
foreach(tool_src ${AYANO_TOOLS})
  get_filename_component(tool_name ${tool_src} NAME_WE)
  add_executable(${tool_name} ${tool_src})
  target_link_libraries(${tool_name} PRIVATE ayano_lib)
endforeach()
