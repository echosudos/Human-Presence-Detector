cmake_minimum_required(VERSION 3.20.0)
option(PRESENCE_BENCHMARK "Accept labeled test frames over UART at boot" OFF)
if(PRESENCE_BENCHMARK)
  list(APPEND EXTRA_CONF_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../benchmark/benchmark.conf")
endif()

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(human_presence)

if(NOT CONFIG_BOARD_MAX78000FTHR OR NOT CONFIG_CPU_CORTEX_M4)
  message(FATAL_ERROR "Build for max78000fthr/max78000/m4")
endif()

# CFS installs its MSDK next to the Zephyr workspace.
get_filename_component(default_msdk "${ZEPHYR_BASE}/../../MAX" ABSOLUTE)
set(MSDK_DIR "${default_msdk}" CACHE PATH "CodeFusion MAX SDK")
set(libraries "${MSDK_DIR}/Libraries")
set(drivers "${libraries}/MiscDrivers")
set(camera "${drivers}/Camera")
# A separately exported model can be built without overwriting the default.
get_filename_component(firmware_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(PRESENCE_MODEL_DIR "${firmware_root}" CACHE PATH "Directory containing the generated detector")
foreach(file cnn.c cnn.h weights.h sampledata.h model/presence_output.h)
  if(NOT EXISTS "${PRESENCE_MODEL_DIR}/${file}")
    message(FATAL_ERROR "Incomplete presence model: missing ${PRESENCE_MODEL_DIR}/${file}")
  endif()
endforeach()
target_include_directories(app PRIVATE ${PRESENCE_MODEL_DIR} .. ${camera}
  ${libraries}/Boards/MAX78000/FTHR_RevA/Include
  ${drivers}/Display ${drivers}/Display/fonts ${drivers}/Touchscreen ${drivers}/PushButton ${drivers}/LED)
target_compile_definitions(app PRIVATE CAMERA_OV7692)
target_sources(app PRIVATE ../main.c platform.c ../cnn_runtime.c
  ${camera}/camera.c ${camera}/sccb.c ${camera}/ov7692.c)
if(PRESENCE_BENCHMARK)
  target_sources(app PRIVATE ../benchmark/replay.c)
  target_compile_definitions(app PRIVATE PRESENCE_BENCHMARK)
endif()

# Only the ADI sources need these board hooks. Zephyr owns SysTick and the NVIC.
set_source_files_properties(${camera}/camera.c ../cnn_runtime.c PROPERTIES
  COMPILE_DEFINITIONS "MXC_NVIC_SetVector=presence_connect_irq")
# The SCCB/sensor drivers and the HAL's I2C recovery routine call MXC_Delay.
# Route every blocking delay through Zephyr so it cannot reprogram SysTick.
target_link_options(app PUBLIC -Wl,--wrap=MXC_Delay)
