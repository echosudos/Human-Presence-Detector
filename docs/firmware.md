# Reading the detector firmware

Start with [main.c](../main.c). Read `main()` first, then follow each function it calls. Camera input, the CNN and the LED all run locally on the board. The PC is the serial terminal.

## Boot and one frame

| Step | Code | What happens |
| --- | --- | --- |
| Prepare the board | `platform_init()` | Zephyr installs CNN and camera interrupt handlers. The application enables the camera DMA clock and configures the green LED off. The startup delay gives the serial terminal time to connect. |
| Load the accelerator | `start_accelerator()` | P2.5 enables the CNN boost supply. The program enables the accelerator clock, initializes the CNN, loads integer weights and biases, and programs the layer registers once. |
| Check those registers and weights | `check_reference_frame()` | The firmware copies one known image into CNN input SRAM at `0x50400000`, runs it, and compares **all 108 signed cells for v3** against a saved result. This exercises the accelerator independently of the camera. |
| Start the camera | `start_camera()` | The PMIC enables the camera supply. The OV7692 uses a 10 MHz input clock. The driver reserves a DMA channel and a 13,824-byte buffer for 96 × 72 pixels at two bytes each. |
| Capture | `load_camera_frame()` | Start one capture. Wait for both camera frame-end and the final DMA write. Verify the buffer length and dimensions before reading it. |
| Prepare input | `camera_pixel()` in [presence.h](../presence.h) | Read the high RGB565 byte first. Expand the 5 red, 6 green and 5 blue bits into bytes by zero-filling. Flip each channel’s high bit to center it at zero. Store one packed, signed RGB word per pixel in CNN SRAM. Training reproduces these operations. |
| Infer | `infer()` | Start the accelerator, wait up to one second, and unload its output. Two 16-bit storage slots fit in each aligned 32-bit word. Each slot contains an 8-bit score, which `signed_cell()` converts to −128 through 127. |
| Act | `peak_heatmap_score()` and `main()` | Scan the 12 × 9 grid. If its largest value reaches the threshold, set `present` true. That single boolean drives both UART and the green LED. Sleep for `FRAME_PAUSE_MS` before the next capture. Total frame time also includes capture and inference. |

The detector reports whether the current frame contains a person. Two high cells still produce one presence decision. There is no averaging across frames. The LED can change on consecutive frames if the peak moves around the threshold.

## What Zephyr does

[platform.h](../platform.h) is the small interface between the detector and the runtime. [zephyr/platform.c](../zephyr/platform.c) implements it. The main thread owns each frame and runs one inference at a time. A camera interrupt invokes the vendor camera handler, then gives a semaphore when the image is complete. A CNN interrupt acknowledges the accelerator and gives its own semaphore. Each semaphore remembers one completion, including an interrupt that arrives before the main thread reaches its wait. DMA completion is checked separately because the final memory write can follow the camera interrupt.

The same file implements `Camera_Power()`. It requests 2.8 V from LDO2 on the MAX20303 over I²C1 and checks the PMIC response. Short delays for the sensor control bus use a busy wait. Longer delays let Zephyr schedule other work. Zephyr owns the system timer and interrupt table.

The green LED uses **P2.1, active low**. Setting the pin low lights it. Setting it high extinguishes it. [cnn_runtime.c](../cnn_runtime.c) suppresses the generated inference timing pulses in both builds so the LED keeps displaying the last live decision even while another frame is processing. The self-test never sets presence. An application error turns the LED off and prints the failed stage every two seconds.

## File map

| Files | Purpose and edit point |
| --- | --- |
| [main.c](../main.c), [presence.h](../presence.h) | Shared application, camera packing, signed heatmap decoding. Change the report wording or frame pause in the main loop. Input dimensions and channel packing must agree with training and synthesis. |
| [model/presence_output.h](../model/presence_output.h), [sampledata.h](../sampledata.h) | Operating threshold, expected signed cells, and known input. You can tune the threshold alone. The sample and its expected cells belong to the model that produced them. |
| [cnn_runtime.c](../cnn_runtime.c), [cnn.h](../cnn.h), [cnn.c](../cnn.c), [weights.h](../weights.h) | Runtime adapter, generated interface/resource report, generated register program, and packed model parameters. In `cnn.c`, follow `cnn_enable`, `cnn_load_weights`, `cnn_load_bias`, `cnn_configure`, `cnn_start`, `CNN_ISR`, and `cnn_unload`. Make network changes in the trainer and hardware layout, then regenerate these files together. |
| [model/efficientnet.yaml](../model/efficientnet.yaml), [model/synthesize.py](../model/synthesize.py) | Ordered accelerator layers, processor masks, feature memory offsets, residual path and bias placement. The exporter adjusts width-dependent masks, prepares a test input, calls CodeFusion, compares the resulting cells, and packages the generated sources. |
| [zephyr/app.overlay](../zephyr/app.overlay), [prj.conf](../zephyr/prj.conf), [CMakeLists.txt](../zephyr/CMakeLists.txt) | Devicetree selects I²C1 and gives the ADI camera driver ownership of DMA. Kernel configuration sets stack and camera allocation space. CMake selects one model directory and compiles the ADI OV7692, camera and SCCB drivers. |
| [zephyr/cfs-env.sh](../zephyr/cfs-env.sh) | Shell setup for the installed West, SDK, compiler and OpenOCD. |
| [platform_msdk.c](../platform_msdk.c), [project.mk](../project.mk), [Makefile](../Makefile), [cfs-project.json](../cfs-project.json) | Bare-metal alternative. It uses the Cortex-M4 cycle counter to bound waits, the MSDK LED API, and the CodeFusion CLI build profile. |
| `TFT/`, `Resources/`, `tft_utils.*`, `post_process.*`, `example_config.h` | Assets and helpers inherited from the starter project. The active source lists in CMake and project.mk leave these outside the detector. Test heatmap images are generated on the PC. |
| `.vscode/`, `.settings/`, `.project`, `.cproject`, `human-presence.launch` | Editor and debugger configuration from the board project. `build/` contains local generated artifacts. |

## Diagnosing what you see

| Symptom or UART stage | What to check |
| --- | --- |
| Blank terminal | Select the DAPLink tty at 115200 with `tio -l`, close another serial monitor if it owns the port, and press RESET. A Zephyr boot banner identifies the RTOS build. |
| `CNN self-test cell (n)` or `CNN timeout` | The known frame failed before camera capture. Check that the selected directory contains one matching model bundle. Verify its generated test maps, clock/boost and CNN interrupt wiring. Changing the presence threshold cannot affect this test. |
| `camera power`, `OV7692 init` or `OV7692 setup` | Check the Feather target, camera supply and I²C1 configuration. The sensor driver configures the sensor over its separate SCCB control bus. |
| `DMA init`, `DMA channel`, `capture start`, `camera frame timeout` or `camera frame size` | Check DMA ownership, the PCIF interrupt, the RGB565 format and the configured dimensions. The live loop waits up to two seconds for a complete frame. |
| Valid frame decisions but misses or false triggers | Compare the printed signed peak with the threshold and with an empty view. Check that the actual lens faces the subject. Review the PC gallery at the same signed threshold to separate model behavior on the dataset from lighting and framing on the live board. |
