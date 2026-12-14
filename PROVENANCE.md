# Prototype provenance

Documentation label — completely AI-made (project convention).

Snapshot `013be74`. The initial build at `4e93c7d` contains `digit-detection-demo.launch`. The matching CFS 2.1.0 sample is `SDK/MAX/Examples/MAX78000/CNN/digit-detection-demo`. The installed sample is the baseline because the initial commit already contains edits.

## Source and build inputs

Template means the current lines match the corresponding SDK source, ignoring line endings. AI means prototype-owned under the project’s stated authorship convention. For mixed files, the listed ranges are inclusive current-file lines. All remaining lines in that file match the template. Line comparisons identify shared text, including license notices and boilerplate.

| File | Label |
| --- | --- |
| [.vscode/flash.gdb](.vscode/flash.gdb) | Template |
| [Makefile](Makefile) | Mixed · AI lines 62 |
| [Resources/rgb.py](Resources/rgb.py) | Template |
| [TFT/evkit/resources/all_imgs.c](TFT/evkit/resources/all_imgs.c) | Template |
| [TFT/evkit/resources/bitmap.h](TFT/evkit/resources/bitmap.h) | Template |
| [TFT/fthr/bmp/bmp2c.py](TFT/fthr/bmp/bmp2c.py) | Template |
| [TFT/fthr/bmp/template.txt](TFT/fthr/bmp/template.txt) | Template |
| [TFT/fthr/img/img_1_rgb565.c](TFT/fthr/img/img_1_rgb565.c) | Template |
| [TFT/fthr/img/logo_rgb565.c](TFT/fthr/img/logo_rgb565.c) | Template |
| [cnn.c](cnn.c) | AI prototype · generated model artifact (regenerate as a set) |
| [cnn.h](cnn.h) | AI prototype · generated model artifact (regenerate as a set) |
| [cnn_runtime.c](cnn_runtime.c) | AI |
| [example_config.h](example_config.h) | Mixed · AI lines 13–14 |
| [main.c](main.c) | Mixed · AI lines 22–24, 26–27, 29–32, 34–38, 40–45, 47, 49–52, 54, 56–60, 62, 65, 67–69, 71–75, 77, 80, 82–95, 97–101, 103–114, 116–121, 124, 126–142, 145, 147–154, 159–174 |
| [model/efficientnet.yaml](model/efficientnet.yaml) | AI |
| [model/presence_output.h](model/presence_output.h) | AI prototype · generated model artifact (regenerate as a set) |
| [model/synthesize.py](model/synthesize.py) | AI |
| [platform.h](platform.h) | AI |
| [platform_msdk.c](platform_msdk.c) | AI |
| [post_process.c](post_process.c) | Mixed · AI lines 20, 353, 365, 373–376 |
| [post_process.h](post_process.h) | Template |
| [presence.h](presence.h) | AI |
| [project.mk](project.mk) | Mixed · AI lines 18–19, 21–23 |
| [sampledata.h](sampledata.h) | AI prototype · generated model artifact (regenerate as a set) |
| [tft_utils.c](tft_utils.c) | Template |
| [tft_utils.h](tft_utils.h) | Template |
| [weights.h](weights.h) | AI prototype · generated model artifact (regenerate as a set) |
| [zephyr/CMakeLists.txt](zephyr/CMakeLists.txt) | AI |
| [zephyr/app.overlay](zephyr/app.overlay) | AI |
| [zephyr/cfs-env.sh](zephyr/cfs-env.sh) | AI |
| [zephyr/platform.c](zephyr/platform.c) | AI |
| [zephyr/prj.conf](zephyr/prj.conf) | AI |

## Documentation

All documentation carries the requested **completely AI-made** label. For historical accuracy, the bitmap README also matches the installed SDK copy byte for byte.

- [README.md](README.md)
- [TFT/fthr/bmp/README.md](TFT/fthr/bmp/README.md)
- [docs/firmware.md](docs/firmware.md)
- [docs/models.md](docs/models.md)
- This provenance map.
- [Refactor and demonstration checklist](TASKS.md)

## Human refactor and review priorities

The labels above describe the prototype at the recorded snapshot. The labels below describe the work ahead. The active target is the Zephyr build on the MAX78000 Feather.

| Area | Current behavior | Human work |
| --- | --- | --- |
| **Refactor · tasks and scheduling** | In [main.c](main.c), one loop captures a frame, runs inference, sets the LED, prints to UART and sleeps. [zephyr/prj.conf](zephyr/prj.conf) enables multithreading. | Separate periodic acquisition, inference/decision, and UART reporting into jobs with explicit priorities. Keep slow console output off the decision path. Choose the capture and inference priorities from the required frame cadence and maximum acceptable delay before the occupancy LED changes. Record the actual priority values, rationale and stack usage. |
| **Refactor · inter-task communication** | In [main.c](main.c), `load_camera_frame` writes directly to CNN input SRAM. `infer` and `peak_heatmap_score` use the same static heatmap sequentially. | Define who owns each buffer before splitting the loop. One option is a bounded Zephyr message queue carrying a frame ID, timestamp and buffer descriptor, with an acknowledgment before reuse. Give the inference task sole ownership of CNN SRAM and the heatmap. Queue a small result by value for reporting. Choose how to handle a full queue and count skipped frames. Check RAM before adding another full frame buffer. |
| **Review and extend · synchronization** | In [zephyr/platform.c](zephyr/platform.c), the camera and CNN interrupt handlers signal binary semaphores. `platform_wait_frame` also checks final DMA completion. This design assumes one outstanding operation per device. | Preserve both frame-end and DMA completion before handing off a buffer. Trace an early interrupt, a late consumer and a timeout to show that a frame cannot be overwritten or an old completion consumed by the next operation. Prefer single-owner resources. For any resource shared behind a mutex, document lock ordering, bound the critical section, and explain priority inheritance. Keep locks out of interrupt handlers and release them before blocking on another task. |
| **Implement and measure · timing** | [main.c](main.c) sleeps 200 ms *after* each iteration, so work and UART time extend the frame interval. In [zephyr/platform.c](zephyr/platform.c), both IRQs have priority 2, CNN wait times out after 1 s, and frame wait after 2 s. These are configured limits. | Define a release period and release-to-LED deadline from the use case. Schedule from an absolute periodic release and specify what happens on overrun. Timestamp scheduled release, actual capture start, ISR entry, worker wake-up and LED update on the board. Buffer timestamps and print them after the run. Report release jitter, ISR-to-thread delay, end-to-end response, sample count, observed maximum and missed deadlines under stated load. |

**Review alongside those changes.** [platform.h](platform.h) defines waits shared with the [bare-metal backend](platform_msdk.c). Keep Zephyr-specific task and queue types inside the Zephyr implementation where possible. Check [cnn_runtime.c](cnn_runtime.c) when assigning LED ownership. The generated network and weights are outside the scheduling refactor unless the model itself changes.

## Documentation needing human input

AI drafting and human edits can coexist. Record human decisions and board measurements when they are actually available.

| File | Human input needed |
| --- | --- |
| [docs/firmware.md](docs/firmware.md) | **Highest priority.** Document the implemented tasks, priorities, activation conditions, queue capacities and overflow policy. Trace one frame from DMA to LED, including ownership transfers and failure behavior. Add the timing results with board, build, workload and measurement method so someone else can repeat them. |
| [README.md](README.md) | **Verify on hardware.** Check the build, flash and serial commands and describe the observable LED and UART behavior during startup, detection and failure. Link to the firmware timing results. |
| [docs/models.md](docs/models.md) | **Review model-dependent claims.** Identify the model, frame dimensions and threshold used for the timing run so its results can be interpreted. |
| [TFT bitmap README](TFT/fthr/bmp/README.md) | **Low priority.** It covers template artwork outside the active detector task path. |
| [PROVENANCE.md](PROVENANCE.md) | **Maintain during refactoring.** Record which sections received human design, implementation or verification, and update line references when the source changes. |

## Edge AI requirements

The occupancy decision must come from the model running on the Feather. Record the evidence in [docs/models.md](docs/models.md).

| Topic | Evidence for the panel |
| --- | --- |
| Data | Identify the dataset source, size and train/test split. Frames collected with the project’s own sensor are encouraged. |
| Model | Explain how the model predicts human presence and how it was trained or fine-tuned for this task. If starting from a pretrained model, describe the adaptation. |
| Optimization | Explain which choices, such as quantization, pruning or a compact architecture, fit the Feather’s memory and latency limits. |
| Board measurements | Report accuracy or F1 from board predictions on held-out examples, inference latency, and RAM and flash footprint for the tested firmware. |

## Integration and panel demonstration

Document the path from sensor input to LED response in [docs/firmware.md](docs/firmware.md). Sensing, inference and actuation must run concurrently. A dedicated inference task receives sensor data and sends decisions to the actuation task through RTOS primitives. Measure input-event-to-actuator latency and check it against the deadline.

Demonstrate this flow live and prepare a backup recording. Include at least one non-ideal case, such as noisy input, a low-confidence prediction or a burst of events. Show the resulting decision and how the system handles it.
