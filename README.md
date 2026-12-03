# MAX78000FTHR human presence detector

The onboard OV7692 captures a 64×48 RGB565 frame. The MAX78000 CNN accelerator runs the quantized EfficientNetV2 presence model. The firmware reads the largest signed value in its 8×6 heatmap and prints one decision per frame on the Feather serial console at 115200 baud, 8-N-1.

## Build and flash the Zephyr detector

The RTOS firmware runs on the Feather's Cortex-M4. From the firmware repository, use the Zephyr workspace and Arm toolchain bundled with CodeFusion Studio 2.1.0.

```sh
source zephyr/cfs-env.sh
west build -b max78000fthr/max78000/m4 -d build/rtos zephyr
```

Connect the Feather's DAPLink USB port, then flash the new image and open UART.

```sh
west flash -d build/rtos --verify
tio -b 115200 /dev/ttyACM0
```

If the port differs, use `cfs ports` to find it. Press RESET with the terminal open. Look for the Zephyr boot banner, then `CNN self-test passed`. The self-test compares all 48 heatmap cells with a stored reference before starting the camera. Aim the lens at yourself, then step out of view. Each frame prints `HUMAN PRESENT` or `NO HUMAN`, the signed peak, and the compiled threshold. Exit tio with Ctrl+T then Q.

Change `PRESENCE_THRESHOLD` in `model/presence_output.h` to tune sensitivity. A frame counts as present when its peak is greater than or equal to the threshold. Repeat the build and flash commands after editing it.

The detector runs in Zephyr's main thread. Camera frame-end and CNN completion interrupts wake it with kernel semaphores. The camera driver captures RGB565 into RAM by DMA. The thread checks that the transfer finished before reading the frame, and sleeps 200 ms between decisions. Zephyr drives the UART and the camera power supply's I²C bus. The generated accelerator code and weights are shared with the MSDK build.

The flash image is `build/rtos/zephyr/zephyr.hex`. The ELF with debugging symbols is `build/rtos/zephyr/zephyr.elf`. The original bare-metal firmware can still be built with `cfs build --profile release` and flashed with `cfs run --profile release --monitor --port /dev/ttyACM0`.

## Model verification

With the original MSDK firmware on the MAX78000FTHR, all 4,368 heatmap cells and all 91 frame decisions matched the saved integer model when the preprocessed test frames were replayed into accelerator input memory over SWD. The output layer uses bias address zero in quadrant 0. The boot self-test checks that mapping after every reset. At the validation-selected threshold of 5, it classified 82/91 frames correctly, including 81/88 frames labeled with a person. Only three test frames had no person annotation. The test images measure offline performance. Camera scaling, lighting and viewing distance can affect live results.

To regenerate the accelerator code from the sibling FOMO repo's EfficientNetV2 checkpoint, run the following in the firmware repo. The first command also creates the boot self-test. The second independently synthesizes and compares each test frame.

```sh
conda run -n fomo_test python model/synthesize.py
conda run --no-capture-output -n fomo_test python model/synthesize.py --verify-test
```

Both commands accept `--sdk`, `--archive` and `--run` to select the SDK, COCO ZIP and trained run directory.
