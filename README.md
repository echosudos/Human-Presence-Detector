# MAX78000FTHR human presence detector

The Feather captures a frame, scores it with its CNN accelerator, and makes one decision. **Green LED on** means the last camera frame reached the presence threshold. **Green LED off** means an empty decision, startup, or a stopped detector. UART distinguishes those states. The LED holds its state between frames. The application runs under Zephyr on the Cortex-M4.

## Build, flash and monitor

From the firmware checkout on this computer, run:

```sh
cd ~/Documents/COE197/Human-Presence-Detector
source zephyr/cfs-env.sh
west build -b max78000fthr/max78000/m4 -d build/rtos zephyr
```

This selects the large v3 EfficientNetV2, a 96 × 72 RGB565 input and the validation-selected signed threshold of **15** in a new default build directory. The trained accelerator sources are in Git. Building this image requires CodeFusion Studio 2.1.0 with its Zephyr and MAX SDKs. Python model training and a GPU are only needed for model development. The flash image is `build/rtos/zephyr/zephyr.hex` and the debugger uses `zephyr.elf` beside it.

Connect a data cable to the Feather’s **DAPLink** USB connector. Flash and verify the default build, then open UART.

```sh
west flash -d build/rtos --verify
tio -l
tio -b 115200 /dev/ttyACM0
```

Use the Feather device printed by `tio -l` or `cfs ports` if its name differs. The console uses 115200 baud, 8 data bits, no parity, 1 stop bit and no flow control. Many Linux systems also provide a stable DAPLink name under `/dev/serial/by-id/`.

1. Press RESET with tio open. Look for the Zephyr boot banner, the detector name, and `CNN self-test passed`. The startup check runs before the first camera decision.
2. Aim the onboard camera lens at yourself. A line such as `HUMAN PRESENT  peak=38 threshold=15` should coincide with the green LED turning on. Step away. A line such as `NO HUMAN  peak=12 threshold=15` should turn it off. These numbers illustrate the format.
3. In tio, press **Ctrl+T**, release, then **?** for help or **q** to quit. To record a session, start it with `tio -b 115200 -L --log-file presence-uart.log /dev/ttyACM0`.

## Change sensitivity, model or code

| Task | Where to start |
| --- | --- |
| Adjust sensitivity | Edit `PRESENCE_THRESHOLD` in [model/presence_output.h](model/presence_output.h), then repeat the build and flash commands. Lower values admit weaker detections. The valid range is −128 to 127. |
| Understand or change the decision, LED, camera or UART | Follow one frame through the [firmware walkthrough](docs/firmware.md). It includes the file map, timing, pin behavior, and error messages. |
| Switch to the previous deep model or another EfficientNet | Follow the [model switching guide](docs/models.md). Each Zephyr build uses its own directory. |
| Train, inspect heatmaps or test personal photos | Open `docs/human-presence.md` in the sibling Faster-Objects-More-Objects-PyTorch repository. |

Both `west build` and `west flash` remember the model configured in each build directory. Keep `build/rtos` for the default image and `build/rtos-wide` for the candidate. After a shell restart, source `zephyr/cfs-env.sh` again.

## Earlier bare-metal build

`cfs build --profile release` builds the same decision loop with the MSDK timing functions and the checked-in model. Its output is `build/release/human-presence.elf`. `cfs run --profile release --monitor --port /dev/ttyACM0` flashes that bare-metal image. Use the West commands above for the RTOS requirement.
