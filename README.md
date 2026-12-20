# MAX78000FTHR human presence detector

The Feather scores a camera frame every 200 ms under Zephyr on the Cortex-M4. **Five consecutive human predictions** turn the green LED on. Five consecutive empty predictions turn it off. Mixed predictions hold the last confirmed state. The LED starts off and UART reports `PENDING` until the first confirmation. A camera or CNN failure turns the LED off immediately.

## Prerequisites

- A MAX78000FTHR with its OV7692 camera and a USB data cable.
- **Zephyr 4.2.0 from Analog Devices CodeFusion Studio (CFS) 2.1.0**, the version tested with this project. Install the Zephyr workspace, Arm Zephyr SDK, and MAX SDK (MSDK) for the camera drivers.
- West, CMake, Ninja, the device tree compiler (`dtc`), and ADI OpenOCD. The tested CFS installation includes all except Ninja.
- A serial monitor. The example uses pySerial from CFS Python.

## Build

The trained model is included. From the repository root, use a terminal configured for CFS with `ZEPHYR_BASE` pointing to `<CFS>/SDK/zephyr/zephyr` and `ZEPHYR_SDK_INSTALL_DIR` to `<CFS>/Tools/zephyr-sdk`.

In Bash or Zsh, you can use the included setup script. Replace the example path with the CFS installation directory containing `SDK` and `Tools`.

```sh
export CFS="$(realpath /path/to/cfs/2.1.0)"
source zephyr/cfs-env.sh
```

Build for the Cortex-M4. The cache path keeps build files in the checkout even when the SDK is read-only. In shells without `$PWD`, substitute the absolute path to the repository.

```sh
west build -b max78000fthr/max78000/m4 -d build/rtos zephyr -- -DUSER_CACHE_DIR="$PWD/build/zephyr-cache"
```

## Flash

Connect the cable to the Feather’s **DAPLink** USB connector, then flash and verify the firmware.

```sh
west flash -d build/rtos --verify
```

## Monitor

Open the DAPLink serial port at **115200 baud, 8N1, no flow control**. This command lists the ports and prompts you to select one.

```sh
python -m serial.tools.miniterm - 115200
```

Press **RESET** and look for `CNN self-test passed`. Aim the camera at yourself, then step away. Watch `streak=5/5` confirm `HUMAN PRESENT` or `NO HUMAN`. Press **Ctrl+]** to exit miniterm.

## On-board metrics

Close the serial monitor. From the repository root, use a separate Python 3 environment for the measurement scripts. Keep the CFS terminal for West commands.

```sh
python -m pip install -r benchmark/requirements.txt
python -m serial.tools.list_ports
```

Replace `PORT` with the DAPLink serial port, such as `/dev/ttyACM0` or `COM3`. **Press RESET when each script prompts you.** Each run saves the UART log and CSV files in a new folder under `build/measurements/`.

### Live timing and memory

With the normal `build/rtos` firmware flashed, record 150 camera frames (about 30 seconds).

```sh
python benchmark/live.py PORT
```

- `live.csv` records inference time and the time from each accepted timer release to the LED write, in microseconds. A nonzero `confirm_us` spans the first release of a matching streak through the fifth frame’s LED write.
- Every 25 frames, `LIVE` reports reserved CPU RAM and flash in bytes used/total. `stacks.csv` records each thread’s peak stack use.

### Held-out accuracy and inference latency

In the CFS terminal, build and flash the replay firmware separately.

```sh
west build -b max78000fthr/max78000/m4 -d build/benchmark zephyr -- -DPRESENCE_BENCHMARK=ON -DUSER_CACHE_DIR="$PWD/build/zephyr-cache"
west flash -d build/benchmark --verify
```

In the Python environment, start the replay. It takes about two minutes.

```sh
python benchmark/replay.py PORT
```

The script sends labeled 96 × 72 RGB565 frames over UART. The board scores each image independently before the five-frame LED filter. Inference timing excludes UART transfer. Check `TEST` for accuracy, confusion counts and latency. The script reports human F1 and peak location metrics, and saves per-image results in `held-out.csv`.

Our reference run scored **79/91 correct (86.81% accuracy, 92.94% human F1)**. It missed 9 of 88 occupied images and flagged all 3 empty images as occupied.

The bundled [test archive](benchmark/test.zip) contains only the original test images and COCO annotations from [MAX v3](https://universe.roboflow.com/project-uxxni/max-enqsz), provided by a Roboflow user under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Restore normal operation with `west flash -d build/rtos --verify`. Use that build for the deployed firmware’s memory footprint.
