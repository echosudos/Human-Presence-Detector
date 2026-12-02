# MAX78000FTHR human presence detector

The onboard OV7692 captures a 64×48 RGB565 frame. The MAX78000 CNN accelerator runs the quantized EfficientNetV2 presence model. The firmware reads the largest signed value in its 8×6 heatmap and prints one decision per frame on the Feather serial console at 115200 baud, 8-N-1.

## Flash and view UART

Connect the Feather's DAPLink USB port with a data cable. In this directory, run these commands using CodeFusion Studio 2.1.0 and the local CodeFusion CLI.

```sh
cfs ports
cfs run --profile release --monitor --port /dev/ttyACM0
```

Use the DAPLink serial device listed by `cfs ports` if its name differs. The command builds, flashes, verifies the program and opens the console. Press the board's reset button with the terminal open to see startup. Exit the monitor with Ctrl+].

```text
MAX78000FTHR EfficientNetV2 human presence
CNN self-test passed
HUMAN PRESENT  peak=49 threshold=5
NO HUMAN  peak=-12 threshold=5
```

The last two lines illustrate the UART format. At boot the firmware checks all 48 accelerator outputs against a stored test image before starting the camera. A camera, inference or self-test error prints the failing stage on UART. The signed peak threshold of 5 implements the validation-selected probability threshold of 0.57742.

To build an image locally, run `cfs build --profile release`. The program is `build/release/human-presence.elf`. The generated accelerator code and weights are checked in.

## Model verification

On the MAX78000FTHR, all 4,368 heatmap cells and all 91 frame decisions matched the saved integer model when the preprocessed test frames were replayed into accelerator input memory over SWD. The output layer uses bias address zero in quadrant 0. The boot self-test checks that mapping after every reset. Against the supplied annotations, it classified 82/91 frames correctly, including 81/88 frames labeled with a person. Only three test frames had no person annotation. The test images measure offline performance. Camera scaling, lighting and viewing distance can affect live results.

To regenerate the accelerator code from the sibling FOMO repo's EfficientNetV2 checkpoint, run the following in the firmware repo. The first command also creates the boot self-test. The second independently synthesizes and compares each test frame.

```sh
conda run -n fomo_test python model/synthesize.py
conda run --no-capture-output -n fomo_test python model/synthesize.py --verify-test
```

Both commands accept `--sdk`, `--archive` and `--run` to select the SDK, COCO ZIP and trained run directory.
