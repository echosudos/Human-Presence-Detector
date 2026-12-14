# Select a model and switch back

The default firmware now uses the large v3 EfficientNetV2 at signed threshold **15**. We selected the threshold on the reviewed validation set. The root firmware files contain the generated model, input dimensions, weights, test frame and its expected heatmap. Keep those files together when switching models.

| | Original v2 | Wide v2 | Deep v3 | Large v3 |
| --- | ---: | ---: | ---: | ---: |
| Camera input / heatmap | 64×48 / 8×6 | 64×48 / 8×6 | 96×72 / 12×9 | 96×72 / 12×9 |
| CNN weights / 442,368 bytes | 55,168 (12.5%) | 82,336 (18.6%) | 217,504 (49.2%) | 401,968 (90.9%) |
| CNN biases / 2,048 bytes | 337 | 417 | 769 | 1,073 |
| Correct at each model’s validation-selected cutoff | 82/91 at 5 | 79/91 at 1 | 72/91 at 24 | 79/91 at 15 |

The large build uses 473,324 of 524,288 flash bytes and 24,008 of 49,152 configured CPU RAM bytes. Its 401,968 weight bytes include 832 bytes for two exact channel copies. Intermediate feature maps occupy separate CNN data SRAM. At threshold 15 the larger model missed nine people and triggered on all three labeled empty frames.

We replayed all 91 RGB565 test frames through the large model on the physical MAX78000FTHR. All 9,828 signed heatmap cells and all 91 occupancy decisions matched the packaged checkpoint. After reset, UART reported `CNN self-test passed` and resumed live camera decisions at threshold 15.

The former manual operating point of 70 gave 25/91 for the original. On the same labeled images, the previous deep model found 70/88 people and rejected 2/3 empty frames. Those three empties limit what this test can establish about false alarms in a new room.

The previous deep Zephyr v3 build uses 285,620 of 524,288 flash bytes and 24,008 of 49,152 configured RAM bytes. The Feather passed its 108-cell boot self-test. Replaying all 91 preprocessed test images through the accelerator over SWD matched all 9,828 signed cells and every decision from the saved integer checkpoint. This replay tests hardware inference. Live UART output at threshold 24 separately confirmed the camera loop.

## Rebuild the large detector or roll back

From the firmware directory:

```sh
source zephyr/cfs-env.sh
west build -b max78000fthr/max78000/m4 -d build/rtos zephyr -- -DPRESENCE_MODEL_DIR="$PWD"
west flash -d build/rtos --verify
tio -b 115200 /dev/ttyACM0
```

To return to the previous deep v3 detector at cutoff 24, build its five model files in a separate directory. Flashing either build switches models.

```sh
mkdir -p build/model-deep-v3
git archive fa8b5df cnn.c cnn.h weights.h sampledata.h model/presence_output.h | tar -x -C build/model-deep-v3
west build -b max78000fthr/max78000/m4 -d build/rtos-deep-v3 zephyr -- -DPRESENCE_MODEL_DIR="$PWD/build/model-deep-v3"
west flash -d build/rtos-deep-v3 --verify
```

To flash the original weights and threshold 70, extract just the model bundle from the earlier Git revision and use a separate build. This preserves your current checkout.

```sh
mkdir -p build/model-v2
git archive 6081ac6 cnn.c cnn.h weights.h sampledata.h model/presence_output.h | tar -x -C build/model-v2
west build -b max78000fthr/max78000/m4 -d build/rtos-v2 zephyr -- -DPRESENCE_MODEL_DIR="$PWD/build/model-v2"
west flash -d build/rtos-v2 --verify
```

## Use the prepared candidate

The current workspace already has the candidate source bundle and a separate build. To reproduce the build without changing the default firmware, run from the firmware repo:

```sh
source zephyr/cfs-env.sh
run=../Faster-Objects-More-Objects-PyTorch/runs/human_presence/efficientnet_wide
west build -b max78000fthr/max78000/m4 -d build/rtos-wide zephyr -- \
  -DPRESENCE_MODEL_DIR="$(realpath "$run/firmware")"
```

This command only builds. When you choose to test the candidate on the Feather, connect DAPLink, flash **that** build, and open UART. Reset with tio open. With the supplied settings, the live report shows `threshold=1`.

```sh
west flash -d build/rtos-wide --verify
tio -b 115200 /dev/ttyACM0
```

Quit tio before switching images. Each build picks up its own model header. Rebuild after editing its `PRESENCE_THRESHOLD`. Regenerating the bundle restores its calibration threshold.

## Export another trained EfficientNet

A completed training run contains `integer_model.pt` and `test_heatmaps.npy`. Point the exporter at that run and the exact ZIP used to generate its test results. Run from this firmware repo:

```sh
run=../Faster-Objects-More-Objects-PyTorch/runs/v3-large-release/efficientnet_large
archive=../MAX.v3i.coco.zip
conda run --no-capture-output -n fomo_test python model/synthesize.py --run "$run" --archive "$archive" --verify-test
conda run -n fomo_test python model/synthesize.py --run "$run" --archive "$archive"
```

The first command runs CodeFusion’s MAX78000 synthesis and simulation on every test image. The second checks the first frame and writes `cnn.c`, `cnn.h`, `weights.h`, `sampledata.h`, and `model/presence_output.h` into `$run/firmware/`. Select that directory when building. Use `--sdk` for a different CodeFusion installation or `--output-dir` to choose a separate bundle directory. The firmware root contains the large v3 release.

### Recreate the candidate from a fresh checkout

Git includes the release checkpoints in the training repository. Generated galleries, datasets and build directories are local. With the two repositories, the ADI model zoo and the original COCO ZIP side by side, reconstruct the run from a new review directory. From the training repository:

```sh
run=runs/restored/efficientnet_wide
conda run -n fomo_test python review_presence.py \
  --checkpoint checkpoints/human_presence/efficientnet_wide.pt \
  --archive ../MAX.v2i.coco.zip --output "$run"
cd ../Human-Presence-Detector
train=../Faster-Objects-More-Objects-PyTorch
run="$train/runs/restored/efficientnet_wide"
checkpoint="$train/checkpoints/human_presence/efficientnet_wide.pt"
conda run -n fomo_test python model/synthesize.py --run "$run" --checkpoint "$checkpoint" --verify-test
conda run -n fomo_test python model/synthesize.py --run "$run" --checkpoint "$checkpoint"
```

Use the restored `$run/firmware` path in the candidate build command. The review uses the checkpoint’s calibration. Supplying `--signed-threshold` changes review decisions only.

## Which changes require a new mapping?

The exporter starts from `model/efficientnet.yaml`. A layer’s `processors` mask indicates which input channels feed it. For 96×72 input, the stem writes its pooled output to different processor banks so it does not overlap the 27,648-byte CNN input. The deep preset adds the two residual blocks and two refinement layers before the heatmap. The exporter updates the input masks to the projection layers and final heatmap layer from the checkpoint’s recorded widths. Intermediate feature buffers use `in_offset` and `out_offset`. The skip and residual layers preserve a copy while another convolution runs. The final bias is assigned to quadrant zero, offset zero. That placement fixed a reproducible mismatch on the original Feather.

The large preset splits the first projection into two eight-channel writes and moves two residual outputs using exact 1×1 identity convolutions. The deep residuals run on three whole quadrants. This places the trained kernels in separate processor banks and keeps the residual copy from overwriting an adjacent bank.

Changing expansion or head width within the supplied graph can reuse this exporter. Changes beyond the supported presets or the 64×48 and 96×72 geometries require a corresponding hardware layout and camera-buffer check. Inspect the generated `cnn.h` resource report, verify the test maps, build the firmware, and use the boot self-test before interpreting live UART results.
