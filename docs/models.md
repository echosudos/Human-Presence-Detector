# Select a model and switch back

Two EfficientNetV2 checkpoints are available in the sibling training repo. Both use the same 64 × 48 RGB565 camera input and 8 × 6 signed heatmap. Each has its own weights, biases, test fixture and calibrated threshold. Keep those pieces together.

| | Default EfficientNet | Wider candidate |
| --- | ---: | ---: |
| Expansion channels / head channels | 48 / 32 | 64 / 64 |
| CNN weight memory used / 442,368 bytes | 55,168 (12.5%) | 82,336 (18.6%) |
| CNN bias memory used / 2,048 bytes | 337 | 417 |
| Zephyr flash used / 524,288 bytes | about 102 KB | about 130 KB |
| Zephyr RAM reserved / 49,152 bytes in this board configuration | 15,696 | 15,696 |
| Correct at each model’s validation-selected cutoff | 82/91 at signed 5 | 79/91 at signed 1 |

The default firmware uses the manually tuned threshold **70**. At that setting the original weights scored **25/91**, including all three labeled empty frames. Choose the operating point for the intended camera scene. We compared all 4,368 candidate test cells with the CodeFusion MAX78000 simulation and built the candidate Zephyr image on the PC. Physical camera, LED and accelerator behavior still require an on-board test for that image. The earlier MSDK replay on hardware covered the original weights.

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

To return to the original, quit tio and use its own build directory. Providing the firmware root explicitly also restores the default in a previously reconfigured CMake cache.

```sh
west build -b max78000fthr/max78000/m4 -d build/rtos zephyr -- \
  -DPRESENCE_MODEL_DIR="$PWD"
west flash -d build/rtos --verify
tio -b 115200 /dev/ttyACM0
```

The original threshold lives in `model/presence_output.h`. The candidate threshold lives in `$run/firmware/model/presence_output.h`. Rebuild the corresponding directory after editing it. Regenerating a bundle restores its calibration threshold.

## Export another trained EfficientNet

A completed training run contains `integer_model.pt` and `test_heatmaps.npy`. Point the exporter at that run and the exact ZIP used to generate its test results. Run from this firmware repo:

```sh
run=../Faster-Objects-More-Objects-PyTorch/runs/human_presence/efficientnet_wide
archive=../MAX.v2i.coco.zip
conda run --no-capture-output -n fomo_test python model/synthesize.py --run "$run" --archive "$archive" --verify-test
conda run -n fomo_test python model/synthesize.py --run "$run" --archive "$archive"
```

The first command runs CodeFusion’s MAX78000 synthesis and simulation on every test image. The second checks the first frame and writes `cnn.c`, `cnn.h`, `weights.h`, `sampledata.h`, and `model/presence_output.h` into `$run/firmware/`. Select that directory when building. Use `--sdk` for a different CodeFusion installation or `--output-dir` to choose a separate bundle directory. Keep the checked-in original at the firmware root for rollback.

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

The exporter starts from `model/efficientnet.yaml`. A layer’s `processors` mask indicates which input channels feed it. The exporter updates the input masks to the projection layers and final heatmap layer from the checkpoint’s recorded widths. Intermediate feature buffers use `in_offset` and `out_offset`. The skip and residual layers preserve a copy while another convolution runs. The final bias is assigned to quadrant zero, offset zero. That placement fixed a reproducible mismatch on the original Feather.

Changing expansion or head width within the supplied graph can reuse this exporter. Adding layers, changing pooling, changing the residual, using MobileNetV2 or changing input or output shape requires a matching layout and, for shape changes, updates to the camera and output code. Inspect the generated `cnn.h` resource report, verify the test maps, build the firmware, and use the boot self-test before interpreting live UART results.
