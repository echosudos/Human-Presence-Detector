# Source from bash or zsh to use CodeFusion Studio's bundled Zephyr tools.
CFS=${CFS:-"$HOME/analog/cfs/2.1.0"}
export ZEPHYR_BASE="$CFS/SDK/zephyr/zephyr"
export ZEPHYR_SDK_INSTALL_DIR="$CFS/Tools/zephyr-sdk"
export PATH="$CFS/Tools/python/bin:$CFS/Tools/cmake/bin:$CFS/Tools/dtc/bin:$CFS/Tools/openocd/bin:$PATH"
