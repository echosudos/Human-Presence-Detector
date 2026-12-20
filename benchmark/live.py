"""Collect 150 camera frames and six stack summaries from the normal firmware."""

import argparse
import math
import re
from statistics import mean, median

from capture import Capture


def summarize(name, values):
    if not values:
        print(f"{name} no confirmations observed")
        return
    values.sort()
    p95 = values[math.ceil(len(values) * 0.95) - 1]
    print(f"{name} n={len(values)} min={values[0]} mean={mean(values):.1f} "
          f"median={median(values):.1f} p95={p95} max={values[-1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port")
    args = parser.parse_args()
    frames, stacks = [], []
    with Capture(args.port, "live") as run:
        run.wait_for_boot("rtos")
        for seq in range(1, 151):
            line = run.expect(("PENDING ", "NO HUMAN ", "HUMAN PRESENT "))
            state = line.split("seq=")[0].strip()
            data = {key: int(value) for key, value in re.findall(r"(\w+)=(-?\d+)", line)}
            if data["seq"] != seq:
                raise RuntimeError(f"Expected frame {seq}. Check uart.log for lost frames or a reset.")
            frames.append((seq, data["peak"], data["raw"], data["streak"], state,
                           int(state == "HUMAN PRESENT"), data["infer"], data["lat_us"],
                           data["isr_ready"], data["confirm_us"], data["skip"], data["ovr"], data["miss"]))
            if seq % 25 == 0:
                run.expect("LIVE n=25 ")
                run.expect(f"STACK HWM @seq={seq} ")
                for _ in range(5):
                    stack = run.expect("stack ")
                    match = re.fullmatch(r"stack\s+(\w+)\s*:\s*(\d+) / (\d+) bytes used \((\d+) free\)", stack)
                    if not match:
                        raise RuntimeError(f"Unexpected stack reading: {stack}")
                    stacks.append((seq, *match.groups()))

        fields = ("seq", "peak", "predicted", "streak", "confirmed_state", "led", "infer_us",
                  "release_to_led_us", "isr_to_ready_us", "confirm_us", "skip", "ovr", "miss")
        run.save_csv("live.csv", fields, frames)
        run.save_csv("stacks.csv", ("seq", "thread", "used_bytes", "allocated_bytes", "free_bytes"), stacks)
        for name in ("infer_us", "release_to_led_us", "isr_to_ready_us", "confirm_us"):
            index = fields.index(name)
            # A zero confirmation time means the LED held its previous state.
            summarize(name, [row[index] for row in frames if name != "confirm_us" or row[index]])


if __name__ == "__main__":
    main()
