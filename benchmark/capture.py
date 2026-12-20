"""Shared DAPLink console and result files for the two measurements."""

import csv
import time
from datetime import datetime
from pathlib import Path

import serial


class Capture:
    def __init__(self, port, name):
        self.output = Path("build/measurements") / datetime.now().strftime(f"{name}-%Y%m%d-%H%M%S")
        self.output.mkdir(parents=True)
        self.port = serial.Serial(port, 115200, timeout=1, write_timeout=5)
        self.log = (self.output / "uart.log").open("w", encoding="utf-8")

    def __enter__(self):
        self.port.reset_input_buffer()
        print(f"Saving to {self.output}. Reset the Feather now.", flush=True)
        return self

    def __exit__(self, *args):
        self.port.close()
        self.log.close()

    def expect(self, prefix, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = self.port.readline().decode(errors="replace").strip()
            if not line:
                continue
            print(line, flush=True)
            print(line, file=self.log)
            if line.startswith(prefix):
                return line
            if line.startswith(("ERROR", "TEST aborted")):
                raise RuntimeError(line)
        raise TimeoutError(f"Waiting for {prefix}. Check the firmware and reset when prompted.")

    def wait_for_boot(self, build):
        self.expect("CNN self-test passed", timeout=60)
        startup = self.expect(("TEST window ", "RTOS started"))
        if startup.startswith("TEST window ") != (build == "benchmark"):
            raise RuntimeError(f"Wrong firmware. Flash build/{build} and run the script again.")
        return startup

    def save_csv(self, name, fields, rows):
        with (self.output / name).open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(fields)
            writer.writerows(rows)
