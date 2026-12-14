# Presence detector task list

Use [PROVENANCE.md](PROVENANCE.md) for the source labels, current firmware behavior and panel requirements.

## Baseline

- [x] Identify the original SDK sample and map the prototype source to it.
- [x] Build the default Zephyr image for the MAX78000 Feather on Arch.
- [ ] Verify flashing, boot self-test, UART output and LED behavior on the board.

## RTOS design and implementation

- [ ] Define the capture period, input event and maximum input-to-LED response time for human presence detection.
- [ ] Split sensing, inference and actuation into concurrent tasks. Keep UART reporting off the deadline-sensitive path.
- [ ] Assign task priorities and stack sizes. Justify priorities against the deadline and check stack usage under load.
- [ ] Pass frame descriptors and decisions through bounded RTOS queues. Define buffer ownership, queue capacities, overflow behavior and skipped-frame accounting.
- [ ] Preserve frame-end and final DMA completion before buffer handoff. Verify early interrupts, delayed consumers and timeouts cannot cause stale completions or buffer reuse races.
- [ ] Identify shared resources and their owners. Document how semaphores, mutexes or exclusive ownership prevent races, deadlock and priority inversion.
- [ ] Implement periodic release and define what happens when a job overruns.

## Board measurements and Edge AI

- [ ] Record dataset source, size, splits and whether any frames came from the Feather camera.
- [ ] Explain model training or adaptation and the optimization choices made for the board.
- [ ] Run held-out examples on the board and report accuracy or F1 against their labels.
- [ ] Measure inference latency and report RAM and flash footprint for the same build.
- [ ] Timestamp release, capture, interrupt entry, worker wake-up and LED update. Report jitter, interrupt-to-worker delay, input-to-LED latency, observed maximum and deadline misses with sample count and workload.

## Documentation and demonstration

- [ ] In [docs/firmware.md](docs/firmware.md), trace one frame through the tasks, queues and interrupts to the LED. Include priorities, ownership, failure behavior and repeatable timing results.
- [ ] In [docs/models.md](docs/models.md), tie the dataset and board metrics to the tested model, input dimensions and threshold.
- [ ] Verify the build, flash and serial instructions in [README.md](README.md) and link the measurement results.
- [ ] Demonstrate live detection and at least one non-ideal case. Capture a backup video showing input and actuator response.
- [ ] Update the provenance map as human design, implementation and verification are completed.
