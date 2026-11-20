
"""
Profiler Module

Each worker writes to a separate CSV file inside the experiment's raw
data directory. Measurements are buffered and periodically appended to
the CSV file to minimize I/O overhead during training.

The directory structure is organized as follows:

    experiment_name/
        raw/
            experiment_name_w0.csv
            experiment_name_w1.csv
            ...
        processed/

The raw directory stores unmodified profiling measurements, while the
processed directory is reserved for aggregated data and analysis outputs.

Existing profiling files are loaded during initialization to recover
the last recorded iteration number, allowing experiments to resume
without resetting the iteration counter.

The Profiler exposes the following methods:
    start()             - Starts timing a new iteration.
    section_start()     - Starts timing a named or unnamed section.
    section_end()       - Ends timing a section and records its duration.
    checkpoint()       - Records elapsed time since the previous checkpoint.
    log_value()        - Adds a named value to the current iteration.
    end()               - Finalizes the current iteration and buffers its data.
    save()              - Writes buffered measurements to the worker's CSV file,
                        it is not mandatory, but should be used before shutting
                        down the worker to capture remaining data.
"""

import csv
import os
import time


class Profiler():

    def __init__(
        self,
        file_name: str,
        outdir: str,
        *,
        worker_id,
        upload_every=10
    ):

        if upload_every < 1:
            raise ValueError("upload_every must be at least 1")

        self.profiling_dir = os.path.join(outdir, "profiling")
        self.experiment_dir = os.path.join(self.profiling_dir, file_name)

        os.makedirs(self.profiling_dir, exist_ok=True)
        os.makedirs(self.experiment_dir, exist_ok=True)

        self.file = os.path.join(
            self.experiment_dir,
            f"{file_name}_w{worker_id}_raw.csv"
        )

        self.upload_every = upload_every

        if os.path.isfile(self.file):

            try:
                with open(self.file, 'r', newline='') as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)

                if rows:
                    self.iteration = int(float(rows[-1]['iteration']))
                else:
                    self.iteration = 0

            except (ValueError, KeyError, csv.Error):
                raise RuntimeError(
                    f"Could not read existing profiling file: {self.file}"
                )

        else:
            self.iteration = 0

        self.pending_rows = []
        self.new_row = {}

        self.checkpoints_enabled = False
        self.checkpoints = []
        self.last_checkpoint = 0

        self.sections = []
        self.ts = {}
        self.value_names = set()

        # Timestamp taken after end() has completed. Used by the next start()
        # to measure the time between consecutive profiling iterations.
        self.last_end_time = None

    def start(self):

        self.checkpoints_enabled = False
        self.new_row = {
            "iteration": self.iteration + 1
        }

        self.checkpoints = []
        self.sections = []
        self.ts = {}

        now = time.perf_counter()

        # The first iteration has no preceding end(), so its value is omitted.
        if self.last_end_time is not None:
            self.new_row["time_between_iterations"] = now - self.last_end_time

        self.ts["starting_t"] = now
        self.last_checkpoint = now

    def section_start(self, section_name: str = None):

        t = time.perf_counter()

        if section_name:
            self.ts[section_name] = t
        else:
            self.ts['last_t'] = t

    def section_end(self, section_name: str = None):

        if not section_name:
            section_name = f"section_{len(self.sections) + 1}"

        if section_name in self.ts:
            t = self.ts[section_name]

        elif 'last_t' in self.ts:
            t = self.ts['last_t']

        else:
            raise Exception(
                f'section start for "{section_name}" not defined'
            )

        if section_name not in self.sections:
            self.sections.append(section_name)

        elapsed = time.perf_counter() - t

        self.new_row[section_name] = (
            self.new_row.get(section_name, 0.0) + elapsed
        )

    def checkpoint(self, checkpoint_name: str = None):

        self.checkpoints_enabled = True

        if not checkpoint_name:
            checkpoint_name = (
                f"checkpoint_{len(self.checkpoints) + 1}"
            )

        self.checkpoints.append(checkpoint_name)

        now = time.perf_counter()
        elapsed = now - self.last_checkpoint

        self.last_checkpoint = now

        self.new_row[checkpoint_name] = (
            self.new_row.get(checkpoint_name, 0.0) + elapsed
        )

    def log_value(self, name, value):
        """Store a named value in the current iteration without timing it."""
        self.value_names.add(name)
        self.new_row[name] = value

    def end(self, last_checkpoint_name: str = None):

        if "starting_t" not in self.ts:
            raise Exception("start not defined.")

        end_time = time.perf_counter()
        total_time = end_time - self.ts["starting_t"]

        self.new_row["total_time"] = total_time

        if self.checkpoints_enabled:

            if not last_checkpoint_name:
                last_checkpoint_name = (
                    f"checkpoint_{len(self.checkpoints) + 1}"
                )

            self.checkpoints.append(last_checkpoint_name)

            elapsed = end_time - self.last_checkpoint

            self.new_row[last_checkpoint_name] = elapsed

        else:

            self.new_row["other"] = total_time - sum(
                self.new_row.get(name, 0.0)
                for name in self.sections
            )

        self.iteration += 1
        self.pending_rows.append(self.new_row.copy())

        if len(self.pending_rows) >= self.upload_every:
            self.save()

        # Record this after any save() call so the next interval starts when
        # end() has finished, rather than including time spent writing the CSV.
        self.last_end_time = time.perf_counter()

    def save(self):

        if not self.pending_rows:
            return

        existing_headers = []

        if os.path.isfile(self.file) and os.path.getsize(self.file) > 0:
            with open(self.file, 'r', newline='') as f:
                reader = csv.reader(f)
                existing_headers = next(reader, [])

        headers = list(existing_headers)

        for row in self.pending_rows:
            for name in row:
                if name not in headers:
                    headers.append(name)

        value_headers = [name for name in headers if name in self.value_names]
        timing_headers = [
            name for name in headers
            if name != 'iteration' and name not in self.value_names
        ]
        if "total_time" in timing_headers:
            timing_headers.remove("total_time")
            timing_headers.insert(0, "total_time")
        headers = ['iteration'] + value_headers + timing_headers

        schema_changed = headers != existing_headers

        if schema_changed and existing_headers:

            with open(self.file, 'r', newline='') as f:
                reader = csv.DictReader(f)
                old_rows = list(reader)

            with open(self.file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()
                writer.writerows(old_rows)

        elif not existing_headers:

            with open(self.file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()

        with open(self.file, 'a', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=headers,
                extrasaction='ignore'
            )

            writer.writerows(self.pending_rows)

        self.pending_rows.clear()
