
import csv
import sys
from collections import Counter
from pathlib import Path

EXPECTED_COLUMNS = [
    "uptime_ms",
    "throttle_us",
    "rpm",
    "pulses_1s",
    "vibration_active",
    "vibration_events_1s",
    "vibration_events_total",
    "motor_temp_C",
    "ambient_temp_C",
    "humidity_pct",
    "audio_rms",
    "audio_peak",
    "mic_ready",
    "operating_condition"
]

SENSOR_FIELDS = [
    "motor_temp_C",
    "ambient_temp_C",
    "humidity_pct",
    "audio_rms",
    "audio_peak"
]


def validate_dataset(filename):

    path = Path(filename)

    if not path.is_file():
        print("ERROR: File not found:", path)
        return

    throttle_counts = Counter()
    condition_counts = Counter()

    missing = Counter()

    total = 0
    invalid_rows = 0
    nonzero_rpm = 0
    active_vibration = 0
    stop_vibration = 0
    stop_records = 0
    duplicate_timestamps = 0

    previous_timestamp = None

    with path.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != EXPECTED_COLUMNS:
            print("ERROR: CSV header mismatch.")
            print("Found:", reader.fieldnames)
            print("Expected:", EXPECTED_COLUMNS)
            return

        for row in reader:

            total += 1

            try:
                timestamp = int(row["uptime_ms"])
                throttle = int(row["throttle_us"])
                rpm = float(row["rpm"])
                pulses = int(row["pulses_1s"])
                vibration = int(row["vibration_active"])
                condition = row["operating_condition"]

                if throttle < 1000 or throttle > 2000:
                    raise ValueError("Invalid throttle")

                if rpm < 0 or pulses < 0:
                    raise ValueError("Invalid RPM data")

                if vibration not in (0, 1):
                    raise ValueError("Invalid vibration state")

                if previous_timestamp is not None:
                    if timestamp <= previous_timestamp:
                        duplicate_timestamps += 1

                previous_timestamp = timestamp

                if rpm > 0:
                    nonzero_rpm += 1

                if vibration == 1:
                    active_vibration += 1

                if condition == "STOP_COMMAND":
                    stop_records += 1

                    if vibration == 1:
                        stop_vibration += 1

                throttle_counts[throttle] += 1
                condition_counts[condition] += 1

                for field in SENSOR_FIELDS:

                    value = row[field]

                    if value == "NA" or value == "":
                        missing[field] += 1
                    else:
                        float(value)

            except (ValueError, TypeError, KeyError):
                invalid_rows += 1

    print("\nBLDC DATASET VALIDATION REPORT")
    print("=" * 40)

    print("File:", path)
    print("Total records:", total)
    print("Invalid records:", invalid_rows)

    print("\nTHROTTLE DISTRIBUTION")

    for value, count in sorted(throttle_counts.items()):
        print(f"{value} us : {count} records")

    print("\nOPERATING CONDITIONS")

    for condition, count in condition_counts.items():
        print(f"{condition}: {count}")

    print("\nSENSOR QUALITY")

    for field in SENSOR_FIELDS:
        print(f"{field}: {missing[field]} missing")

    print("\nRPM VALIDATION")
    print("Nonzero RPM records:", nonzero_rpm)

    print("\nVIBRATION VALIDATION")
    print("Active vibration records:", active_vibration)
    print("Motor-off records:", stop_records)
    print("Motor-off vibration-active records:", stop_vibration)

    print("\nTIMESTAMP VALIDATION")
    print("Duplicate/non-increasing timestamps:",
          duplicate_timestamps)

    print("\nVALIDATION SUMMARY")

    if invalid_rows == 0:
        print("CSV structure: PASS")
    else:
        print("CSV structure: REVIEW REQUIRED")

    if nonzero_rpm == 0:
        print("RPM: REVIEW SENSOR CALIBRATION")

    if stop_vibration > 0:
        print("Vibration: REVIEW MOTOR-OFF BASELINE")

    print("\nValidation completed.")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print(
            "Usage: python3 scripts/data_validator.py "
            "path/to/file.csv"
        )
    else:
        validate_dataset(sys.argv[1])
