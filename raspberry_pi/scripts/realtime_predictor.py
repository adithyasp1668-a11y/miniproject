
import csv
import json
import sys
import threading
from pathlib import Path
from datetime import datetime
from collections import deque

import serial
import joblib
import pandas as pd
import numpy as np

# =========================================
# 1. CONFIGURATION
# =========================================

SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

BASE = Path(".")
MODEL_DIR = BASE / "models"
CONFIG_FILE = BASE / "data/prepared/model_config.json"

OUTPUT_DIR = BASE / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "live_predictions.csv"

WINDOW_SIZE = 5

SERIAL_COLUMNS = [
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

# =========================================
# 2. LOAD MODEL CONFIGURATION
# =========================================

with open(CONFIG_FILE) as file:
    config = json.load(file)

FEATURES = config["input_features"]

print("\nBLDC REAL-TIME PREDICTIVE MAINTENANCE")
print("=" * 50)

# =========================================
# 3. LOAD TRAINED MODELS
# =========================================

print("\nLoading trained models...")

fault_model = joblib.load(
    MODEL_DIR / "fault_classification.joblib"
)

health_model = joblib.load(
    MODEL_DIR / "health_classification.joblib"
)

rul_model = joblib.load(
    MODEL_DIR / "rul_regression.joblib"
)

print("Fault model loaded.")
print("Health model loaded.")
print("RUL model loaded.")

# =========================================
# 4. VERIFY MODEL FEATURES
# =========================================

for name, model in [
    ("Fault", fault_model),
    ("Health", health_model),
    ("RUL", rul_model)
]:

    count = model.n_features_in_

    if count != len(FEATURES):
        raise ValueError(
            f"{name} model expects {count} features, "
            f"but configuration has {len(FEATURES)}"
        )

print("\nModel input features verified:", len(FEATURES))

# =========================================
# 5. ROLLING WINDOW FEATURE ENGINEERING
# =========================================

class FeatureBuilder:

    def __init__(self):

        self.windows = {
            "rpm": deque(maxlen=WINDOW_SIZE),
            "motor_temp_C": deque(maxlen=WINDOW_SIZE),
            "vibration_events_1s": deque(maxlen=WINDOW_SIZE),
            "audio_rms": deque(maxlen=WINDOW_SIZE)
        }

    def get_statistics(self, column, value):

        self.windows[column].append(value)

        values = np.array(
            [
                v for v in self.windows[column]
                if np.isfinite(v)
            ],
            dtype=float
        )

        if len(values) == 0:
            return np.nan, np.nan

        mean = float(np.mean(values))

        # pandas rolling.std() uses sample standard deviation.
        std = (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        )

        return mean, std

    def build(self, row):

        features = dict(row)

        # Derived features
        features["temperature_difference"] = (
            row["motor_temp_C"] - row["ambient_temp_C"]
            if np.isfinite(row["motor_temp_C"])
            and np.isfinite(row["ambient_temp_C"])
            else np.nan
        )

        if np.isfinite(row["audio_rms"]) and np.isfinite(
            row["vibration_events_1s"]
        ):
            features["audio_to_vibration"] = (
                row["audio_rms"] /
                (row["vibration_events_1s"] + 1)
            )
        else:
            features["audio_to_vibration"] = np.nan

        features["vibration_rate"] = (
            row["vibration_events_1s"]
        )

        if (
            np.isfinite(row["rpm"])
            and np.isfinite(row["throttle_us"])
            and row["throttle_us"] != 0
        ):
            features["rpm_per_throttle"] = (
                row["rpm"] / row["throttle_us"]
            )
        else:
            features["rpm_per_throttle"] = np.nan

        # Rolling features
        rolling_columns = [
            "rpm",
            "motor_temp_C",
            "vibration_events_1s",
            "audio_rms"
        ]

        for column in rolling_columns:

            mean, std = self.get_statistics(
                column,
                row[column]
            )

            features[f"{column}_rolling_mean"] = mean
            features[f"{column}_rolling_std"] = std

        # Match the exact trained model input order.
        missing = [
            col for col in FEATURES
            if col not in features
        ]

        if missing:
            raise ValueError(
                f"Missing model features: {missing}"
            )

        return pd.DataFrame(
            [[features[col] for col in FEATURES]],
            columns=FEATURES
        )

# =========================================
# 6. PARSE ESP32 SERIAL DATA
# =========================================

def parse_number(value, integer=False):

    value = value.strip()

    if value.upper() in ("NA", ""):
        return np.nan

    number = float(value)

    return int(number) if integer else number


def parse_serial_line(line):

    values = line.strip().split(",")

    if len(values) != len(SERIAL_COLUMNS):
        return None

    if values[0] == "uptime_ms":
        return None

    integer_columns = {
        "uptime_ms",
        "throttle_us",
        "pulses_1s",
        "vibration_active",
        "vibration_events_1s",
        "vibration_events_total",
        "audio_peak",
        "mic_ready"
    }

    row = {}

    try:

        for column, value in zip(SERIAL_COLUMNS, values):

            if column == "operating_condition":
                row[column] = value.strip()

            else:
                row[column] = parse_number(
                    value,
                    column in integer_columns
                )

    except (ValueError, OverflowError):
        return None

    return row

# =========================================
# 7. RASPBERRY PI MOTOR COMMANDS
# =========================================

def motor_control(esp32, stop_event):

    commands = {
        "0": 1000,
        "1": 1050,
        "2": 1100,
        "3": 1150,
        "4": 1200
    }

    print("\nMOTOR COMMAND INTERFACE")
    print("-----------------------")
    print("0 = Stop (1000 us)")
    print("1 = Low speed (1050 us)")
    print("2 = Low speed (1100 us)")
    print("3 = Medium (1150 us)")
    print("4 = Medium (1200 us)")

    print("\nEnter command and press ENTER.")

    while not stop_event.is_set():

        command = sys.stdin.readline()

        if not command:
            return

        command = command.strip()

        if command not in commands:
            print("Invalid command.")
            continue

        try:

            esp32.write(command.encode("ascii") + b"\n")

            print(
                f"COMMAND SENT: {command} | "
                f"Throttle: {commands[command]} us"
            )

        except (serial.SerialException, OSError) as error:

            print("Motor command error:", error)
            return

# =========================================
# 8. MAIN REAL-TIME PREDICTION
# =========================================

def main():

    print("\nExperimental synthetic-model inference.")
    print("RPM calibration is still pending.")
    print("Vibration baseline is still unverified.")
    print("Predictions are NOT validated for real motor faults or RUL.")

    print("\nOutput file:", OUTPUT_FILE)

    feature_builder = FeatureBuilder()

    stop_event = threading.Event()

    output_columns = (
        ["received_at"]
        + SERIAL_COLUMNS
        + [
            "predicted_fault",
            "predicted_health",
            "predicted_rul_seconds",
            "prediction_note"
        ]
    )

    records = 0

    try:

        with serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=2,
            write_timeout=2
        ) as esp32:

            print("\nESP32 connected:", SERIAL_PORT)

            command_thread = threading.Thread(
                target=motor_control,
                args=(esp32, stop_event),
                daemon=True
            )

            command_thread.start()

            with OUTPUT_FILE.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=output_columns
                )

                writer.writeheader()
                file.flush()

                print("\nReal-time prediction started.")
                print("Waiting for ESP32 sensor records...\n")

                try:

                    while True:

                        raw = esp32.readline()

                        if not raw:
                            continue

                        line = raw.decode(
                            "utf-8",
                            errors="replace"
                        ).strip()

                        if not line:
                            continue

                        row = parse_serial_line(line)

                        if row is None:
                            continue

                        # Create 25 model input features
                        X = feature_builder.build(row)

                        # Three model predictions
                        predicted_fault = fault_model.predict(X)[0]

                        predicted_health = health_model.predict(X)[0]

                        predicted_rul = float(
                            rul_model.predict(X)[0]
                        )

                        note = (
                            "SYNTHETIC_MODEL_ONLY;"
                            "RPM_NOT_CALIBRATED;"
                            "VIBRATION_BASELINE_UNVERIFIED"
                        )

                        # Save live readings and predictions
                        result = {
                            "received_at": datetime.now()
                            .astimezone()
                            .isoformat(timespec="seconds"),

                            **row,

                            "predicted_fault": predicted_fault,

                            "predicted_health": predicted_health,

                            "predicted_rul_seconds": round(
                                predicted_rul, 2
                            ),

                            "prediction_note": note
                        }

                        writer.writerow(result)
                        file.flush()

                        records += 1

                        print(
                            f"[{records}] "
                            f"RPM={row['rpm']} | "
                            f"Temp={row['motor_temp_C']} C | "
                            f"Vibration={row['vibration_active']} | "
                            f"Fault={predicted_fault} | "
                            f"Health={predicted_health} | "
                            f"RUL={predicted_rul:.1f} sec "
                            "(synthetic model)"
                        )

                except KeyboardInterrupt:

                    print("\nPrediction stopped.")

                finally:

                    stop_event.set()

                    # Send minimum throttle when stopping the application.
                    try:
                        esp32.write(b"0\n")
                        print("Stop command sent to ESC.")
                    except (serial.SerialException, OSError):
                        pass

    except serial.SerialException as error:

        print("\nSerial communication error:", error)

    except OSError as error:

        print("\nFile error:", error)

    except Exception as error:

        print("\nPrediction error:", error)
        raise

    print("\n================================")
    print("REAL-TIME PREDICTION FINISHED")
    print("Records processed:", records)
    print("Saved:", OUTPUT_FILE)
    print("================================")


if __name__ == "__main__":
    main()
