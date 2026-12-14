
import csv
import sys
import threading
from pathlib import Path

import serial
from serial import SerialException

# ESP32 configuration
SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

HEADER = [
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


def motor_control(esp32, stop_event):

    commands = {
        "0": 1000,
        "1": 1050,
        "2": 1100,
        "3": 1150,
        "4": 1200
    }

    print("\n================================")
    print("   RASPBERRY PI MOTOR CONTROL")
    print("================================")
    print("0 = Stop       (1000 us)")
    print("1 = Low speed  (1050 us)")
    print("2 = Low speed  (1100 us)")
    print("3 = Medium     (1150 us)")
    print("4 = Medium     (1200 us)")
    print("--------------------------------")
    print("Enter command and press ENTER.")
    print("--------------------------------\n")

    while not stop_event.is_set():

        try:
            command = sys.stdin.readline()

            if not command:
                return

            command = command.strip()

            if command not in commands:
                print("Invalid command. Use 0, 1, 2, 3 or 4.")
                continue

            esp32.write(command.encode("ascii") + b"\n")

            print(
                "COMMAND SENT:",
                command,
                "| Throttle:",
                commands[command],
                "us"
            )

        except (SerialException, OSError) as error:
            print("Command transmission error:", error)
            return


def main():

    if len(sys.argv) != 2:
        print("Usage:")
        print("python3 scripts/serial_logger.py data/file.csv")
        return

    output_file = Path(sys.argv[1])
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print("\nBLDC PREDICTIVE MAINTENANCE SYSTEM")
    print("----------------------------------")
    print("Port:", SERIAL_PORT)
    print("Baud rate:", BAUD_RATE)
    print("CSV file:", output_file)

    stop_event = threading.Event()

    try:

        with serial.Serial(
            SERIAL_PORT,
            BAUD_RATE,
            timeout=2,
            write_timeout=2
        ) as esp32:

            print("\nESP32 connected successfully!")

            # The logger does not depend on receiving
            # the header from ESP32.
            # It writes the known firmware header itself.

            command_thread = threading.Thread(
                target=motor_control,
                args=(esp32, stop_event),
                daemon=True
            )

            command_thread.start()

            records = 0

            with output_file.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                # Write header immediately
                writer.writerow(HEADER)
                file.flush()

                print("CSV header written successfully.")
                print("Collecting ESP32 sensor data...\n")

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

                        # Ignore repeated header
                        if line == ",".join(HEADER):
                            continue

                        values = line.split(",")

                        # Accept only valid 14-column rows
                        if len(values) != len(HEADER):
                            print("Invalid row skipped:", repr(line))
                            continue

                        writer.writerow(values)

                        records += 1

                        # Save each record
                        file.flush()

                        if records % 10 == 0:

                            print(
                                f"Records: {records} | "
                                f"RPM: {values[2]} | "
                                f"Motor Temp: {values[7]} C | "
                                f"Condition: {values[13]}"
                            )

                except KeyboardInterrupt:
                    print("\nRecording stopped.")

                finally:
                    stop_event.set()

            print("\n----------------------------------")
            print("TOTAL RECORDS:", records)
            print("CSV SAVED:", output_file)
            print("----------------------------------")

    except SerialException as error:
        print("Serial error:", error)

    except OSError as error:
        print("File error:", error)


if __name__ == "__main__":
    main()
