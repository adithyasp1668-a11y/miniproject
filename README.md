# BLDC Motor Predictive Maintenance System Using ESP32, Raspberry Pi 4 and Machine Learning

## 1. Project Overview

The **BLDC Motor Predictive Maintenance System** is an Edge-AI-based condition monitoring and predictive maintenance prototype developed to monitor the operating condition of a Brushless DC (BLDC) motor.

The system collects motor operating data using multiple sensors, processes the readings through an ESP32 microcontroller, and transfers the sensor data to a Raspberry Pi 4 for data logging, machine learning inference, and visualization.

The machine learning system predicts:

- Motor fault category.
- Motor health condition.
- Estimated Remaining Useful Life (RUL).

A Streamlit web dashboard displays live sensor measurements and experimental machine learning predictions.

The project uses a self-generated synthetic dataset for developing and evaluating the machine learning pipeline. Real hardware data is collected separately for testing and future model validation.

### Main Objectives

1. Monitor BLDC motor speed in RPM.
2. Monitor motor surface temperature.
3. Detect vibration events.
4. Monitor motor acoustic behaviour using a digital microphone.
5. Collect ambient temperature and humidity.
6. Transfer sensor data from ESP32 to Raspberry Pi.
7. Store sensor measurements in CSV format.
8. Develop a synthetic dataset for machine learning.
9. Train machine learning models for fault classification, health classification and RUL regression.
10. Display live sensor measurements and experimental predictions through a web dashboard.

---

## 2. Project Architecture

The system consists of five major stages:

1. Sensor data acquisition.
2. ESP32 processing and motor control.
3. Raspberry Pi communication and data logging.
4. Machine learning prediction.
5. Web dashboard visualization.

### System Data Flow


                 BLDC MOTOR
                     |
             ESC + 3S LiPo Battery
                     |
          -------------------------
          |          |            |
       RPM Sensor  Vibration    Microphone
                    Sensor       INMP441
          |          |            |
          -------------------------
                     |
              Temperature Sensors
                DS18B20 + DHT11
                     |
                     |
                   ESP32
                     |
              USB Serial (USB)
                  115200 Baud
                     |
                     |
               RASPBERRY PI 4
                     |
          -------------------------
          |           |           |
       Data        Feature      Machine
       Logging     Engineering  Learning
          |           |           |
          -------------------------
                     |
              ML Predictions
                     |
              Streamlit Dashboard
                     |
          -------------------------
          |           |           |
       Motor       Health       RUL
       Fault       Status      Estimate
       Category


### Hardware and Software Responsibilities

| Component | Responsibility |
|---|---|
| BLDC Motor | Motor under monitoring |
| ESC | Controls BLDC motor speed |
| Sensors | Collect operating measurements |
| ESP32 | Sensor acquisition, ESC control and serial transmission |
| Raspberry Pi 4 | Data logging, feature engineering and ML inference |
| Python | Data processing and model development |
| Scikit-learn | Machine learning |
| Joblib | Model saving and loading |
| Streamlit | Web dashboard |
| GitHub | Source code and project version control |

---

## 3. Hardware Components

The following hardware is used in the prototype.

| Sl. No. | Component | Specification / Purpose |
|---|---|---|
| 1 | BLDC Motor | 1400 KV |
| 2 | ESC | SimonK 30A |
| 3 | Battery | 3S LiPo, 11.1 V |
| 4 | Microcontroller | ESP32 Dev Module |
| 5 | Edge Computer | Raspberry Pi 4, 4 GB RAM |
| 6 | RPM Sensor | LM393 speed sensor |
| 7 | Vibration Sensor | HW-072 digital vibration sensor |
| 8 | Temperature Sensor | DS18B20 |
| 9 | Temperature and Humidity Sensor | DHT11 |
| 10 | Microphone | INMP441 I2S digital microphone |
| 11 | USB Cable | ESP32 to Raspberry Pi communication |
| 12 | Motor Power Supply | 3S LiPo battery |

---

## 4. Sensor Functions and Measurement Units

### 4.1 LM393 RPM Sensor

**Purpose:** Measures the rotational speed of the BLDC motor.

- Output: Digital pulses.
- Measured parameter: Motor speed.
- Unit: RPM (Revolutions Per Minute).
- ESP32 pin: GPIO 27.
- Detection method: Interrupt-based pulse counting.

RPM is calculated using:


RPM = (Number of Pulses × 60)
      / (Pulses Per Revolution × Time in Seconds)


The current firmware uses:

```cpp
const uint16_t PULSES_PER_REV = 1;
```

This is a placeholder and must be calibrated against the actual sensor arrangement before RPM measurements are treated as accurate.

### 4.2 HW-072 Vibration Sensor

**Purpose:** Detects vibration events produced by the motor.

- Output: Digital HIGH/LOW.
- Unit: Digital state and event count.
- ESP32 pin: GPIO 25.
- LOW: No vibration detected.
- HIGH: Vibration detected.
- Detection method: Rising-edge interrupt.
- Debounce interval: 5000 microseconds.

The HW-072 is a digital threshold-based vibration detection module. It does not directly measure vibration acceleration in g or vibration velocity in mm/s.

### 4.3 DS18B20 Temperature Sensor

**Purpose:** Measures the external surface temperature of the motor.

- Measurement: Motor surface temperature.
- Unit: Degrees Celsius (°C).
- ESP32 pin: GPIO 19.
- Communication: OneWire.
- Resolution: 12-bit configuration.
- Conversion time: Up to 750 milliseconds.

A 4.7 kΩ pull-up resistor is used between the DATA line and 3.3 V.

### 4.4 DHT11 Temperature and Humidity Sensor

**Purpose:** Monitors surrounding environmental conditions.

It measures:

- Ambient temperature in °C.
- Relative humidity in %RH.

ESP32 pin: GPIO 23.

The firmware reads the DHT11 approximately once every two seconds.

### 4.5 INMP441 Digital Microphone

**Purpose:** Captures sound produced by the operating BLDC motor.

- Communication: I2S.
- Sampling frequency: 16,000 samples/second.
- Sampling rate: 16 kHz.
- Sample format: 32-bit input.
- Output features: Audio RMS and audio peak.
- ESP32 data pin: GPIO 34.

The firmware calculates:

**Audio RMS:** Represents the average signal energy over the acquired sample window.

**Audio Peak:** Represents the maximum absolute sample magnitude in the acquired window.

These values are digital signal counts, not calibrated sound pressure levels in dB.

---

## 5. ESP32 Pin Connections

The following pin configuration is used in the ESP32 firmware.

| Component | Sensor Pin | ESP32 GPIO |
|---|---|---|
| ESC | Signal | GPIO 18 |
| LM393 RPM Sensor | Digital Output | GPIO 27 |
| HW-072 | Digital Output | GPIO 25 |
| DS18B20 | DATA | GPIO 19 |
| DHT11 | DATA | GPIO 23 |
| INMP441 | BCLK / SCK | GPIO 32 |
| INMP441 | WS / LRCLK | GPIO 33 |
| INMP441 | SD / Data | GPIO 34 |

### Important Wiring Notes

- Connect the ESP32 ground and ESC signal ground together.
- Use the correct power supply for each sensor.
- Use a 4.7 kΩ pull-up resistor for DS18B20 DATA.
- Keep ESP32 input signals within the 3.3 V GPIO limit.
- Check the INMP441 left/right channel selection against the actual wiring.
- Do not power the BLDC motor through the Raspberry Pi USB port.
- Do not connect the ESC BEC red wire to ESP32 without checking the power arrangement.

---

## 6. ESP32 Firmware

The Arduino IDE firmware performs sensor acquisition, motor control and data transmission.

### Main Firmware Responsibilities

1. Initialize ESP32 GPIO pins.
2. Initialize ESC communication.
3. Read motor speed sensor pulses.
4. Read vibration sensor state.
5. Count vibration events.
6. Read DS18B20 temperature.
7. Read DHT11 temperature and humidity.
8. Acquire microphone samples through I2S.
9. Calculate audio RMS and peak values.
10. Send sensor readings to Raspberry Pi through serial communication.

### Motor Throttle Commands

The firmware supports the following serial commands:

| Serial Command | ESC Throttle | Operating Condition |
|---|---:|---|
| 0 | 1000 µs | STOP_COMMAND |
| 1 | 1050 µs | NOMINAL_RUN |
| 2 | 1100 µs | NOMINAL_RUN |
| 3 | 1150 µs | NOMINAL_RUN |
| 4 | 1200 µs | NOMINAL_RUN |

The firmware initializes the ESC at 1000 µs.

These are configured test commands, not guaranteed motor speeds. Actual motor RPM depends on the motor, ESC, battery, load and calibration.

### Serial Communication

- Baud rate: 115200.
- Communication: USB Serial.
- Reporting interval: Approximately one second.
- Data format: CSV.

### ESP32 CSV Output Fields

The firmware sends the following 14 columns:

```csv
uptime_ms,throttle_us,rpm,pulses_1s,vibration_active,vibration_events_1s,vibration_events_total,motor_temp_C,ambient_temp_C,humidity_pct,audio_rms,audio_peak,mic_ready,operating_condition
```

| Column | Description | Unit |
|---|---|---|
| uptime_ms | ESP32 uptime | Milliseconds |
| throttle_us | ESC throttle command | Microseconds |
| rpm | Motor rotational speed | RPM |
| pulses_1s | RPM pulses in the latest interval | Pulses |
| vibration_active | Current vibration state | 0 or 1 |
| vibration_events_1s | Vibration events in the reporting interval | Events per interval |
| vibration_events_total | Total vibration events since boot | Count |
| motor_temp_C | Motor surface temperature | °C |
| ambient_temp_C | Ambient temperature | °C |
| humidity_pct | Relative humidity | %RH |
| audio_rms | Audio RMS signal feature | Digital counts |
| audio_peak | Audio peak signal feature | Digital counts |
| mic_ready | Microphone initialization status | 0 or 1 |
| operating_condition | Motor command label | Text |

---

## 7. Raspberry Pi 4 Software Architecture

The Raspberry Pi 4 performs the main data processing and machine learning operations.

### Responsibilities

- Receive serial sensor data from ESP32.
- Store sensor readings as CSV files.
- Validate collected data.
- Prepare datasets.
- Extract additional features.
- Train machine learning models.
- Evaluate model performance.
- Run real-time predictions.
- Host the Streamlit dashboard.

### Communication Configuration

| Parameter | Configuration |
|---|---|
| Device | Raspberry Pi 4, 4 GB |
| Serial Port | `/dev/ttyUSB0` |
| Baud Rate | 115200 |
| Communication | USB Serial |
| Programming Language | Python |
| Dashboard | Streamlit |

---

## 8. Project Folder Structure

The repository is organized into two main parts: ESP32 firmware and Raspberry Pi software.

```text
miniproject/
│
├── README.md
├── .gitignore
│
├── firmware/
│   └── BLDC_Predictive_Maintenance_ESP32.ino
│
└── raspberry_pi/
    │
    ├── dashboard/
    │   └── app.py
    │
    ├── scripts/
    │   ├── serial_logger.py
    │   ├── data_validator.py
    │   ├── dataset_quality_check.py
    │   ├── run_integrity_check.py
    │   ├── feature_engineering.py
    │   ├── prepare_dataset.py
    │   ├── model_config.py
    │   ├── train_models.py
    │   ├── test_predictions.py
    │   ├── evaluate_models.py
    │   └── realtime_predictor.py
    │
    ├── data/
    │   │
    │   ├── synthetic/
    │   │   ├── bldc_synthetic_sensor_dataset.csv
    │   │   └── bldc_engineered_dataset.csv
    │   │
    │   ├── prepared/
    │   │   ├── train.csv
    │   │   ├── test.csv
    │   │   ├── model_config.json
    │   │   └── split_summary.txt
    │   │
    │   └── raw/
    │       └── diagnostic/
    │           └── Actual ESP32 test CSV files
    │
    ├── models/
    │   ├── fault_classification.joblib
    │   ├── health_classification.joblib
    │   ├── rul_regression.joblib
    │   └── evaluation_results.json
    │
    └── results/
        ├── evaluation_summary.json
        ├── live_predictions.csv
        ├── fault_confusion_matrix.png
        ├── health_confusion_matrix.png
        ├── rul_prediction.png
        ├── fault_feature_importance.png
        ├── health_feature_importance.png
        └── rul_feature_importance.png
```

The exact files present in the repository may vary according to the latest data collection and model-training runs.

---

## 9. Python Scripts and Their Functions

### 9.1 serial_logger.py

Purpose:

- Opens the ESP32 serial port.
- Reads the 14-column CSV stream.
- Saves sensor readings to CSV.
- Supports throttle commands through the serial interface.

Example:

```bash
python scripts/serial_logger.py data/raw/diagnostic/live_test.csv
```

Each experiment should use a different CSV filename so previous recordings are not overwritten.

### 9.2 data_validator.py

Purpose:

- Checks CSV structure.
- Checks missing sensor values.
- Detects invalid records.
- Checks RPM readings.
- Checks vibration activity.
- Validates timestamp progression.

Command:

```bash
python scripts/data_validator.py data/raw/diagnostic/live_test.csv
```

### 9.3 dataset_quality_check.py

Purpose:

- Checks synthetic dataset integrity.
- Checks missing and infinite values.
- Checks duplicate records.
- Reviews sensor value ranges.
- Checks target distributions.

### 9.4 run_integrity_check.py

Purpose:

- Checks records within each run.
- Verifies fault labels.
- Verifies health labels.
- Checks RUL progression.
- Checks run-level data consistency.

### 9.5 feature_engineering.py

Purpose:

Creates additional numerical features from the raw synthetic sensor dataset.

The following features are generated:

**Temperature Difference**

```text
temperature_difference =
motor_temp_C - ambient_temp_C
```

**Audio to Vibration Ratio**

```text
audio_to_vibration =
audio_rms / (vibration_events_1s + 1)
```

**Vibration Rate**

```text
vibration_rate = vibration_events_1s
```

**RPM per Throttle**

```text
rpm_per_throttle = rpm / throttle_us
```

The implementation handles zero throttle values as missing values.

**Rolling Features**

Rolling mean and rolling standard deviation are generated using a five-sample window for:

- RPM.
- Motor temperature.
- Vibration events.
- Audio RMS.

These rolling features are calculated within each run.

Command:

```bash
python scripts/feature_engineering.py
```

Output:

```text
data/synthetic/bldc_engineered_dataset.csv
```

### 9.6 prepare_dataset.py

Purpose:

- Loads the engineered dataset.
- Groups samples by run ID.
- Splits complete runs into training and testing sets.
- Prevents samples from the same run appearing in both sets.

The project uses GroupShuffleSplit.

Command:

```bash
python scripts/prepare_dataset.py
```

### 9.7 model_config.py

Purpose:

- Defines model input features.
- Defines target variables.
- Checks required columns.
- Generates the model configuration file.

Output:

```text
data/prepared/model_config.json
```

Model targets:

```text
fault_type
health_status
rul_seconds
```

### 9.8 train_models.py

Purpose:

- Loads prepared training data.
- Builds preprocessing pipelines.
- Trains Random Forest models.
- Saves the trained model pipelines.

Three separate models are trained:

1. Fault Classification.
2. Health Classification.
3. Remaining Useful Life Regression.

Command:

```bash
python scripts/train_models.py
```

### 9.9 test_predictions.py

Purpose:

- Loads the trained models.
- Uses held-out test records.
- Compares actual and predicted outputs.

Command:

```bash
python scripts/test_predictions.py
```

### 9.10 evaluate_models.py

Purpose:

- Calculates classification metrics.
- Generates confusion matrices.
- Calculates RUL regression metrics.
- Generates feature importance plots.
- Saves evaluation summaries.

Command:

```bash
python scripts/evaluate_models.py
```

### 9.11 realtime_predictor.py

Purpose:

- Opens the ESP32 serial port.
- Reads live sensor data.
- Parses the 14-column sensor stream.
- Creates the required model input features.
- Loads the three saved model pipelines.
- Predicts fault category.
- Predicts motor health status.
- Estimates remaining useful life.
- Writes live measurements and predictions to a CSV file.

Command:

```bash
python scripts/realtime_predictor.py
```

Output:

```text
results/live_predictions.csv
```

---

## 10. Synthetic Dataset Development

A self-generated synthetic dataset was created for machine learning development.

No external sensor dataset was used as the input for this synthetic dataset.

### Dataset Information

| Parameter | Value |
|---|---:|
| Dataset Name | bldc_synthetic_sensor_dataset.csv |
| Total Records | 12,000 |
| Original Columns | 20 |
| Simulated Runs | 60 |
| Fault Categories | 5 |
| Records per Fault Category | 2,400 |
| Engineered Dataset Columns | 32 |
| Training Records | 9,600 |
| Testing Records | 2,400 |

### Fault Categories

The dataset contains five fault categories:

1. Healthy.
2. Imbalance.
3. Misalignment.
4. Bearing Wear.
5. Overheating.

Each fault category contains 2,400 synthetic records.

### Health Categories

The health classification model uses four categories.

| Health Status | Number of Records | Description |
|---|---:|---|
| Healthy | 2,400 | Normal simulated motor condition |
| Degraded | 3,360 | Simulated early degradation |
| Warning | 3,840 | Simulated increased degradation |
| Critical | 2,400 | Simulated severe degradation |

### Dataset Variables

The dataset contains the following measurements and labels:

- Motor RPM.
- RPM pulses.
- Vibration activity.
- Vibration events per interval.
- Cumulative vibration events.
- Motor temperature.
- Ambient temperature.
- Humidity.
- Audio RMS.
- Audio peak.
- Throttle command.
- Operating condition.
- Run ID.
- Sample index.
- Degradation index.
- Fault type.
- Health status.
- Remaining useful life.

### Observed Synthetic Value Ranges by Health Status

The following ranges were observed in the generated dataset. They are descriptive ranges, not independently validated physical alarm limits.

| Parameter | Healthy | Degraded | Warning | Critical |
|---|---:|---:|---:|---:|
| Motor Temperature (°C) | 23.04–38.48 | 27.52–68.61 | 29.30–88.65 | 30.97–99.71 |
| RPM | 0–7680 | 0–7680 | 0–7500 | 0–7440 |
| Vibration Events per Interval | 0–3 | 0–13 | 0–18 | 0–23 |
| Audio RMS | 14.44–73.44 | 24.86–202.16 | 27.96–250.78 | 36.27–313.69 |
| Audio Peak | 22–212 | 46–586 | 50–767 | 78–897 |
| Degradation Index | 0–0.0800 | 0–0.3467 | 0.3518–0.7487 | 0.7538–1.0000 |
| RUL (seconds) | 3600 | 1176–1800 | 452–1167 | 0–443 |

**Important:** These ranges belong to the synthetic records. They must not be treated as fixed hardware fault thresholds. Some sensor ranges overlap between health categories. RPM also depends on throttle and sensor calibration.

---

## 11. Dataset Preparation and Train-Test Split

To reduce data leakage, the dataset is split by complete motor simulation runs rather than randomly splitting individual rows.

### Dataset Split

| Dataset | Records | Runs |
|---|---:|---:|
| Training Set | 9,600 | 48 |
| Testing Set | 2,400 | 12 |
| Total | 12,000 | 60 |

There are zero overlapping run IDs between the training and test sets.

The model configuration uses 25 input features, including numerical sensor and engineered features and the categorical `operating_condition` feature.

---

## 12. Machine Learning Models

Three independent Random Forest pipelines are developed.

### 12.1 Fault Classification Model

Purpose:

Predicts the fault category of the motor.

Possible outputs:

- Healthy.
- Imbalance.
- Misalignment.
- Bearing Wear.
- Overheating.

Model file:

```text
models/fault_classification.joblib
```

Reported synthetic test accuracy:

**94.21%**

### 12.2 Health Classification Model

Purpose:

Predicts the health status of the motor.

Possible outputs:

- Healthy.
- Degraded.
- Warning.
- Critical.

Model file:

```text
models/health_classification.joblib
```

Reported synthetic test accuracy:

**97.13%**

### 12.3 Remaining Useful Life Regression Model

Purpose:

Estimates the Remaining Useful Life target in the synthetic dataset.

Output:

```text
rul_seconds
```

Model file:

```text
models/rul_regression.joblib
```

Reported synthetic test results:

| Evaluation Metric | Value |
|---|---:|
| Mean Absolute Error (MAE) | 28.09 seconds |
| Root Mean Square Error (RMSE) | 61.99 seconds |
| R² Score | 0.9969 |

RUL is stored internally in seconds. For dashboard presentation, it can be converted into minutes using:

```python
rul_minutes = rul_seconds / 60
```

### Model Training Configuration

The training implementation uses:

- Random Forest algorithms.
- 200 estimators.
- Maximum tree depth of 15.
- Minimum samples split of 5.
- Class weighting for the classification models.
- Numerical median imputation.
- Categorical most-frequent imputation.
- One-hot encoding for categorical variables.
- Joblib for model serialization.

The saved Joblib pipelines include the preprocessing and fitted model components.

### Important Model Evaluation Note

The reported accuracy, MAE, RMSE and R² values come from the synthetic held-out test dataset.

They do not establish real-world BLDC motor fault-detection accuracy or measured remaining motor life.

Real sensor data with reliable labels and controlled operating conditions is required for real-world validation.

---

## 13. Real-Time Machine Learning Prediction

The real-time prediction pipeline connects ESP32 sensor acquisition to the saved machine learning models.

### Working Process

1. ESP32 reads the connected sensors.
2. Sensor data is transmitted through USB serial.
3. Raspberry Pi receives the serial stream.
4. The Python predictor parses sensor readings.
5. The predictor prepares the required model input features.
6. The three saved ML models are loaded.
7. Fault classification is performed.
8. Health classification is performed.
9. RUL is estimated.
10. Sensor measurements and prediction outputs are stored in CSV format.

### Real-Time Output File

```text
results/live_predictions.csv
```

This file is used by the Streamlit dashboard to display recent sensor readings and model predictions.

---

## 14. Streamlit Web Dashboard

The project uses Streamlit to create a live monitoring interface.

The dashboard reads data from:

```text
results/live_predictions.csv
```

### Dashboard Features

#### A. Live Sensor Monitoring

Displays:

- Motor RPM.
- Motor temperature.
- Vibration status.
- Audio RMS.
- Audio peak.
- ESC throttle.
- Humidity.
- RPM pulses.

#### B. Experimental ML Predictions

Displays:

- Predicted fault category.
- Predicted motor health.
- Predicted remaining useful life.

#### C. Live Sensor Graphs

Displays sensor trends over time, such as:

- RPM.
- Motor temperature.
- Vibration.
- Audio RMS.
- Other recorded sensor readings.

#### D. Prediction History

Displays recent prediction records and allows the live prediction CSV to be downloaded.

### Start the Dashboard

```bash
cd ~/miniproject/raspberry_pi
source .venv/bin/activate

streamlit run dashboard/app.py \
--server.address 0.0.0.0 \
--server.port 8501
```

Open the Raspberry Pi IP address from a browser on the same reachable network:

```text
http://RASPBERRY_PI_IP:8501
```

Replace `RASPBERRY_PI_IP` with the actual Raspberry Pi IP address.

---

## 15. Software Requirements

### Hardware Software

- Arduino IDE.
- ESP32 board support package.
- ESP32Servo library.
- OneWire library.
- DallasTemperature library.
- DHT sensor library.
- ESP32 I2S driver support.

### Raspberry Pi Software

- Raspberry Pi OS or compatible Linux environment.
- Python 3.
- NumPy.
- Pandas.
- Scikit-learn.
- Joblib.
- PySerial.
- Streamlit.
- Plotly.

---

## 16. Raspberry Pi Installation

### Step 1: Update the Raspberry Pi

```bash
sudo apt update
sudo apt upgrade -y
```

### Step 2: Install Python and Git

```bash
sudo apt install python3 python3-pip python3-venv git -y
```

### Step 3: Navigate to the Project

```bash
cd ~/miniproject/raspberry_pi
```

### Step 4: Create a Python Virtual Environment

```bash
python3 -m venv .venv
```

### Step 5: Activate the Environment

```bash
source .venv/bin/activate
```

### Step 6: Install Required Packages

```bash
python -m pip install --upgrade pip

python -m pip install \
numpy \
pandas \
scikit-learn \
joblib \
pyserial \
streamlit \
plotly
```

### Step 7: Verify Installed Packages

```bash
python -c "import numpy, pandas, sklearn, joblib, serial, streamlit, plotly; print('All packages installed successfully')"
```

---

## 17. How to Run the Project

### Step 1: Upload ESP32 Firmware

1. Open Arduino IDE.
2. Open `BLDC_Predictive_Maintenance_ESP32.ino`.
3. Connect ESP32 through USB.
4. Select the correct ESP32 board and COM port.
5. Compile the code.
6. Upload the firmware.

### Step 2: Connect ESP32 to Raspberry Pi

Connect the ESP32 to Raspberry Pi using USB.

Check the serial device:

```bash
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
```

The configured device is:

```text
/dev/ttyUSB0
```

### Step 3: Activate the Python Environment

```bash
cd ~/miniproject/raspberry_pi
source .venv/bin/activate
```

### Step 4: Start Real-Time Prediction

Run:

```bash
python scripts/realtime_predictor.py
```

This process receives sensor data, executes machine learning predictions and updates:

```text
results/live_predictions.csv
```

### Step 5: Start the Dashboard

Open a second Raspberry Pi terminal.

Run:

```bash
cd ~/miniproject/raspberry_pi
source .venv/bin/activate

streamlit run dashboard/app.py \
--server.address 0.0.0.0 \
--server.port 8501
```

### Step 6: Open the Dashboard

Open the Raspberry Pi IP address in a browser:

```text
http://RASPBERRY_PI_IP:8501
```

### Important Serial Port Note

Do not run `serial_logger.py` and `realtime_predictor.py` simultaneously using the same serial device. Both programs require access to the ESP32 USB serial port.

Use only one serial client at a time.

---

## 18. Data Collection and Validation Workflow

The project keeps synthetic training data separate from real hardware diagnostic measurements.

### Synthetic Data Workflow

```text
Synthetic Dataset
       |
Feature Engineering
       |
Dataset Quality Check
       |
Run Integrity Check
       |
Train-Test Split
       |
Model Configuration
       |
Model Training
       |
Model Evaluation
       |
Saved Models
```

### Real Hardware Data Workflow

```text
BLDC Motor Sensors
       |
ESP32 Sensor Acquisition
       |
USB Serial Communication
       |
Raspberry Pi Logger
       |
Raw CSV Data
       |
Data Validation
       |
Further Calibration and Analysis
```

Example data validation commands:

```bash
python scripts/data_validator.py data/raw/diagnostic/live_test.csv

head -5 data/raw/diagnostic/live_test.csv

tail -5 data/raw/diagnostic/live_test.csv

wc -l data/raw/diagnostic/live_test.csv
```

Use a separate filename for every new experiment.

---

## 19. Current Project Status

| Project Component | Status |
|---|---|
| ESP32 sensor acquisition firmware | Developed |
| BLDC motor and ESC control | Implemented |
| RPM sensor integration | Implemented; calibration pending |
| HW-072 vibration detection | Implemented; motor validation pending |
| DS18B20 temperature monitoring | Implemented |
| DHT11 temperature and humidity monitoring | Implemented |
| INMP441 audio acquisition | Implemented |
| USB serial communication | Demonstrated |
| Raspberry Pi CSV logging | Implemented |
| Data validation scripts | Developed |
| Synthetic dataset generation | Completed |
| Feature engineering | Completed |
| Dataset preparation | Completed |
| Fault classification model | Trained |
| Health classification model | Trained |
| RUL regression model | Trained |
| Model evaluation | Completed on synthetic test data |
| Real-time prediction script | Implemented |
| Streamlit dashboard | Implemented |
| Real-world model validation | Pending |

---

## 20. Known Limitations

1. The synthetic dataset is generated through programmed assumptions and is not a replacement for real labelled motor measurements.

2. The reported machine learning metrics represent synthetic held-out test performance only.

3. The LM393 RPM sensor uses a placeholder pulses-per-revolution setting. Sensor geometry and RPM calibration must be completed.

4. The HW-072 module provides digital vibration events rather than calibrated vibration acceleration or vibration severity.

5. The DS18B20 measures the motor's external surface temperature and not internal winding temperature.

6. The INMP441 RMS and peak features are digital signal magnitudes and are not calibrated in dB.

7. The real-time predictor must reproduce the training-time feature engineering, rolling-window behaviour and input ordering exactly.

8. Cumulative vibration counters and rolling features need consistent handling across sessions and firmware restarts.

9. Predictions made with synthetic-trained models and uncalibrated hardware inputs are experimental.

10. The predicted RUL is not a verified measurement of the motor's actual remaining life.

11. The prototype is a monitoring and research system. It must not be used as the only safety or shutdown mechanism for a motor.

---

## 21. Safety Precautions

BLDC motors can rotate at high speeds and can cause serious injuries.

Follow these precautions during testing:

- Keep the propeller removed during bench testing.
- Secure the motor firmly to a test stand.
- Keep hands, wires and loose objects away from rotating parts.
- Disconnect the LiPo battery before modifying wiring.
- Verify the ESC and battery ratings before operation.
- Check battery polarity and wiring connections.
- Keep all ESP32 GPIO signals within 3.3 V limits.
- Never power the BLDC motor through Raspberry Pi USB.
- Use a reliable way to disconnect motor power.
- Stop testing immediately if abnormal vibration, overheating, noise or instability occurs.
- Never deliberately create an unsafe rotor imbalance during testing.

This prototype is not certified as a motor protection or safety-interlock system.

---

## 22. Future Improvements

Potential future development includes:

1. Calibrating the RPM sensor against a reference tachometer.
2. Replacing or supplementing the digital vibration sensor with a calibrated accelerometer.
3. Collecting larger real-world labelled motor datasets.
4. Recording repeatable normal and controlled abnormal operating conditions.
5. Improving acoustic feature extraction using frequency-domain analysis.
6. Validating the feature engineering pipeline between offline training and live inference.
7. Improving fault classification using real motor measurements.
8. Validating RUL estimation using repeated degradation and failure-reference data.
9. Adding configurable warning and critical alerts based on validated thresholds.
10. Improving dashboard visualizations and historical trend analysis.
11. Monitoring Raspberry Pi inference time and resource usage.
12. Adding automated data backup and experiment tracking.

---

## 23. Applications

The project can be extended for condition monitoring of:

- BLDC motors used in drones.
- Small robotic systems.
- Electric propulsion prototypes.
- Cooling fans.
- Laboratory rotating machinery.
- Other suitable motor-driven systems after hardware-specific calibration and validation.

---

## 24. Conclusion

The BLDC Motor Predictive Maintenance System demonstrates an integrated hardware and software approach to motor condition monitoring.

The ESP32 collects motor speed, vibration, temperature, humidity and acoustic measurements. The Raspberry Pi 4 receives and stores sensor readings, performs feature engineering and runs machine learning models for fault classification, health classification and remaining useful life estimation.

A Streamlit dashboard presents live sensor information and experimental ML predictions.

The project establishes a complete prototype workflow connecting embedded systems, sensor integration, data acquisition, Python-based processing, machine learning and Edge-AI visualization.

Future work will focus on collecting real labelled motor data, calibrating sensors and validating the machine learning predictions under controlled operating conditions.

---

## 25. Machine Learning Results Summary

| Model | Task | Reported Result |
|---|---|---:|
| Fault Classification | Multi-class classification | 94.21% accuracy |
| Health Classification | Multi-class classification | 97.13% accuracy |
| RUL Regression | Remaining Useful Life estimation | MAE: 28.09 seconds |
| RUL Regression | Remaining Useful Life estimation | RMSE: 61.99 seconds |
| RUL Regression | Remaining Useful Life estimation | R²: 0.9969 |

**These results are from the synthetic dataset test split and should not be presented as real-world motor validation results.**

---

## 26. Repository

**GitHub Repository:**  
https://github.com/adithyasp1668-a11y/miniproject

The repository contains the ESP32 firmware, Raspberry Pi Python scripts, synthetic dataset, trained model files, evaluation results and dashboard application.

---

## 27. Project Keywords

`BLDC Motor` `Predictive Maintenance` `Edge AI` `ESP32` `Raspberry Pi 4` `Machine Learning` `Random Forest` `Fault Classification` `Health Monitoring` `Remaining Useful Life` `RUL Prediction` `Sensor Data Acquisition` `RPM Monitoring` `Vibration Detection` `Audio Signal Processing` `DS18B20` `DHT11` `INMP441` `HW-072` `LM393` `Python` `Pandas` `NumPy` `Scikit-learn` `Streamlit` `Arduino IDE` `IoT` `Embedded Systems`
