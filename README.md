## Important Note

Retraining function is configured for a CUDA-compatible environment and may not run on a computer without a supported NVIDIA GPU and CUDA-enabled PyTorch installation.

## Requirements

- Python 3.12 or newer (64-bit recommended)
- Microsoft Edge or Google Chrome
- Webcam access for the Live Camera feature
- Internet connection during the first dependency installation

The trained waste-classification models are already included in the `model` folder. A GPU is not required to run the application or perform classifications.

## Installation

1. Extract or clone the complete project folder.
2. Open PowerShell in the project root, where `main.py` is located.
3. Create the Python virtual environment:

```powershell
py -m venv .venv
```

4. Install the required packages:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the System

Start the Flask application from the project root:

```powershell
.\.venv\Scripts\python.exe main.py
```

Open the following address in Edge or Chrome:

```text
http://127.0.0.1:5000
```

Keep the PowerShell window open while using the system. Press `Ctrl+C` in PowerShell to stop the application.

## Quick Demonstration Guide

1. On the landing page, select **Enter Classification**.
2. Allow browser camera permission when requested.
3. Keep the green detection area empty and select **OK, Start Calibration**.
4. After calibration, place one waste item in the detection area and classify it.
5. Submit **Correct** or **Incorrect** feedback when the result appears.
6. Open **History** to view saved classification records.
7. Open **Settings** and enable **Developer Mode** to access Upload, Review, Notifications, retraining settings, and model versions.

## Supported Upload Formats

The Upload page accepts:

- JPG and JPEG
- PNG
- BMP
- WEBP

The maximum upload size is 8 MB.

## Troubleshooting

### Camera does not start

- Use Edge or Chrome.
- Allow camera permission for `http://127.0.0.1:5000`.
- Close other applications currently using the webcam.
- Refresh the Camera page after granting permission.

### Port 5000 is already in use

Run the application on another port:

```powershell
$env:FLASK_PORT="5001"
.\.venv\Scripts\python.exe main.py
```

Then open `http://127.0.0.1:5001`.

### Dependency installation fails

Confirm that the internet connection is available, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
