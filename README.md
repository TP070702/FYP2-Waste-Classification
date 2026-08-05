# Smart Waste Classification System

A Flask-based smart-bin simulation that classifies waste images with a YOLO26n image-classification model. The system supports browser-camera capture, manual image testing, detection history, confidence-based review, user feedback, controlled model retraining, and model rollback.

The five waste classes are:

- General Waste
- Glass
- Metal
- Paper & Cardboard
- Plastic

## Project Status

The application implementation is complete for the current final-year-project scope. The remaining academic work is evaluation, documentation, and collection of experimental evidence.

Current baseline training result:

- Original training images: 8,003
- Original validation images: 757
- Best validation top-1 accuracy: 91.68%
- Best recorded epoch: 78
- Training limit: 100 epochs
- Early-stopping patience: 20 epochs
- Image size: 320 pixels
- Batch size: 16

Top-5 accuracy is not treated as a meaningful result because the system has exactly five classes.

## Main Features

- YOLO26n waste image classification with class probabilities
- Live browser-camera preview and image capture
- Automatic camera capture based on motion in a detection area
- Manual image-upload testing
- SQLite detection history with filtering and image previews
- Low-confidence auto-flagging and manual review queue
- Correct/incorrect feedback with corrected class selection
- Confidence explanation showing the decision source
- Class-wise accuracy estimates based on feedback
- Configurable class-balanced retraining thresholds
- Combined original-dataset and feedback-image retraining
- CUDA retraining with terminal and web progress reporting
- Retraining cancellation, audit logs, and notifications
- Model version activation and rollback
- Operator Mode and Developer Mode

## Operating Modes

### Operator Mode

Operator Mode provides the focused interface used during normal smart-bin operation:

- Camera
- Detection History
- Settings access for enabling Developer Mode

### Developer Mode

Developer Mode unlocks testing and administration tools:

- Manual Upload
- Low-Confidence Review Queue
- Notifications
- Retraining readiness and thresholds
- System health information
- Class-wise feedback accuracy
- Model version management and rollback
- Retraining logs

Developer Mode is an interface preference stored in SQLite. It is not an authentication or security mechanism.

## Decision Flow

```mermaid
flowchart LR
    A[Camera or Upload] --> B[YOLO26n Classification]
    B --> C{Confidence at least 0.75?}
    C -->|Yes| D[Accept YOLO Decision]
    C -->|No| E[Feedback-Based Decision Support]
    D --> F[Store Detection in SQLite]
    E --> F
    F --> G[User Feedback]
    G --> H[Verified Feedback Dataset]
    H --> I[Original Dataset plus Feedback Retraining]
    I --> J[New Versioned Model]
```

High-confidence YOLO predictions are accepted directly. Low-confidence predictions may use historical feedback scores to support the final decision. Detections below the 0.75 confidence threshold are also marked as needing review.

The module is currently a reward-based feedback decision mechanism. Although its service name contains `RL`, it is not a complete Q-learning or deep-reinforcement-learning agent.

## Technology Stack

- Backend: Python and Flask
- AI model: Ultralytics YOLO26n Classification
- Deep-learning runtime: PyTorch
- Camera processing: Browser MediaDevices API and OpenCV
- Frontend: HTML, CSS, and JavaScript
- Database: SQLite
- Image storage: Local folders

## Project Structure

```text
FYP2/
|-- main.py                    Application factory and startup entry point
|-- config.py                  Paths and runtime configuration
|-- train_yolo26n.py           Original model-training script
|-- requirements.txt           Python application dependencies
|-- features/                  Feature-based Flask Blueprints and workflows
|   |-- camera.py              Camera streaming and capture
|   |-- upload.py              Manual image upload
|   |-- classification.py      Shared classification pipeline
|   |-- history.py             History, filtering, deletion, and image access
|   |-- feedback.py            Feedback collection
|   |-- review.py              Low-confidence review queue
|   |-- settings.py            Settings, thresholds, and system health
|   |-- retraining.py          Retraining process and progress management
|   |-- model_versions.py      Model activation and rollback
|   `-- notifications.py       Notification board
|-- dataset/                   Original train and validation dataset
|   |-- train/<class>/
|   `-- val/<class>/
|-- images/
|   |-- upload/                Uploaded detection images
|   |-- camera/                Camera detection images
|   `-- feedback/              Feedback-related images
|-- input/                     Local manual test images
|-- instance/
|   |-- smart_waste.sqlite3    Application database
|   `-- ultralytics/           Project-local Ultralytics configuration
|-- model/
|   |-- base/                  Base YOLO weights
|   `-- waste_vN_YYYYMMDD.pt   Trained model versions
|-- retrain_dataset/<class>/   Verified feedback images by correct class
|-- runs/
|   |-- train/                 Original training outputs
|   |-- predictions/           Prediction outputs
|   `-- retraining_jobs/       Retraining datasets and run artifacts
|-- services/                  Database, model, camera, RL, and training services
|-- static/                    CSS and JavaScript
`-- templates/                 Flask HTML templates
```

## Installation

Python 3.12 is recommended. From PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The included requirements are:

- Flask
- OpenCV
- Ultralytics

PyTorch is installed as an Ultralytics dependency. GPU training requires a CUDA-enabled PyTorch installation that is compatible with the installed NVIDIA driver.

## Run the Application

Start Flask from the project directory:

```powershell
.\.venv\Scripts\python.exe main.py
```

Open the address printed in the terminal:

```text
http://127.0.0.1:5000
```

The application starts in Operator Mode by default. Open Settings and enable Developer Mode to access Upload, Review, retraining, and model-management features.

### Environment Variables

| Variable | Default | Purpose |
|---|---:|---|
| `FLASK_HOST` | `127.0.0.1` | Flask network interface |
| `FLASK_PORT` | `5000` | Flask port |
| `FLASK_DEBUG` | off | Flask debug mode |
| `FLASK_SECRET_KEY` | generated | Flask session secret |
| `RETRAINING_DEVICE` | `cuda` | Ultralytics retraining device |
| `RETRAINING_PYTHON` | auto-detected | Python executable used by the retraining worker |

For LAN access during development:

```powershell
$env:FLASK_HOST="0.0.0.0"
.\.venv\Scripts\python.exe main.py
```

Only use network exposure on a trusted network. Operator/Developer Mode is not a login system.

## Original Model Training

The expected classification dataset structure is:

```text
dataset/
|-- train/
|   |-- general/
|   |-- glass/
|   |-- metal/
|   |-- paper_cardboard/
|   `-- plastic/
`-- val/
    |-- general/
    |-- glass/
    |-- metal/
    |-- paper_cardboard/
    `-- plastic/
```

The default base model is:

```text
model/base/yolo26n-cls.pt
```

Start original training with:

```powershell
python train_yolo26n.py
```

Example with explicit settings:

```powershell
python train_yolo26n.py --epochs 100 --imgsz 320 --batch 16 --device cuda --patience 20
```

The best weights are copied into `model/` using the short version format:

```text
waste_vN_YYYYMMDD.pt
```

For example:

```text
waste_v3_20260804.pt
```

## Feedback and Retraining

Every feedback response records:

- Detection ID
- Predicted class
- Confirmed correct class
- Reward (`+1` or `-1`)
- Retraining-image path
- Feedback timestamp
- Whether the image has already been used for retraining

Verified images are copied into:

```text
retrain_dataset/<correct_class>/
```

Retraining is class-balanced. By default, each class needs at least ten unused verified images, although Developer Mode allows a user to configure a global threshold or individual class thresholds.

Retraining does not use feedback images alone. Each job prepares:

- Training split: all 8,003 supported original training images plus eligible unused feedback images
- Validation split: all 757 original validation images

Keeping feedback images out of validation prevents feedback leakage into the evaluation split. Before epoch 1, the worker validates the expected original and feedback image counts and rejects incomplete datasets.

Retraining starts from the currently active model, runs for up to 100 epochs, and stops after 20 epochs without improvement. A successful job:

1. Saves a new versioned model.
2. Registers and activates it in SQLite.
3. Marks the included feedback records as used.
4. Records the output in the retraining log.

Failed or cancelled jobs do not consume feedback records.

## Model Version Management

Model versions are registered in SQLite and stored as files in `model/`. The active model is selected from the database rather than simulated in the interface.

Activating a previous model:

1. Updates the active SQLite model-version record.
2. Clears the currently loaded in-memory model.
3. Loads the selected model on the next prediction.

This provides a functional rollback mechanism if a retrained model performs poorly.

## SQLite Data

Images are stored as files. SQLite stores their relative paths and related metadata.

Main tables:

- `detections`: predictions, confidence, source, probabilities, and review state
- `feedback`: rewards, corrected labels, and retraining usage
- `rl_decisions`: YOLO and feedback-supported decision records
- `retraining_thresholds`: configurable per-class thresholds
- `model_versions`: available and active model versions
- `notifications`: retraining and model-management events
- `retraining_logs`: retraining start, end, status, image count, and output
- `app_settings`: persistent application settings such as Developer Mode

## Evaluation Guidance

For the final report, evaluate the system using an untouched test set and report:

- Overall top-1 accuracy
- Per-class precision, recall, and F1-score
- Macro-averaged precision, recall, and F1-score
- Confusion matrix
- Average inference time
- Camera-to-result response time
- YOLO-only versus feedback-supported decisions
- Model performance before and after feedback retraining

The validation score reported above is useful during development but should not replace final testing on unseen data.

## Current Limitations

- The project simulates smart-bin sorting and does not control a physical actuator.
- Developer Mode changes interface visibility but does not authenticate users.
- The feedback decision module is reward-based decision support, not a complete reinforcement-learning agent.
- A small number of feedback images may have little effect when combined with thousands of original images.
- Local SQLite and folder storage are suitable for a prototype but not a distributed multi-user deployment.
- Final academic claims require an independent test set and repeatable evaluation results.
