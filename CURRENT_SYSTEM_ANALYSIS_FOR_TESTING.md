# Current System Analysis for Testing

Analysis date: 6 August 2026  
Repository: `C:\Users\Traveller\Documents\GitHub\FYP2`

This document is based on a static inspection of the current Python, JavaScript, HTML, configuration, database, model, and retraining files. No model training, camera access, database mutation, or application source-code modification was performed while preparing it.

# 1. Project Overview

## 1.1 Purpose

The Smart Waste Classification System is a Flask-based smart-bin simulation. It accepts a waste image from a browser upload or camera frame, obtains five-class probabilities from an Ultralytics YOLO26n classification model, applies confidence-based decision support, stores the classification in SQLite, and asks the user to confirm or correct the result.

## 1.2 User roles

The application has one human user role with two interface modes:

- **Operator Mode:** normal camera classification, classification history, and access to the Developer Mode switch.
- **Developer Mode:** unlocks upload testing, low-confidence review, notifications, retraining controls, health information, feedback accuracy estimates, and model-version management.

Developer Mode is a SQLite application setting. It is not a login, identity, authorisation, or security role.

## 1.3 Waste categories

The five configured categories in `config.py:12-18` are:

1. `general` (General Waste)
2. `glass` (Glass)
3. `metal` (Metal)
4. `paper_cardboard` (Paper & Cardboard)
5. `plastic` (Plastic)

## 1.4 Normal classification workflow

1. A user opens Camera Mode.
2. The browser requests camera permission and monitors a central region of interest for motion.
3. A manual click or motion trigger captures one JPEG frame and posts it to Flask.
4. `WasteClassifier.predict()` obtains the predicted category, confidence, and class probabilities.
5. `RLDecisionSupport.decide()` accepts a high-confidence YOLO result or consults stored feedback scores for a low-confidence result.
6. `classify_and_store()` records the final decision and the decision-support audit record in SQLite.
7. The result dialog displays the final category and asks for Correct or Incorrect feedback.

## 1.5 Developer workflow

The user enables Developer Mode in Settings. The application then exposes Upload, Review, Notifications, feedback-threshold settings, retraining, runtime checks, feedback-derived accuracy estimates, model versions, and retraining logs. Request guards prevent direct access to those routes while Developer Mode is disabled.

## 1.6 Feedback and review workflow

- A Correct response stores reward `+1` and uses the displayed final classification as the verified label.
- An Incorrect response requires one of the five categories and stores reward `-1` with the selected corrected label.
- The source image is copied to `retrain_dataset/<verified_class>/` and the feedback row retains that path.
- Classifications whose original model confidence is below `0.75` are marked `needs_review`.
- The Review page shows only records that need review and do not yet have feedback.
- Submitting feedback again for the same classification replaces the previous feedback row.

## 1.7 Retraining workflow

Retraining is semi-automatic. Per-class readiness is calculated from unused verified feedback against configurable thresholds. When every class meets its threshold, the user can start retraining. The application builds a temporary classification dataset containing the complete original train/validation dataset plus usable feedback images in training, starts `services.retrain_worker` as a subprocess, reports progress through a JSON file, supports cancellation, and records notifications and audit logs. A successful worker output is registered and activated, and only then are the included feedback rows marked as used.

## 1.8 Model version and rollback workflow

Model files in `model/` are registered in `model_versions`. One row is active. Selecting Activate updates the database, changes Flask's `MODEL_PATH`, clears the classifier's cached model through `set_model_path()`, and creates a notification. This is operational rollback/activation; the candidate model is not evaluated before activation.

# 2. Current Repository Structure

The current application is **feature-modular**. `main.py` is a small application factory and startup entry point; routes are not mainly implemented in `main.py`.

```text
FYP2/
|-- main.py                         Flask application factory and process entry point
|-- config.py                       Paths, waste classes, limits, and runtime settings
|-- train_yolo26n.py                Standalone original YOLO classification training
|-- requirements.txt                Flask, OpenCV, and Ultralytics dependencies
|-- README.md                       Project operation and architecture summary
|-- yolo26n.pt                      Root-level weight artifact; not the configured class base
|-- features/
|   |-- __init__.py                 Blueprint registration and legacy endpoint aliases
|   |-- hooks.py                    Retraining and Developer Mode guards; template context
|   |-- landing.py                  Landing page route
|   |-- upload.py                   Upload page and upload classification route
|   |-- camera.py                   Camera page, MJPEG feed, and camera capture routes
|   |-- classification.py           Shared classify, decide, and store pipeline
|   |-- feedback.py                 Form/JSON feedback handling and validation
|   |-- history.py                  History filters, deletion, and stored-image serving
|   |-- review.py                   Low-confidence, no-feedback review queue
|   |-- settings.py                 Modes, thresholds, health, and settings page
|   |-- retraining.py               Readiness, subprocess lifecycle, progress, and cancellation
|   |-- model_versions.py           Model discovery, registration, activation, and rollback
|   |-- notifications.py            Notification board and mark-read route
|   `-- shared.py                   Shared state and presentation-support helpers
|-- services/
|   |-- database.py                 SQLite schema, migrations, queries, and writes
|   |-- model_service.py            Lazy Ultralytics model loading and prediction wrapper
|   |-- camera_service.py           OpenCV camera, MJPEG, motion, capture, and status
|   |-- rl_service.py               Feedback-score low-confidence decision support
|   |-- retraining.py               Readiness, feedback copying, and job-dataset construction
|   `-- retrain_worker.py           Separate Ultralytics retraining process
|-- templates/
|   |-- _navigation.html            Shared navigation and mode-dependent links
|   |-- landing.html                Landing screen
|   |-- camera.html                 Camera and feedback dialog
|   |-- index.html                  Upload and upload-feedback dialog
|   |-- history.html                Filtered classification history and dialogs
|   |-- review.html                 Low-confidence review and feedback dialogs
|   |-- settings.html               Modes, thresholds, training, health, models, and logs
|   `-- notifications.html          Notification board
|-- static/
|   |-- css/styles.css              Main interface styling and animation
|   |-- css/landing.css             Landing-page styling
|   |-- js/landing.js               Landing transition
|   |-- js/camera.js                Browser camera, motion, capture, and camera feedback
|   |-- js/app.js                   Upload feedback and retraining user interface
|   `-- js/history.js               Filters, deletion, image zoom, and history feedback
|-- dataset/
|   |-- train/{general,glass,metal,paper_cardboard,plastic}/
|   `-- val/{general,glass,metal,paper_cardboard,plastic}/
|-- images/
|   |-- upload/                     Saved upload inputs
|   |-- camera/                     Saved browser/OpenCV camera inputs
|   `-- feedback/                   Reserved feedback image directory
|-- retrain_dataset/<class>/        Verified feedback images by correct category
|-- model/
|   |-- base/yolo26n-cls.pt         Default classification base weights
|   |-- base/yolo26n.pt             Additional base artifact
|   |-- waste_v1_20260624.pt
|   |-- waste_v2_20260624.pt
|   `-- waste_legacy_20260624.pt
|-- instance/
|   |-- smart_waste.sqlite3         Current SQLite database
|   `-- ultralytics/                Project-local Ultralytics configuration
|-- runs/
|   |-- train/                      Original training output
|   |-- predictions/                Prediction output artifacts
|   `-- retraining_jobs/            Prepared job datasets, progress, and training runs
`-- input/                          Local sample images
```

The inspected original dataset contains 8,013 files in `dataset/train` and 757 files in `dataset/val`. The current `retrain_dataset` contains eight files. These observed counts are repository state, not test results.

# 3. Application Startup and Shared Dependencies

## 3.1 Flask application creation

- `main.py:create_app()` (`36-63`) sets `YOLO_CONFIG_DIR`, creates Flask, applies `configure_app()`, creates required directories, initialises SQLite, inserts the initial `developer_mode=0` setting when absent, prepares feedback folders, registers/discovers model versions, creates shared services, and registers Blueprints/hooks.
- Module-level `app = create_app()` at `main.py:66` creates the application for direct execution or WSGI import.
- `main.py:69-80` runs Flask with environment-configurable host, port, and debug mode. `QuietProgressRequestHandler` suppresses only successful `/retraining-progress` access-log entries.

## 3.2 Route registration

- `features/__init__.py:20-31` defines the ten feature Blueprints.
- `register_features()` (`84-97`) registers each Blueprint, adds build-only legacy endpoint names for existing `url_for()` calls, and registers application-wide hooks.
- The public URL paths remain `/`, `/camera`, `/history`, `/settings`, and the associated API/action routes. Developer routes are present but guarded.

## 3.3 Shared service initialisation and state

`create_app()` stores one `AppState` object in `app.extensions["smart_waste_state"]`. Its fields (`features/shared.py:20-28`) are:

- `classifier`: one `WasteClassifier` with a lazily loaded/cached Ultralytics model.
- `rl_support`: one `RLDecisionSupport` using `DATABASE_PATH` and confidence threshold `0.75`.
- `camera`: one stateful `CameraService` using camera index `0`.
- `retraining_lock`: a `threading.Lock` protecting the in-memory job dictionary.
- `active_retraining_job`: mutable process/progress metadata for the current or last job.
- `retraining_python`: selected interpreter path for the subprocess.

`get_state()` (`features/shared.py:31-33`) accesses this object through `current_app`, so callers require an active Flask application context.

## 3.4 Configuration and persistence

- `config.py:21-35` defines the project directories, `instance/smart_waste.sqlite3`, supported upload suffixes, and the 8 MB Flask request-size limit.
- `configure_app()` (`38-48`) sets the secret key, upload size, database path, and image/model folders in Flask configuration.
- `services/database.py:connect()` (`125-136`) opens a new SQLite connection per helper call, enables foreign keys, commits on success, rolls back on exceptions, and always closes.

## 3.5 Active model loading

- `initialize_model_versions()` (`features/model_versions.py:87-133`) discovers current model files, registers missing rows, and returns the active path.
- `WasteClassifier` does not load Ultralytics during application creation. `_load()` (`services/model_service.py:30-45`) loads on the first prediction and caches the model.
- `activate_model()` (`features/model_versions.py:137-158`) changes the active database row, Flask configuration, and classifier path; `set_model_path()` clears the cache.

## 3.6 Flask/request-context dependencies

Routes and hooks use `request`, `current_app`, `flash`, `url_for`, `render_template`, or `jsonify` and therefore need request/application context in tests. Pure/service functions such as `RLDecisionSupport.decide()`, `check_retraining_ready()`, dataset validation, safe path resolution (with controlled constants), and most SQLite helpers can be tested independently with mocks or temporary storage.

# 4. Complete Function Inventory

The inventory includes current application functions, methods, routes, access hooks, background-process functions, and named JavaScript functions. Dataclass containers and exception types are described with their methods rather than listed as executable functions.

## 4.1 Entry point, configuration, and original training

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 1 | `main.py` | `create_app()` | 36-63 | Application factory | Configure and assemble the application | None | Flask app; initialises services/schema | Flask, config, database, feature registration |
| 2 | `config.py` | `configure_app()` | 38-48 | Configuration helper | Apply Flask settings and project paths | Flask app | Mutates `app.config` | Environment, path constants |
| 3 | `config.py` | `ensure_application_directories()` | 51-61 | Filesystem helper | Ensure runtime folders exist | None | Creates missing directories | `pathlib` |
| 4 | `train_yolo26n.py` | `model_version_number()` | 24-26 | Pure helper | Extract numeric model version | Path | Integer, default 0 | Regex |
| 5 | `train_yolo26n.py` | `next_model_path()` | 29-32 | Training helper | Build next dated output path | None | Path | Existing `model/*.pt`, date |
| 6 | `train_yolo26n.py` | `parse_args()` | 35-60 | CLI helper | Parse training parameters | Command line | Namespace | `argparse` |
| 7 | `train_yolo26n.py` | `validate_dataset_dir()` | 63-76 | Validation logic | Require train/val and exact five classes | Dataset path | None or exception | Filesystem, expected classes |
| 8 | `train_yolo26n.py` | `resolve_dataset_dir()` | 79-88 | Validation helper | Resolve explicit/default dataset | Optional path | Path or `FileNotFoundError` | Filesystem |
| 9 | `train_yolo26n.py` | `resolve_base_model()` | 91-100 | Validation helper | Resolve explicit/default base weights | Optional path | Path or `FileNotFoundError` | Filesystem |
| 10 | `train_yolo26n.py` | `get_last_epoch()` | 103-120 | Training helper | Read final epoch from CSV | Run directory | Integer or `None` | CSV |
| 11 | `train_yolo26n.py` | `train()` | 123-186 | Model training | Train original classifier and save best weights | Parsed CLI configuration | New model path; training artifacts | Ultralytics, dataset, filesystem |

## 4.2 Blueprint registration, hooks, and shared feature helpers

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 12 | `features/__init__.py` | `register_features()` | 84-97 | Registration helper | Register Blueprints, aliases, and hooks | Flask app | Mutates app routing/hooks | All feature Blueprints |
| 13 | `features/hooks.py` | `_endpoint_name()` | 13-14 | Request helper | Return unqualified endpoint name | Current request | String | Flask request context |
| 14 | `features/hooks.py` | `register_hooks()` | 17-69 | Hook registration | Install two guards and context processor | Flask app | Registers nested hooks | Retraining/settings/database |
| 15 | `features/hooks.py` | `keep_system_unavailable_during_retraining()` | 21-34 | Access-control hook | Restrict routes while training runs | Current request/job state | `None` or settings redirect | Shared job state, Flask |
| 16 | `features/hooks.py` | `require_developer_mode_for_developer_tools()` | 37-54 | Access-control hook | Protect developer-only endpoints | Endpoint and DB setting | `None` or redirect/flash | SQLite setting, Flask |
| 17 | `features/hooks.py` | `inject_navigation_state()` | 57-69 | Template context hook | Supply mode, counts, and label helpers | Current app/request | Context dictionary | SQLite, helper functions |
| 18 | `features/shared.py` | `get_state()` | 31-33 | State accessor | Read `AppState` from Flask extensions | App context | `AppState` | `current_app` |
| 19 | `features/shared.py` | `image_url_for_path()` | 36-40 | Presentation helper | Convert stored path to serving URL | Relative image path | URL string | Flask `url_for` |
| 20 | `features/shared.py` | `class_icon()` | 43-50 | Pure helper | Map category to two-letter icon | Class name | String | Static mapping |
| 21 | `features/shared.py` | `probability_rows()` | 53-65 | Presentation helper | Normalize/sort probability dictionary | Probabilities | Row list | Waste classes, label/icon helpers |
| 22 | `features/shared.py` | `parse_probability_rows()` | 68-75 | Presentation helper | Parse stored probability JSON | JSON text | Row list | JSON, `probability_rows()` |
| 23 | `features/shared.py` | `confidence_explanation()` | 78-113 | Presentation/business helper | Explain YOLO/RL decision source | Detection mapping, threshold | Title/detail dictionary | Stored decision fields |
| 24 | `features/shared.py` | `decorate_detections()` | 116-137 | Presentation helper | Add feedback, URL, labels, probabilities, explanation | Rows, lookup, threshold | Decorated row list | Shared helper functions |

## 4.3 Page, classification, feedback, history, and review features

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 25 | `features/landing.py` | `index()` | 10-11 | Template-rendering route | Render landing page | GET `/` | HTML | `landing.html` |
| 26 | `features/upload.py` | `upload_mode()` | 21-27 | Template-rendering route | Render upload interface | GET `/upload` | HTML | Active model path, `index.html` |
| 27 | `features/upload.py` | `upload_image()` | 31-58 | Flask route | Validate, save, classify uploaded image | Multipart `image` | HTML/redirect; image and DB writes | Filesystem, `classify_and_store()` |
| 28 | `features/camera.py` | `camera_mode()` | 30-35 | Template-rendering route | Render camera interface | GET `/camera` | HTML | `camera.html` |
| 29 | `features/camera.py` | `camera_feed()` | 39-43 | Flask route | Stream server OpenCV frames | GET `/camera/feed` | MJPEG response | `CameraService.generate_frames()` |
| 30 | `features/camera.py` | `capture_camera_image()` | 47-63 | Flask route | Capture server-camera frame and classify | POST `/camera/capture` | Redirect/flash; image and DB writes | Camera service, classification pipeline |
| 31 | `features/camera.py` | `camera_auto_check()` | 67-74 | Flask route | Report that browser handles auto capture | POST `/camera/auto-check` | Fixed JSON | Flask |
| 32 | `features/camera.py` | `browser_camera_capture()` | 78-110 | Flask route | Save posted browser JPEG and classify | Multipart `image` | JSON; image and DB writes | Classification pipeline |
| 33 | `features/classification.py` | `classify_and_store()` | 21-76 | Business logic | Predict, decide, persist, and format one result | Image path, source | Result dictionary; two DB inserts | Model, RL support, database |
| 34 | `features/feedback.py` | `save_feedback_for_detection()` | 16-52 | Business logic | Validate and store feedback/retraining copy | Detection, feedback type, optional label | `(reward,label,status)`; file/DB writes | Retraining files, database/readiness |
| 35 | `features/feedback.py` | `submit_feedback_generic()` | 56-95 | Flask route | Accept generic form/JSON feedback | POST `/feedback` | JSON or redirect/flash | Request parsing, feedback business logic |
| 36 | `features/feedback.py` | `submit_feedback()` | 99-115 | Flask route | Accept form feedback for path ID | Detection ID/form | Redirect/flash | Database, feedback business logic |
| 37 | `features/feedback.py` | `submit_feedback_json()` | 119-144 | Flask route | Accept dialog feedback for path ID | Detection ID/JSON | JSON and DB/file writes | Database, feedback business logic |
| 38 | `features/history.py` | `resolve_stored_image_path()` | 41-47 | Security/path helper | Resolve only paths beneath `images/` | Stored path | Safe Path or `None` | Filesystem resolution |
| 39 | `features/history.py` | `history()` | 51-84 | Template-rendering route | Query/filter/decorate all history | GET query filters | HTML | SQLite and shared decorators |
| 40 | `features/history.py` | `delete_detection_record()` | 88-107 | Flask route | Delete record, source image, and retrain copy | Detection ID/form next | Redirect/flash; file/DB deletes | Safe path helper, database |
| 41 | `features/history.py` | `serve_image()` | 111-121 | Flask route | Serve upload/camera/feedback image | Source, filename | File response or redirect | `send_from_directory` |
| 42 | `features/review.py` | `review_queue()` | 14-30 | Template-rendering route | Show low-confidence records without feedback | GET `/review` | HTML | Filtered SQLite query/decorators |

## 4.4 Settings, retraining, models, and notifications

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 43 | `features/settings.py` | `developer_mode_enabled()` | 38-39 | Business helper | Read Developer Mode flag | None | Boolean | SQLite setting |
| 44 | `features/settings.py` | `system_health_status()` | 42-60 | Health helper | Summarise model/DB/camera/retraining state | None | Status dictionary | Filesystem, DB, camera, readiness |
| 45 | `features/settings.py` | `settings()` | 64-92 | Template-rendering route | Render operator or developer settings | GET `/settings` | HTML | DB, models, logs, health, job state |
| 46 | `features/settings.py` | `update_developer_mode()` | 96-104 | Flask route | Enable/disable Developer Mode | Form flag | Redirect/flash; setting update | SQLite, retraining state |
| 47 | `features/settings.py` | `update_retraining_thresholds()` | 108-139 | Flask route | Validate and store global/per-class thresholds | Form fields | Redirect/flash; DB updates | SQLite, readiness notification |
| 48 | `features/settings.py` | nested `parse_threshold()` | 109-113 | Validation helper | Parse integer and clamp to at least one | Field name/default | Positive integer | Flask request form |
| 49 | `features/retraining.py` | `python_supports_cuda()` | 57-78 | Environment helper | Probe interpreter for CUDA availability | Python executable | Boolean | Subprocess, PyTorch |
| 50 | `features/retraining.py` | `resolve_retraining_python()` | 81-112 | Environment helper | Select Python supporting requested device | None | Interpreter path | Environment, current/venv executables |
| 51 | `features/retraining.py` | `QuietProgressRequestHandler.log_request()` | 118-121 | Logging helper | Hide successful progress polling logs | HTTP code/size | Conditional server log | Werkzeug |
| 52 | `features/retraining.py` | `read_retraining_progress()` | 124-140 | Retraining helper | Read progress JSON with fallback states | Optional progress path | Progress dictionary | Filesystem, JSON |
| 53 | `features/retraining.py` | `retraining_job_snapshot()` | 143-166 | Business helper | Combine in-memory process and progress state | None | Job dictionary | Shared state/lock, progress reader |
| 54 | `features/retraining.py` | `retraining_is_running()` | 169-173 | Business helper | Check active subprocess state | None | Boolean | Shared state/lock |
| 55 | `features/retraining.py` | `current_retraining_thresholds()` | 176-181 | Business helper | Read current per-class thresholds | None | Dictionary | Settings and SQLite |
| 56 | `features/retraining.py` | `current_retraining_status()` | 184-189 | Business helper | Calculate readiness from DB counts | None | Ready/count/missing dictionary | SQLite, retraining service |
| 57 | `features/retraining.py` | `notify_if_retraining_ready()` | 192-201 | Business logic | Create one unread ready notification | None | Status dictionary; optional insert | Readiness and notifications DB |
| 58 | `features/retraining.py` | `monitor_retraining_job()` | 204-292 | Background-process function | Finalise cancelled/success/failed subprocess | Job/log/feedback IDs | DB/model/state updates | Process, files, database, classifier |
| 59 | `features/retraining.py` | `retraining_status_api()` | 296-297 | Flask route | Return readiness | GET `/retraining-status` | JSON | Readiness helper |
| 60 | `features/retraining.py` | `retraining_progress_api()` | 301-304 | Flask route | Return current job snapshot | GET `/retraining-progress` | JSON | Shared state/progress file |
| 61 | `features/retraining.py` | `retrain()` | 308-489 | Flask route | Validate readiness, prepare data, launch worker | POST `/retrain` | JSON/redirect; subprocess/log/notification | DB, filesystem, subprocess |
| 62 | `features/retraining.py` | `cancel_retrain()` | 493-504 | Flask route | Request process termination | POST `/retrain/cancel` | JSON; process state/termination | Shared state/lock, subprocess |
| 63 | `features/model_versions.py` | `model_version_number()` | 32-34 | Pure helper | Extract version number | Path | Integer | Regex |
| 64 | `features/model_versions.py` | `model_version_name()` | 37-51 | Pure helper | Create display version name | Path | String | Filename/date matching |
| 65 | `features/model_versions.py` | `next_model_path()` | 54-59 | Model helper | Allocate next dated model path | None | Path | Existing model files/date |
| 66 | `features/model_versions.py` | `resolve_model_path()` | 62-68 | Model helper | Select latest numeric/legacy/fallback model | None | Path | Filesystem |
| 67 | `features/model_versions.py` | `relative_project_path()` | 71-75 | Path helper | Store project-relative path where possible | Path | String | Filesystem |
| 68 | `features/model_versions.py` | `resolve_active_model_path()` | 78-84 | Model helper | Resolve active existing database model | DB path | Path | SQLite, filesystem discovery |
| 69 | `features/model_versions.py` | `initialize_model_versions()` | 87-133 | Startup business logic | Register models and establish active row | DB path | Active model path; DB updates | Filesystem and SQLite |
| 70 | `features/model_versions.py` | `activate_model()` | 137-158 | Flask route | Activate selected model at runtime | Model-version ID | Redirect/flash; DB/config/cache/notification | SQLite, filesystem, classifier |
| 71 | `features/notifications.py` | `notifications()` | 13-18 | Template-rendering route | Render all notifications | GET `/notifications` | HTML | SQLite |
| 72 | `features/notifications.py` | `read_notifications()` | 22-25 | Flask route | Mark all notifications read | POST `/notifications/read` | Redirect/flash; DB update | SQLite |

## 4.5 Service functions and methods

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 73 | `services/model_service.py` | `WasteClassifier.__init__()` | 21-23 | Model wrapper | Store model path and empty cache | Model path | Object state | `pathlib` |
| 74 | `services/model_service.py` | `WasteClassifier.set_model_path()` | 25-28 | Model wrapper | Change path and clear cached model | Model path | Mutates wrapper | None |
| 75 | `services/model_service.py` | `WasteClassifier._load()` | 30-45 | Model wrapper | Lazily import/load Ultralytics model | None | Cached YOLO model or exception | Ultralytics, model file |
| 76 | `services/model_service.py` | `WasteClassifier.predict()` | 47-80 | Model wrapper | Produce category, confidence, probabilities | Image path | `Prediction` | Loaded YOLO model |
| 77 | `services/rl_service.py` | `RLDecisionSupport.__init__()` | 20-22 | Business object | Store DB path and confidence threshold | DB path, threshold | Object state | None |
| 78 | `services/rl_service.py` | `RLDecisionSupport.decide()` | 24-47 | Business logic | Select YOLO or feedback-supported final class | YOLO class/confidence | `Decision` | `_best_label_for()` |
| 79 | `services/rl_service.py` | `RLDecisionSupport._best_label_for()` | 49-61 | Business logic | Find highest positive feedback label score | YOLO class | Label or `None` | SQLite score queries |
| 80 | `services/camera_service.py` | `CameraService.__init__()` | 22-37 | Camera function | Initialise camera/motion state | Camera index, threshold, cooldown | Object state | OpenCV/numpy availability |
| 81 | `services/camera_service.py` | `CameraService.start()` | 39-52 | Camera function | Open Windows DirectShow camera | None | Boolean; capture handle | OpenCV, hardware |
| 82 | `services/camera_service.py` | `CameraService.read_frame()` | 54-68 | Camera function | Read and cache a frame | None | Frame or `None` | OpenCV, camera handle |
| 83 | `services/camera_service.py` | `CameraService.generate_frames()` | 70-86 | Camera function | Yield annotated MJPEG parts/placeholders | None | Byte iterator | Frame read, OpenCV |
| 84 | `services/camera_service.py` | `CameraService.capture_image()` | 88-96 | Camera function | Save current frame | Output directory | `CameraCapture` or `None` | Camera read, OpenCV, filesystem |
| 85 | `services/camera_service.py` | `CameraService.capture_on_motion()` | 98-113 | Camera function | Capture after motion/cooldown checks | Output directory | `CameraCapture` or `None` | Motion score, time, camera |
| 86 | `services/camera_service.py` | `CameraService.status()` | 115-120 | Camera function | Report availability/motion/threshold | None | Dictionary | Object state |
| 87 | `services/camera_service.py` | `CameraService._roi_bounds()` | 122-128 | Camera geometry helper | Calculate central ROI | Frame dimensions | Coordinates | Pure arithmetic |
| 88 | `services/camera_service.py` | `CameraService._calculate_motion()` | 130-142 | Camera function | Mean frame difference in ROI | Frame | Float | OpenCV, numpy, prior frame |
| 89 | `services/camera_service.py` | `CameraService._draw_overlay()` | 144-157 | Camera function | Draw ROI/status on frame | Frame, status text | Mutated frame | OpenCV |
| 90 | `services/camera_service.py` | `CameraService._placeholder_frame()` | 159-181 | Camera function | Produce unavailable-camera JPEG | None | JPEG bytes | OpenCV, numpy |
| 91 | `services/retraining.py` | `label_for_display()` | 33-36 | Pure helper | Format class label | Class name | String | String operations |
| 92 | `services/retraining.py` | `ensure_retraining_dataset_dirs()` | 39-41 | Filesystem helper | Ensure one feedback folder per class | Root, classes | Creates directories | Filesystem |
| 93 | `services/retraining.py` | `check_retraining_ready()` | 44-60 | Business logic | Compare unused counts with thresholds | DB path, classes, thresholds | Ready/count/missing dictionary | SQLite count query |
| 94 | `services/retraining.py` | `copy_detection_for_retraining()` | 63-88 | Validation/filesystem logic | Safely copy source image into verified class | Base/root/detection/label | Relative path or `None` | Filesystem, UUID |
| 95 | `services/retraining.py` | `prepare_retraining_dataset()` | 91-179 | Retraining helper | Build train/val job data from original plus feedback | Paths, feedback rows, classes | Counts, paths, used IDs | Filesystem |
| 96 | `services/retraining.py` | nested `link_or_copy()` | 117-121 | Filesystem helper | Hard-link, falling back to copy | Source/destination | File creation | `os.link`, `shutil` |
| 97 | `services/retrain_worker.py` | `parse_args()` | 22-40 | CLI helper | Parse worker job arguments | Command line | Namespace | `argparse` |
| 98 | `services/retrain_worker.py` | `write_progress()` | 43-54 | Background-process helper | Atomically replace progress JSON | Path and progress fields | JSON file update | Filesystem, JSON |
| 99 | `services/retrain_worker.py` | `validate_dataset()` | 57-110 | Validation logic | Verify job dataset and expected counts | Dataset and expected totals | Actual counts or exception | Filesystem |
| 100 | `services/retrain_worker.py` | `main()` | 113-250 | Background-process function | Validate, fine-tune YOLO, and copy output | Parsed CLI arguments | Exit code; weights/progress artifacts | Ultralytics, PyTorch, GPU/CPU |
| 101 | `services/retrain_worker.py` | nested `on_fit_epoch_end()` | 145-155 | Training callback | Write epoch-level web progress | Ultralytics trainer | Progress JSON update | Trainer state |

## 4.6 SQLite functions

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 102 | `services/database.py` | `connect()` | 125-136 | Database helper | Transactional SQLite context | DB path | Connection; commit/rollback/close | `sqlite3` |
| 103 | `services/database.py` | `init_db()` | 139-171 | Database helper | Create schema and migrate columns/indexes | DB path | Schema changes | `SCHEMA`, SQLite metadata |
| 104 | `services/database.py` | `insert_detection()` | 174-218 | Database helper | Insert classification record | Detection fields | New integer ID | `detections` |
| 105 | `services/database.py` | `detection_select_columns()` | 221-235 | Query helper | Return common SELECT list | None | SQL fragment | Schema names |
| 106 | `services/database.py` | `get_recent_detections()` | 238-250 | Database helper | Query newest records with limit | DB path, limit | List of dictionaries | `detections` |
| 107 | `services/database.py` | `get_detection()` | 253-264 | Database helper | Query one record | DB path, ID | Dictionary or `None` | `detections` |
| 108 | `services/database.py` | `get_all_detections()` | 267-325 | Database helper | Query records with optional filters | Source/class/feedback/date/review | List of dictionaries | `detections`, `feedback` |
| 109 | `services/database.py` | `delete_detection()` | 328-336 | Database helper | Delete related rows then detection | DB path, ID | Database deletes | Three record tables |
| 110 | `services/database.py` | `refresh_detection_review_flags()` | 339-350 | Database helper | Recompute review flags for threshold | DB path, threshold | Row updates | `detections` |
| 111 | `services/database.py` | `insert_feedback()` | 353-378 | Database helper | Replace feedback for a detection | Feedback fields | Delete then insert | `feedback` |
| 112 | `services/database.py` | `get_feedback_for_detection()` | 381-403 | Database helper | Query latest feedback for one record | DB path, ID | Dictionary or `None` | `feedback` |
| 113 | `services/database.py` | `get_feedback_lookup()` | 406-423 | Database helper | Map detection IDs to latest feedback | DB path | Dictionary | `feedback` |
| 114 | `services/database.py` | `get_class_accuracy_estimates()` | 426-459 | Database helper | Aggregate feedback correctness by predicted class | DB path, classes | Per-class count/percentage rows | `detections`, `feedback` |
| 115 | `services/database.py` | `get_review_queue_count()` | 462-473 | Database helper | Count flagged rows without feedback | DB path | Integer | `detections`, `feedback` |
| 116 | `services/database.py` | `get_rl_label_scores()` | 476-488 | Database helper | Sum rewards by corrected label for YOLO class | DB path, YOLO class | Ordered score rows | `feedback` |
| 117 | `services/database.py` | `get_global_rl_label_scores()` | 491-501 | Database helper | Sum rewards globally by corrected label | DB path | Ordered score rows | `feedback` |
| 118 | `services/database.py` | `insert_rl_decision()` | 504-536 | Database helper | Insert decision-support audit row | Decision fields | New row | `rl_decisions` |
| 119 | `services/database.py` | `get_setting()` | 539-545 | Database helper | Read application setting | DB path, key, default | String | `app_settings` |
| 120 | `services/database.py` | `set_setting()` | 548-557 | Database helper | Upsert application setting | DB path, key, value | Insert/update | `app_settings` |
| 121 | `services/database.py` | `get_retraining_thresholds()` | 560-568 | Database helper | Read per-class thresholds with default | DB path, classes, default | Dictionary | `retraining_thresholds` |
| 122 | `services/database.py` | `set_retraining_thresholds()` | 571-581 | Database helper | Upsert positive class thresholds | DB path, mapping | Inserts/updates | `retraining_thresholds` |
| 123 | `services/database.py` | `get_unused_retraining_counts()` | 584-596 | Database helper | Count unused feedback by verified label | DB path | Dictionary | `feedback` |
| 124 | `services/database.py` | `get_unused_retraining_feedback_ids()` | 599-610 | Database helper | List unused feedback IDs | DB path | Integer list | `feedback` |
| 125 | `services/database.py` | `get_unused_retraining_feedback_items()` | 613-629 | Database helper | Query unused rows required for dataset build | DB path | Dictionary list | `feedback` |
| 126 | `services/database.py` | `mark_feedback_used_for_retraining()` | 632-640 | Database helper | Mark selected feedback consumed | DB path, IDs | Row updates | `feedback` |
| 127 | `services/database.py` | `insert_model_version()` | 643-661 | Database helper | Register a model, optionally active | Path/name/status/flag | Insert/update activity | `model_versions` |
| 128 | `services/database.py` | `get_model_versions()` | 664-673 | Database helper | Query all model versions | DB path | Dictionary list | `model_versions` |
| 129 | `services/database.py` | `get_active_model_version()` | 676-687 | Database helper | Query active model | DB path | Dictionary or `None` | `model_versions` |
| 130 | `services/database.py` | `get_model_version()` | 690-700 | Database helper | Query model by ID | DB path, ID | Dictionary or `None` | `model_versions` |
| 131 | `services/database.py` | `activate_model_version()` | 703-716 | Database helper | Make one existing version active | DB path, ID | Boolean; updates all rows | `model_versions` |
| 132 | `services/database.py` | `create_notification()` | 719-734 | Database helper | Insert notification event | Title/message/type | New ID | `notifications` |
| 133 | `services/database.py` | `create_notification_once()` | 737-764 | Database helper | Suppress duplicate unread event type | Title/message/type | ID or `None` | `notifications` |
| 134 | `services/database.py` | `get_notifications()` | 767-778 | Database helper | Query newest notifications | DB path, limit | Dictionary list | `notifications` |
| 135 | `services/database.py` | `get_unread_notification_count()` | 781-786 | Database helper | Count unread notifications | DB path | Integer | `notifications` |
| 136 | `services/database.py` | `mark_all_notifications_read()` | 789-791 | Database helper | Mark all rows read | DB path | Row updates | `notifications` |
| 137 | `services/database.py` | `mark_notifications_read_by_type()` | 794-799 | Database helper | Mark one event type read | DB path, event type | Row updates | `notifications` |
| 138 | `services/database.py` | `insert_retraining_log()` | 802-825 | Database helper | Record retraining attempt start/state | Time/status/count/message | New ID | `retraining_logs` |
| 139 | `services/database.py` | `finish_retraining_log()` | 828-848 | Database helper | Finalise retraining audit row | ID/end/status/output/message | Row update | `retraining_logs` |
| 140 | `services/database.py` | `get_retraining_logs()` | 851-869 | Database helper | Query retraining audit history | DB path, limit | Dictionary list | `retraining_logs` |
| 141 | `services/database.py` | `database_is_connected()` | 872-878 | Database helper | Probe SQLite connection | DB path | Boolean | `connect()` |

## 4.7 JavaScript functions

| No. | Source File | Function or Method | Line Range | Type | Purpose | Inputs | Output or Side Effect | Main Dependencies |
|---:|---|---|---:|---|---|---|---|---|
| 142 | `static/js/landing.js` | landing click handler | 5-17 | JavaScript function | Animate then navigate into camera page | Click event | CSS state and delayed navigation | DOM, timer |
| 143 | `static/js/app.js` | `showToast()` | 36-49 | JavaScript function | Display temporary in-app message | Message/type | DOM insertion/removal | DOM, timer |
| 144 | `static/js/app.js` | `formatCategory()` | 55-63 | JavaScript function | Format internal class label | Category | Display string | String operations |
| 145 | `static/js/app.js` | `setUploadAssistantMood()` | 65-74 | JavaScript function | Change upload assistant expression/text | Mood/message | DOM classes/text | DOM |
| 146 | `static/js/app.js` | `closeUploadFeedbackModal()` | 76-80 | JavaScript function | Close upload feedback dialog | None | DOM class | DOM |
| 147 | `static/js/app.js` | `showUploadThanksAndClose()` | 82-98 | JavaScript function | Show saved feedback state then close | None | DOM updates/timer | DOM |
| 148 | `static/js/app.js` | `submitUploadFeedback()` | 100-143 | JavaScript function | POST upload feedback as JSON | Type/optional label | Network request, toast/dialog | Fetch API, feedback route |
| 149 | `static/js/app.js` | `openRetrainWarning()` | 190-194 | JavaScript function | Open pre-training warning | None | DOM class | DOM |
| 150 | `static/js/app.js` | `closeRetrainWarning()` | 196-200 | JavaScript function | Close warning | None | DOM class | DOM |
| 151 | `static/js/app.js` | `showRetrainingOverlay()` | 202-207 | JavaScript function | Lock page and display progress | None | DOM/body classes | DOM |
| 152 | `static/js/app.js` | `hideRetrainingOverlay()` | 209-214 | JavaScript function | Restore page after no active job | None | DOM/body classes | DOM |
| 153 | `static/js/app.js` | `updateRetrainingOverlay()` | 216-243 | JavaScript function | Render bounded progress/job state | JSON object | DOM text/progress/button | DOM |
| 154 | `static/js/app.js` | `pollRetrainingProgress()` | 245-278 | JavaScript function | Poll progress and react to final status | None | Fetch/timers/navigation | Progress API |
| 155 | `static/js/camera.js` | `setStatus()` | 32-36 | JavaScript function | Set camera auto-status text | Message | DOM text | DOM |
| 156 | `static/js/camera.js` | `setResult()` | 38-42 | JavaScript function | Set latest camera result text | Message | DOM text | DOM |
| 157 | `static/js/camera.js` | `showToast()` | 44-58 | JavaScript function | Display temporary camera-page toast | Message/type | DOM insertion/removal | DOM, timer |
| 158 | `static/js/camera.js` | `startBrowserCamera()` | 63-86 | JavaScript function | Request browser video stream | None | Video stream or fallback | MediaDevices API |
| 159 | `static/js/camera.js` | `useOpenCvFallback()` | 88-101 | JavaScript function | Switch preview to Flask MJPEG | Message | DOM/source updates | Camera feed route |
| 160 | `static/js/camera.js` | `drawVideoFrame()` | 103-113 | JavaScript function | Copy current video to canvas | Canvas | Boolean and canvas pixels | Canvas/video |
| 161 | `static/js/camera.js` | `roiBounds()` | 115-124 | JavaScript function | Calculate central motion ROI | Width/height | Bounds object | Arithmetic |
| 162 | `static/js/camera.js` | `calculateMotion()` | 126-156 | JavaScript function | Compare sampled greyscale ROI frames | None | Mean difference score | Canvas pixels/prior sample |
| 163 | `static/js/camera.js` | `canvasToBlob()` | 158-162 | JavaScript function | Encode frame as JPEG | Canvas | Promise of Blob | Canvas API |
| 164 | `static/js/camera.js` | `formatCategory()` | 164-172 | JavaScript function | Format internal class label | Category | Display string | String operations |
| 165 | `static/js/camera.js` | `iconForCategory()` | 174-182 | JavaScript function | Map category to icon text | Category | String | Static mapping |
| 166 | `static/js/camera.js` | `renderConfidenceList()` | 184-215 | JavaScript function | Render all class probabilities | Probability rows | DOM list | DOM |
| 167 | `static/js/camera.js` | `setAssistantMood()` | 217-226 | JavaScript function | Change camera assistant state/text | Mood/message | DOM classes/text | DOM |
| 168 | `static/js/camera.js` | `resetClassificationModal()` | 228-242 | JavaScript function | Reset actions/categories/thanks state | None | DOM reset | DOM |
| 169 | `static/js/camera.js` | `closeClassificationModal()` | 244-253 | JavaScript function | Cancel timer and close result dialog | None | State/DOM updates | Timer, DOM |
| 170 | `static/js/camera.js` | `openClassificationModal()` | 255-281 | JavaScript function | Populate and show result/feedback dialog | Result JSON | DOM and 5-second timer | Formatting/render helpers |
| 171 | `static/js/camera.js` | `showThanksAndClose()` | 283-303 | JavaScript function | Show success response then close | None | DOM/timer | DOM |
| 172 | `static/js/camera.js` | `submitClassificationFeedback()` | 305-341 | JavaScript function | POST camera feedback | Type/optional label | Fetch, toast, dialog state | Feedback JSON route |
| 173 | `static/js/camera.js` | `captureBrowserFrame()` | 343-378 | JavaScript function | Encode/post frame and display result | Trigger reason | Fetch and result dialog | Canvas, camera capture route |
| 174 | `static/js/camera.js` | `monitorBrowserMotion()` | 380-398 | JavaScript function | Trigger capture at score >=18 after cooldown | Current video state | Motion UI/optional capture | Motion helper, timer |
| 175 | `static/js/history.js` | `showToast()` | 15-28 | JavaScript function | Display temporary history-page toast | Message/type | DOM insertion/removal | DOM, timer |
| 176 | `static/js/history.js` | `openDeleteModal()` | 42-52 | JavaScript function | Stage deletion confirmation | Form | Pending state/DOM | DOM |
| 177 | `static/js/history.js` | `closeDeleteModal()` | 54-57 | JavaScript function | Cancel staged deletion | None | Pending state/DOM | DOM |
| 178 | `static/js/history.js` | `openFeedbackCategoryModal()` | 59-68 | JavaScript function | Ask category after Incorrect | Form | Pending state/DOM/focus | DOM |
| 179 | `static/js/history.js` | `closeFeedbackCategoryModal()` | 70-75 | JavaScript function | Cancel corrected-class dialog | None | Pending state/DOM | DOM |
| 180 | `static/js/history.js` | `openImageModal()` | 141-155 | JavaScript function | Display larger classification image | Button dataset | Image/title/focus updates | DOM |
| 181 | `static/js/history.js` | `closeImageModal()` | 157-164 | JavaScript function | Close preview and clear image source | None | DOM updates | DOM |

# 5. Main Feature Analysis

## 5.1 Landing page

- **Source:** `features/landing.py`, `index()` (`10-11`); `templates/landing.html`; `static/js/landing.js` (`1-19`).
- **Input:** `GET /`; click on Enter Classification.
- **Processing:** Flask renders the landing template. JavaScript intercepts an ordinary primary-button click, enables a transition class, and navigates to `/camera` after 620 ms.
- **Output:** Landing HTML followed by Camera Mode navigation.
- **Database/files:** No table. Reads static CSS and `templates/landing.jpg` through the template.
- **External dependencies:** Flask template rendering and browser DOM/timers.
- **Errors/boundaries:** Missing DOM elements disable the animation safely; modified/middle clicks are not intercepted. A missing static image is a browser/static-file issue.
- **Testing without special resources:** Yes. Route rendering is functional testing; click behavior is browser/UI testing. No model, GPU, camera, or production data is needed.

## 5.2 Image upload classification

- **Source:** `features/upload.py`, `upload_mode()` (`21-27`) and `upload_image()` (`31-58`); shared pipeline `features/classification.py:21-76`; `templates/index.html`; upload feedback in `static/js/app.js:100-143`.
- **Input:** Multipart field `image`; accepted suffixes `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`; Flask maximum request size 8 MB.
- **Processing:** Check that a file and filename exist, sanitise the client name only to inspect its suffix, generate a server-side timestamp/UUID name, save under `images/upload`, classify/store it, and render the result.
- **Output:** Result page containing final class, confidence, all class probabilities, decision explanation, preview, and feedback dialog; invalid input redirects with a flash message.
- **Database:** Inserts into `detections` and `rl_decisions`; later feedback inserts into `feedback`.
- **Files:** Writes `images/upload/<generated-name>`. A failure after saving but before classification leaves the saved input file in place.
- **External dependencies:** Flask/Werkzeug, filesystem, model wrapper, SQLite.
- **Errors/boundaries:** Blank upload; unsupported suffix; request over 8 MB (Flask 413 behavior); model file/import failure. Extension validation does not inspect actual file content before it reaches the model.
- **Testing without special resources:** Route validation and orchestration can be tested with an in-memory byte stream and mocked `classify_and_store()`. Real inference is integration/model testing and needs weights, but not training.

## 5.3 Live camera capture and classification

- **Source:** `features/camera.py:30-110`; `services/camera_service.py:21-181`; `templates/camera.html`; `static/js/camera.js:1-454`.
- **Input:** Browser camera stream, manual Capture button, motion score, or server camera index `0`. Browser frames are posted as multipart JPEG to `/camera/browser-capture`.
- **Processing:** The browser requests a 1280x720 environment-facing stream, samples a central 56% by 52% ROI every 1.2 seconds, triggers at score `>=18` with a six-second cooldown, saves a JPEG, and calls the shared classification pipeline. If browser access fails, the page points an image element at the OpenCV MJPEG feed. The server-side capture route separately calls `CameraService.capture_image()`.
- **Output:** Live preview, camera/motion status, saved image, JSON or flash classification result, and feedback dialog.
- **Database:** `detections` and `rl_decisions`; optional `feedback` after dialog response.
- **Files:** Writes `images/camera/*.jpg`.
- **External dependencies:** Browser MediaDevices/Canvas APIs; optionally OpenCV, NumPy, DirectShow, and physical webcam; model and SQLite.
- **Errors/boundaries:** Browser API absent/denied; no video dimensions; null canvas blob; missing posted image (`400`); unavailable server camera; model load failure (`500` for browser route). `camera_auto_check()` is a compatibility endpoint and does not capture.
- **Testing without special resources:** Browser/server orchestration can use mocked frames, blobs, camera service, and classifier. Physical preview, permission handling, and actual frame quality require hardware/browser testing.

## 5.4 Classification decision making

- **Source:** `features/classification.py`, `classify_and_store()` (`21-76`); `services/model_service.py:47-80`; `services/rl_service.py:24-61`.
- **Input:** Image path and source (`upload` or `camera`); model prediction; configured decision threshold `0.75`; stored feedback scores.
- **Processing:** Predict probabilities, call decision support, calculate `needs_review` from **YOLO confidence** `< threshold`, insert the final classification record, insert a decision audit row, and format the response.
- **Output:** Dictionary containing IDs, classes, confidence, decision source, review flag, all probabilities, image URL, and explanation.
- **Database:** Inserts into `detections` and `rl_decisions`; reads `feedback` indirectly for low-confidence support.
- **Files/external dependencies:** Reads the selected model and image; Ultralytics and SQLite.
- **Errors/boundaries:** Model failures propagate as `ModelLoadError` only for known load failures; database errors propagate after rollback. At confidence exactly `0.75`, YOLO is accepted and `needs_review` is false.
- **Testing without special resources:** Yes when classifier, RL service, database writes, and URL generation are mocked. Actual class correctness is model evaluation.

## 5.5 User feedback collection

- **Source:** `features/feedback.py:16-144`; dialogs in `static/js/app.js:100-143`, `static/js/camera.js:305-341`, and `static/js/history.js:59-139`.
- **Input:** Detection ID, `feedback_type` (`correct` or `wrong`), and corrected label when wrong.
- **Processing:** Resolve reward/label, validate against the five classes, copy the source image to the verified class folder, replace any previous feedback row, and recalculate/notify retraining readiness.
- **Output:** JSON with reward, label, readiness, and toast message, or form redirect/flash.
- **Database:** Reads `detections`; deletes/inserts `feedback`; reads thresholds/counts; may insert `notifications`.
- **Files:** Copies a valid stored source image into `retrain_dataset/<resolved-label>/` with a safe unique name.
- **External dependencies:** Flask request context, SQLite, filesystem.
- **Errors/boundaries:** Unknown detection (`404`); unknown option; wrong with no/unsupported label (`400`); a prediction outside the configured classes. If a source path is missing/unsafe, feedback can still be stored with `retrain_image_path=None`, but it will not be usable as a retraining image.
- **Testing without special resources:** Yes with temporary database/filesystem or mocks. Dialog appearance is UI testing.

## 5.6 Feedback-based decision support

- **Source:** `services/rl_service.py`, `RLDecisionSupport.decide()` (`24-47`) and `_best_label_for()` (`49-61`); score queries at `services/database.py:476-501`.
- **Input:** YOLO class, YOLO confidence, threshold, and aggregate feedback reward scores.
- **Processing:** Accept YOLO at/above threshold. Below threshold, query label scores for the predicted YOLO class, then fall back to global scores. Use only the first, highest-scoring corrected label and only when its integer score is positive.
- **Output:** `Decision(final_class, decision_source, rl_suggested_class, threshold)` with source `yolo`, `yolo_low_confidence`, or `rl_support`.
- **Database:** Reads grouped sums from `feedback`.
- **Files/external dependencies:** None beyond SQLite.
- **Errors/boundaries:** Exact threshold; no score rows; best score zero/negative; ties depend on SQL ordering returned by the query; class-specific rows prevent global fallback even if their best score is non-positive.
- **Testing without special resources:** Yes; mock the two score queries. This tests deterministic decision support, not reinforcement learning convergence.

## 5.7 Detection/classification history

- **Source:** `features/history.py:41-121`; `services/database.py:get_all_detections()` (`267-325`) and `delete_detection()` (`328-336`); `templates/history.html`; `static/js/history.js`.
- **Input:** Optional `source`, `class`, `feedback`, `date_from`, `date_to`, and `review` query values; deletion ID.
- **Processing:** Build parameterised SQL filters, decorate records with feedback and display fields, render the page, or confirm/delete a selected record and its safe stored files.
- **Output:** Filtered HTML list; deletion flash/redirect; stored image response.
- **Database:** Reads `detections` and `feedback`; class accuracy aggregation; deletion removes `feedback`, `rl_decisions`, then `detections`.
- **Files:** Reads/deletes only resolved paths below `images/`, and may delete a related path below `retrain_dataset`.
- **External dependencies:** Flask, SQLite, filesystem, browser JS for instant form submission/modals.
- **Errors/boundaries:** Empty results; invalid/unknown filter values simply produce their SQL effect rather than a validation message; unknown deletion ID; unsafe/missing image paths are not unlinked; unsupported serving source redirects with `Unknown image folder.`
- **Testing without special resources:** Query and route behavior can use a temporary SQLite database and temporary paths. Browser modals require functional/UI tests.

## 5.8 Low-confidence review queue

- **Source:** `features/review.py`, `review_queue()` (`14-30`); count helper `services/database.py:462-473`; `templates/review.html`.
- **Input:** `GET /review`; records whose `needs_review=1` and feedback status is `none`.
- **Processing:** Query the filtered classification records, decorate them, and render feedback controls.
- **Output:** Review cards/table or `Queue is clear.` Feedback submission removes an item from future results because it no longer has feedback status `none`.
- **Database:** Reads `detections` and `feedback`.
- **Files:** Reads stored classification images through `/images/...`.
- **External dependencies:** Flask and SQLite.
- **Errors/boundaries:** Empty queue; exact threshold is not flagged; below threshold is flagged. Existing feedback excludes a record even if `needs_review` remains 1.
- **Testing without special resources:** Yes as route/query integration with temporary DB. The filter condition itself can be isolated through mocked query results.

## 5.9 Developer Mode and access control

- **Source:** `features/settings.py:38-39,64-104`; guards in `features/hooks.py:17-69`.
- **Input:** Form value `developer_mode=1` or absent/off; current endpoint; retraining process state.
- **Processing:** Read/store the SQLite flag. Guard Upload, Review, threshold/retraining APIs, model activation, and Notifications. A separate earlier guard redirects most routes to Settings while training runs.
- **Output:** Mode-specific settings/navigation; redirect and flash for protected routes.
- **Database:** `app_settings`; navigation context also queries notification/review counts when enabled.
- **Files/external dependencies:** Flask request context and shared process state.
- **Errors/boundaries:** Attempt to disable during active retraining is rejected. Direct protected URL access while off redirects. Camera, History, Settings, and landing remain operator-accessible.
- **Testing without special resources:** Yes with Flask test client and mocked setting/job state. This is functional access-control testing, not security/authentication testing.

## 5.10 Retraining threshold settings

- **Source:** `features/settings.py:update_retraining_thresholds()` (`108-139`), nested parser (`109-113`); SQLite helpers `560-581`.
- **Input:** `threshold_mode` (`global` or `individual`), global value, or five class values.
- **Processing:** Invalid mode becomes global. Each input is parsed as integer, invalid/missing text uses default 10, and values are clamped to at least 1. The resulting per-class values are upserted and readiness is checked.
- **Output:** Redirect/flash stating saved and optionally ready.
- **Database:** `app_settings.threshold_mode`, `retraining_thresholds`, feedback counts, and possibly notifications.
- **Errors/boundaries:** `0` and negative become `1`; decimal/non-numeric/missing values become the supplied default; very large positive integers are accepted.
- **Testing without special resources:** Yes with request context and mocked database/readiness functions.

## 5.11 Retraining readiness

- **Source:** `services/retraining.py:check_retraining_ready()` (`44-60`); wrappers `features/retraining.py:176-201`.
- **Input:** Waste classes, threshold dictionary, and counts of unused feedback grouped by `correct_label`.
- **Processing:** Supply zero for missing classes; calculate `missing=max(threshold-count,0)`; ready only if all missing values are zero. `notify_if_retraining_ready()` inserts at most one unread `threshold_ready` notification.
- **Output:** `{ready, counts, thresholds, missing}` and optional notification.
- **Database:** Reads `feedback` and `retraining_thresholds`; optional insert into `notifications`.
- **Files/external dependencies:** None.
- **Errors/boundaries:** All exactly equal is ready; any one class one below is not ready; empty pool is not ready for positive thresholds; duplicate unread ready notification is suppressed.
- **Testing without special resources:** Yes with mocked counts or temporary SQLite.

## 5.12 Retraining progress and cancellation

- **Source:** `features/retraining.py:124-173,204-304,493-504`; progress writer/callback `services/retrain_worker.py:43-54,145-155`; UI polling `static/js/app.js:216-278,332-359`.
- **Input:** Optional/valid/invalid progress JSON; in-memory process object; cancel POST.
- **Processing:** Snapshot process `poll()` and progress file, expose JSON, poll in browser, and call `terminate()` after setting `cancel_requested`. The monitor thread waits and converts exit state into completed, failed, or cancelled audit actions.
- **Output:** Progress JSON, locked overlay, final notification/log, or cancellation response.
- **Database:** `retraining_logs`, `notifications`, `model_versions`, and feedback usage on success.
- **Files:** `runs/retraining_jobs/<job>/progress.json` and worker outputs.
- **External dependencies:** Process object, thread/lock, filesystem, browser Fetch API.
- **Errors/boundaries:** Missing progress file returns `starting`; malformed/unreadable JSON returns running at 0%; no process to cancel returns `404`; cancellation is a request and process completion is finalised asynchronously.
- **Testing without special resources:** Progress parsing/snapshot/cancel logic can use temporary JSON and a fake process. Actual worker monitoring is integration/process testing; no real training is required for logic tests.

## 5.13 Model version activation and rollback

- **Source:** `features/model_versions.py:32-158`; SQLite helpers `643-716`; Settings model table `templates/settings.html:204-234`.
- **Input:** Model files at startup; selected model-version ID at activation.
- **Processing:** Parse numeric versions, discover/register files, establish one active row, validate selected row/file, update activity flags, set Flask model path, clear cached model, and notify.
- **Output:** Active model path; flash/redirect; notification.
- **Database:** `model_versions`, `notifications`.
- **Files:** Reads `model/*.pt` and fallback path.
- **External dependencies:** Filesystem, SQLite, Flask context, classifier cache.
- **Errors/boundaries:** No models; legacy name; unknown ID; missing registered file; selecting the already-active ID still performs activation and notification. There is no pre-activation inference/evaluation.
- **Testing without special resources:** Selection/parsing and route orchestration can use temporary files/mocks. Actual ability of the weight file to predict is integration/model testing.

## 5.14 Notification management

- **Source:** `features/notifications.py:13-25`; SQLite helpers `719-799`; navigation context `features/hooks.py:57-69`.
- **Input:** Created event title/message/type; GET board; POST mark all read.
- **Processing:** Insert events, optionally suppress a duplicate when an unread row of the same event type exists, query newest rows, count unread, and mark rows read.
- **Output:** Notification HTML, navigation badge count, flash after mark-read.
- **Database:** `notifications`.
- **Files/external dependencies:** Flask and SQLite only.
- **Errors/boundaries:** Empty board/count zero; duplicate unread event type suppressed regardless of title/message; once existing rows of that type are read, a new event can be created.
- **Testing without special resources:** Yes with temporary SQLite. Page display is functional testing.

## 5.15 Database storage

- **Source:** schema and helpers in `services/database.py:11-878`.
- **Input:** Classification, feedback, settings, readiness, model, notification, and retraining-log records.
- **Processing:** Every helper opens a dedicated SQLite connection through `connect()`, uses parameterised SQL, commits successful contexts, rolls back exceptions, and closes. `init_db()` creates tables and adds backward-compatible columns/indexes.
- **Output:** Persistent rows, dictionaries/lists/IDs, aggregate counts, or updates/deletes.
- **Tables:** `detections`, `feedback`, `rl_decisions`, `retraining_thresholds`, `app_settings`, `model_versions`, `notifications`, `retraining_logs`.
- **Files:** `instance/smart_waste.sqlite3` in normal operation.
- **External dependencies:** Python `sqlite3`.
- **Errors/boundaries:** Foreign keys, source/reward checks, invalid SQL/data, empty query sets, duplicate feedback replacement, and transaction rollback. Most errors are deliberately not swallowed and propagate to Flask.
- **Testing without special resources:** Yes with a temporary SQLite file. Do not point automated tests at the production project database.

## 5.16 Model loading and inference

- **Source:** `services/model_service.py:9-80`.
- **Input:** Active `.pt` path and image path.
- **Processing:** Check model existence, import Ultralytics, lazily construct YOLO, run prediction, prefer classification `probs`, and use box-class confidence fallback if applicable.
- **Output:** `Prediction(class_name, confidence, class_probabilities)`; empty results produce `No waste detected`, confidence 0, and empty probabilities.
- **Database/files:** Reads model/image only; no direct database write.
- **External dependencies:** Ultralytics, PyTorch, model weights.
- **Errors/boundaries:** Missing model; unavailable package; empty result; classification output vs box output; missing class name mapping. Inference exceptions other than wrapped load/import branches can propagate.
- **Testing without special resources:** Wrapper behavior can be unit tested with a fake YOLO result. Real predictions require integration/model evaluation, not training.

## 5.17 Initial YOLO model training

- **Source:** `train_yolo26n.py:24-191`.
- **Input:** Classification dataset and base `model/base/yolo26n-cls.pt`; CLI epochs/image size/batch/device/workers/patience.
- **Processing:** Resolve and validate exact train/val class folders, load Ultralytics YOLO, train, require `weights/best.pt`, copy it to a dated version path, and save a JSON summary.
- **Output:** Model file in `model/`, run artifacts in `runs/train`, terminal output, and summary JSON.
- **Database:** None.
- **Files/external dependencies:** Full dataset, Ultralytics/PyTorch, preferably CUDA GPU.
- **Errors/boundaries:** Missing split/class, extra class, missing base weights, missing best weights, absent/malformed results CSV.
- **Testing without special resources:** Validation/path helpers can be unit tested. Full training is model/performance testing and must not be presented as a unit test.

## 5.18 Feedback-based model retraining

- **Source:** route/lifecycle `features/retraining.py:308-504`; dataset builder `services/retraining.py:91-179`; worker `services/retrain_worker.py:57-250`.
- **Input:** Unused feedback satisfying all class thresholds, original train/val dataset, active model, and configured training settings (100 epochs, image size 320, batch 16, patience 20, workers 4, default device `cuda`).
- **Processing:** Recheck readiness, build a job-specific dataset by linking/copying every original image and adding validated feedback to train, validate expected counts, launch a separate worker, fine-tune from the active model, copy best/last weights to a new version path, then register and activate on successful exit.
- **Output:** Progress JSON, audit logs, notifications, new model file/version on success, and used feedback flags on success only.
- **Database:** Reads feedback/thresholds; writes `retraining_logs`, `notifications`, `model_versions`, and `feedback.used_for_retraining`.
- **Files:** Original dataset, `retrain_dataset`, `runs/retraining_jobs/<job>/dataset`, Ultralytics run folder, progress JSON, and `model/waste_vN_YYYYMMDD.pt`.
- **External dependencies:** Subprocess, filesystem, Ultralytics, PyTorch/CUDA, sufficient compute/storage.
- **Errors/boundaries:** Already running; class one image below threshold; feedback row without usable file; missing original class/validation image; prepared count mismatch; subprocess start failure; unavailable CUDA; cancelled/nonzero process; no output weights.
- **Testing without special resources:** Readiness, dataset validation with tiny temporary fixtures, command construction, progress parsing, and fake-process cancellation are testable. Complete fine-tuning requires integration, model evaluation, performance, and GPU compatibility testing.

# 6. Function Call and Dependency Map

## 6.1 Image upload

```text
upload_image()
-> reads request.files["image"]
-> validates filename and suffix
-> secure_filename() for suffix extraction
-> saves generated file in images/upload
-> classify_and_store(image_path, "upload")
   -> WasteClassifier.predict()
      -> WasteClassifier._load() when cache is empty
      -> Ultralytics YOLO prediction
   -> RLDecisionSupport.decide()
      -> _best_label_for() only below threshold
      -> get_rl_label_scores() / get_global_rl_label_scores()
   -> insert_detection()
   -> insert_rl_decision()
   -> probability_rows() and confidence_explanation()
-> render_template("index.html", result=...)
```

## 6.2 Camera classification

```text
Browser path:
startBrowserCamera() -> getUserMedia()
monitorBrowserMotion() -> calculateMotion()
manual click or motion >= 18 -> captureBrowserFrame()
-> drawVideoFrame() -> canvasToBlob()
-> POST /camera/browser-capture
-> browser_camera_capture()
-> save images/camera JPEG
-> classify_and_store(..., "camera")
-> JSON result -> openClassificationModal()

Server fallback/manual path:
camera_feed() -> CameraService.generate_frames() -> read_frame()
capture_camera_image() -> CameraService.capture_image()
-> classify_and_store(..., "camera")
-> redirect to camera page
```

## 6.3 Feedback submission

```text
submit_feedback_generic() / submit_feedback() / submit_feedback_json()
-> get_detection()
-> save_feedback_for_detection()
   -> validate feedback type and resolved category
   -> copy_detection_for_retraining()
   -> insert_feedback() (replaces prior feedback row)
   -> notify_if_retraining_ready()
      -> current_retraining_status()
      -> check_retraining_ready()
      -> create_notification_once() when ready
-> return JSON or redirect/flash
```

## 6.4 Classification deletion

```text
delete_detection_record()
-> get_detection()
-> resolve_stored_image_path() and unlink safe source image when present
-> get_feedback_for_detection()
-> validate retrain path is beneath retrain_dataset and unlink when present
-> delete_detection()
   -> DELETE feedback
   -> DELETE rl_decisions
   -> DELETE detections
-> redirect with confirmation
```

## 6.5 Review queue

```text
review_queue()
-> get_feedback_lookup()
-> get_all_detections(needs_review=True, feedback_status="none")
-> decorate_detections()
-> render_template("review.html")
```

## 6.6 Developer Mode switching and guarding

```text
update_developer_mode()
-> retraining_is_running() when disabling
-> set_setting("developer_mode", "1" or "0")
-> redirect to settings

before each request:
keep_system_unavailable_during_retraining()
-> retraining_is_running() -> allow list or redirect
require_developer_mode_for_developer_tools()
-> _endpoint_name() -> developer_mode_enabled() -> allow or redirect/flash
```

## 6.7 Threshold update and readiness

```text
update_retraining_thresholds()
-> parse_threshold() for global or each class
-> set_setting("threshold_mode", ...)
-> set_retraining_thresholds()
-> notify_if_retraining_ready()
   -> current_retraining_thresholds()
   -> check_retraining_ready()
      -> get_unused_retraining_counts()
   -> create_notification_once("threshold_ready") when ready
```

## 6.8 Retraining start

```text
retrain()
-> retraining_is_running()
-> current_retraining_status()
-> get_unused_retraining_feedback_items()
-> reject and log/notify if not ready
-> prepare_retraining_dataset()
   -> link_or_copy() original train/val images
   -> validate/copy feedback images into train
-> recheck usable prepared counts
-> insert_retraining_log(status="started")
-> create_notification(event_type="retraining_started")
-> next_model_path()
-> construct services.retrain_worker command
-> subprocess.Popen()
-> store process in AppState
-> start monitor_retraining_job() thread
```

## 6.9 Retraining progress

```text
pollRetrainingProgress() [browser]
-> GET /retraining-progress
-> retraining_progress_api()
-> retraining_job_snapshot()
   -> process.poll()
   -> read_retraining_progress(progress.json)
-> updateRetrainingOverlay()
-> schedule next poll while running
```

## 6.10 Retraining cancellation

```text
cancel_retrain()
-> lock AppState
-> verify process exists and poll() is None
-> set cancel_requested=True
-> process.terminate()
-> monitor_retraining_job() observes cancellation
-> finish_retraining_log(status="cancelled")
-> create_notification(event_type="retraining_cancelled")
```

## 6.11 Model activation

```text
activate_model(model_version_id)
-> get_model_version()
-> resolve project path and require file existence
-> activate_model_version()
-> current_app.config["MODEL_PATH"] = path
-> get_state().classifier.set_model_path(path)
-> create_notification(event_type="model_activated")
-> redirect to settings
```

## 6.12 Notifications

```text
Notification creation:
feature event -> create_notification() or create_notification_once()
-> INSERT notifications

Notification board:
notifications() -> get_notifications() -> render template
inject_navigation_state() -> get_unread_notification_count()
read_notifications() -> mark_all_notifications_read() -> redirect
```

# 7. Database Function Analysis

## 7.1 Schema and relationships

The schema is declared at `services/database.py:11-106` and initialised/migrated by `init_db()` at `139-171`.

- `detections` is the central classification record. `source` is constrained to `upload` or `camera`.
- `feedback.detection_id` references `detections.id`; reward is constrained to `-1` or `1`.
- `rl_decisions.detection_id` references `detections.id` and records how the final class was chosen.
- `retraining_thresholds.class_name` stores one positive target per category by application convention.
- `app_settings` stores string key/value settings such as Developer Mode and threshold mode.
- `model_versions` stores model paths, display names, training status, and active flag.
- `notifications` stores event messages and read state.
- `retraining_logs` stores each attempt's timing, status, feedback count, output path, and message.

The two foreign keys have no SQL `ON DELETE CASCADE`. `delete_detection()` explicitly deletes feedback and decision rows before deleting the parent. SQLite foreign-key enforcement is enabled for every connection.

## 7.2 Connection and schema operations

| Function (source/range) | Parameters | Return | Tables/operation | Conditions and transaction | Isolated DB testing |
|---|---|---|---|---|---|
| `connect()` (`database.py:125-136`) | `database_path` | Connection context | All; connection | Commit on normal exit, rollback on exception, always close | Yes, temporary file |
| `init_db()` (`139-171`) | `database_path` | `None` | All; create/migrate/index | Adds missing detection/feedback columns for compatibility | Yes, empty and old-schema fixtures |
| `database_is_connected()` (`872-878`) | `database_path` | Boolean | Connection probe | Returns false on SQLite error | Yes |

## 7.3 Classification record operations

| Function (source/range) | Parameters | Return | Tables/operation | Conditions and transaction | Isolated DB testing |
|---|---|---|---|---|---|
| `insert_detection()` (`174-218`) | Image/source/final and YOLO fields | New ID | `detections`; INSERT | Source CHECK enforced; one transaction | Yes |
| `detection_select_columns()` (`221-235`) | None | SQL string | None | Centralises selected column aliases | Pure string test, low value |
| `get_recent_detections()` (`238-250`) | Path, limit | Row dictionaries | `detections`; SELECT | Newest first; caller-controlled limit | Yes |
| `get_detection()` (`253-264`) | Path, ID | Row or `None` | `detections`; SELECT | Unknown ID returns `None` | Yes |
| `get_all_detections()` (`267-325`) | Optional source/class/feedback/date/review | Row list | `detections` plus feedback existence; SELECT | Builds parameterised WHERE clauses; newest first | Yes |
| `delete_detection()` (`328-336`) | Path, ID | `None` | `feedback`, `rl_decisions`, `detections`; DELETE | Child rows first; atomic transaction | Yes |
| `refresh_detection_review_flags()` (`339-350`) | Path, confidence threshold | `None` | `detections`; UPDATE | Flag is `yolo_confidence < threshold`, falling back to confidence | Yes, especially equality boundary |

## 7.4 Feedback, decision-support, and review operations

| Function (source/range) | Parameters | Return | Tables/operation | Conditions and transaction | Isolated DB testing |
|---|---|---|---|---|---|
| `insert_feedback()` (`353-378`) | Detection, labels, reward, retrain path | `None` | `feedback`; DELETE then INSERT | Replaces prior feedback atomically; reward CHECK | Yes |
| `get_feedback_for_detection()` (`381-403`) | Path, detection ID | Latest row or `None` | `feedback`; SELECT | Orders newest ID descending | Yes |
| `get_feedback_lookup()` (`406-423`) | Path | Detection-ID map | `feedback`; SELECT | Latest feedback wins in map construction | Yes |
| `get_class_accuracy_estimates()` (`426-459`) | Path, class list | Aggregate rows | `detections` and `feedback`; SELECT | "Accuracy" is percentage of reward `+1` feedback by predicted class | Yes |
| `get_review_queue_count()` (`462-473`) | Path | Integer | `detections`, `feedback`; SELECT COUNT | Requires `needs_review=1` and no feedback row | Yes |
| `get_rl_label_scores()` (`476-488`) | Path, predicted YOLO class | Score rows | `feedback`; grouped SELECT | Sums rewards by correct label for matching predicted class | Yes |
| `get_global_rl_label_scores()` (`491-501`) | Path | Score rows | `feedback`; grouped SELECT | Global fallback, ordered by score descending | Yes |
| `insert_rl_decision()` (`504-536`) | Detection and decision fields | `None` | `rl_decisions`; INSERT | Detection FK must exist | Yes |

## 7.5 Settings and retraining-pool operations

| Function (source/range) | Parameters | Return | Tables/operation | Conditions and transaction | Isolated DB testing |
|---|---|---|---|---|---|
| `get_setting()` (`539-545`) | Path, key, default | String/default | `app_settings`; SELECT | Missing key returns caller default | Yes |
| `set_setting()` (`548-557`) | Path, key, value | `None` | `app_settings`; UPSERT | Replaces value on key conflict | Yes |
| `get_retraining_thresholds()` (`560-568`) | Path, classes, default | Mapping | `retraining_thresholds`; SELECT | Supplies default for absent classes | Yes |
| `set_retraining_thresholds()` (`571-581`) | Path, mapping | `None` | `retraining_thresholds`; UPSERT | Values are clamped to at least 1 again | Yes |
| `get_unused_retraining_counts()` (`584-596`) | Path | Class-count map | `feedback`; grouped SELECT | Only `used_for_retraining=0` | Yes |
| `get_unused_retraining_feedback_ids()` (`599-610`) | Path | ID list | `feedback`; SELECT | Only unused rows | Yes |
| `get_unused_retraining_feedback_items()` (`613-629`) | Path | Row list | `feedback`; SELECT | Supplies fields needed by dataset builder | Yes |
| `mark_feedback_used_for_retraining()` (`632-640`) | Path, IDs | `None` | `feedback`; UPDATE | Empty ID list returns without SQL update | Yes |

## 7.6 Model, notification, and audit operations

| Function (source/range) | Parameters | Return | Tables/operation | Conditions and transaction | Isolated DB testing |
|---|---|---|---|---|---|
| `insert_model_version()` (`643-661`) | Path/name/status/active | New/existing ID | `model_versions`; INSERT/UPDATE | If active, clears other active flags first | Yes |
| `get_model_versions()` (`664-673`) | Path | Row list | `model_versions`; SELECT | Active/newest ordering | Yes |
| `get_active_model_version()` (`676-687`) | Path | Row or `None` | `model_versions`; SELECT | Returns one active row | Yes |
| `get_model_version()` (`690-700`) | Path, ID | Row or `None` | `model_versions`; SELECT | Unknown ID returns `None` | Yes |
| `activate_model_version()` (`703-716`) | Path, ID | Boolean | `model_versions`; UPDATE | Unknown ID returns false without deactivating; otherwise one active | Yes |
| `create_notification()` (`719-734`) | Path/title/message/type | New ID | `notifications`; INSERT | Always inserts unread row | Yes |
| `create_notification_once()` (`737-764`) | Path/title/message/type | ID or `None` | `notifications`; SELECT/INSERT | Suppresses when unread row of same event type exists | Yes |
| `get_notifications()` (`767-778`) | Path, limit | Row list | `notifications`; SELECT | Newest first | Yes |
| `get_unread_notification_count()` (`781-786`) | Path | Integer | `notifications`; SELECT COUNT | `is_read=0` only | Yes |
| `mark_all_notifications_read()` (`789-791`) | Path | `None` | `notifications`; UPDATE | Marks every row | Yes |
| `mark_notifications_read_by_type()` (`794-799`) | Path, event type | `None` | `notifications`; UPDATE | Marks matching type only | Yes |
| `insert_retraining_log()` (`802-825`) | Start/status/count/output/message | New ID | `retraining_logs`; INSERT | Output/end may initially be null | Yes |
| `finish_retraining_log()` (`828-848`) | ID/end/status/output/message | `None` | `retraining_logs`; UPDATE | Finalises selected row | Yes |
| `get_retraining_logs()` (`851-869`) | Path, limit | Row list | `retraining_logs`; SELECT | Newest attempts first | Yes |

# 8. Error and Validation Inventory

| Condition | Source and lines | Current behavior/message | Appropriate test level |
|---|---|---|---|
| Missing upload field or blank filename | `features/upload.py:32-35` | Flash: `Please choose an image before running detection.` | Functional route test |
| Unsupported upload suffix | `features/upload.py:37-41` | Flash: `Supported image formats: JPG, PNG, BMP, and WEBP.` | Unit/functional validation test |
| Request larger than 8 MB | `config.py:32,42` | Flask rejects request, normally HTTP 413; no custom handler | Functional test |
| Spoofed supported extension/non-image bytes | `upload.py:37-47`, model call | Suffix passes; downstream image/model library may raise | Integration/robustness test |
| Missing model file | `services/model_service.py:34-35` | `ModelLoadError("Model file not found: ...")` | Unit test with missing temp path |
| Ultralytics import unavailable | `model_service.py:37-43` | `ModelLoadError` instructing installation | Unit test with import mock |
| Empty model result | `model_service.py:52-53` | `Prediction("No waste detected", 0.0, {})` | Unit test with fake result |
| Missing browser camera image | `features/camera.py:80-81` | JSON `{"ok":false,"error":"No camera image received."}`, HTTP 400 | Functional route test |
| Server camera unavailable | `features/camera.py:49-51` | Flash: `Camera is not available. Connect a webcam or check camera permissions.` | Functional test with camera mock |
| Browser camera denied/unavailable | `static/js/camera.js:63-101` | Switches to OpenCV fallback and status message | Browser/hardware test |
| Camera model load failure | `features/camera.py:55-57,91-92` | Flash redirect or JSON error HTTP 500 | Functional test with classifier mock |
| Unknown feedback option | `features/feedback.py:31-32` | `ValueError("Unknown feedback option.")`; JSON 400 or flash | Unit/functional test |
| Incorrect feedback without category | `features/feedback.py:26-30` | `ValueError("Please select the correct waste class.")` | Unit/functional test |
| Unsupported corrected category | `features/feedback.py:26-30` | Same correct-class message | Unit/functional test |
| Resolved prediction outside five classes | `features/feedback.py:34-35` | `ValueError("This prediction cannot be used for retraining.")` | Unit test |
| Unknown detection ID | `feedback.py:63-69,101-103,121-124`; `history.py:89-93` | Feedback JSON 404 or flash; deletion flash `Detection record was not found.` | Functional test |
| Unsafe stored source image path | `features/history.py:41-47`; `services/retraining.py:69-75` | Resolves to `None`; file copy/delete is skipped | Unit test |
| Missing stored source image | `history.py:95-96`; `retraining.py:74-75` | File action skipped; feedback may still be recorded without retrain path | Unit/integration test |
| Unknown image folder URL | `features/history.py:112-114` | Flash `Unknown image folder.` and redirect | Functional test |
| Invalid threshold text | `features/settings.py:109-113` | Falls back to default (normally 10) | Unit/functional test |
| Zero/negative threshold | `settings.py:111`; `database.py:575` | Clamped to 1 | Boundary test |
| Invalid threshold mode | `features/settings.py:116-118` | Treated as `global` | Unit/functional test |
| Developer-only route while mode off | `features/hooks.py:37-54` | Flash `Enable Developer Mode to access testing and administration tools.`; redirect settings | Functional access test |
| Disable Developer Mode while training | `features/settings.py:98-100` | Flash `Developer Mode cannot be disabled while retraining is in progress.` | Functional test with fake state |
| Retraining already running | `features/retraining.py:312-318` | JSON HTTP 409 or flash `Retraining is already running.` | Functional test with fake process |
| Retraining threshold not met | `features/retraining.py:321-349` | Audit/notification; JSON HTTP 400 or flash naming missing classes | Unit/functional test |
| Prepared feedback files below required counts | `features/retraining.py:362-379` | JSON 400 or flash naming more usable images needed | Integration test with temp dataset |
| Worker process cannot start | `features/retraining.py:446-465` | Failed log/notification; JSON 500 or flash with OS error | Functional test with mocked `Popen` |
| No running retraining job to cancel | `features/retraining.py:496-501` | JSON HTTP 404: `No retraining job is running.` | Functional test with fake state |
| Missing progress file | `features/retraining.py:124-132` | Status `starting`, percent 0, waiting message | Unit test |
| Invalid/unreadable progress JSON | `features/retraining.py:133-140` | Status `running`, percent 0, `Progress file is not ready yet.` | Unit test |
| Unknown model version ID | `features/model_versions.py:138-142` | Flash `Model version was not found.` | Functional test |
| Registered model file missing | `features/model_versions.py:144-147` | Flash `Model file is missing, so it cannot be activated.` | Functional test with temp/mocked path |
| Original dataset split/class missing | `train_yolo26n.py:63-76`; `services/retrain_worker.py:67-86` | `FileNotFoundError`/`ValueError` identifying missing split/class/images | Unit validation test |
| Original dataset has extra class | `train_yolo26n.py:71-76` | `ValueError` naming unexpected classes | Unit validation test |
| Feedback dataset source class missing/empty | `services/retraining.py:123-135` | `FileNotFoundError` identifying folder | Integration test with temp tree |
| Job dataset count mismatch | `services/retrain_worker.py:89-110` | `RuntimeError` containing expected/actual counts | Unit validation test |
| Invalid retrained output filename | `services/retrain_worker.py:123-128` | `ValueError` requiring `waste_vN_YYYYMMDD.pt` | Unit validation test |
| CUDA requested but unavailable | `services/retrain_worker.py:183-197` | `RuntimeError` with PyTorch CUDA diagnostics | Environment/integration test |
| Training produces no best/last weights | `retrain_worker.py:212-217`; `train_yolo26n.py:156-158` | `FileNotFoundError` | Integration/model training test |
| SQLite operation error | `services/database.py:125-136` | Transaction rolls back, connection closes, exception re-raises | Isolated database test |

# 9. Boundary Conditions

| Boundary | Expected current behavior | Main source |
|---|---|---|
| Confidence exactly `0.75` | Accept YOLO; source `yolo`; not marked for review | `rl_service.py:25-34`; `classification.py:29` |
| Confidence immediately below `0.75` | Consult feedback support; mark for review | `rl_service.py:36-47`; `classification.py:29` |
| Confidence immediately above `0.75` | Accept YOLO; not marked for review | Same as above |
| Every unused class count exactly equals its threshold | `ready=True`; every missing count 0 | `services/retraining.py:44-60` |
| One class count is threshold minus one | `ready=False`; that class missing 1 | Same |
| Count exceeds threshold | Missing is clamped to 0; extra images remain eligible for that job | Same; `features/retraining.py:321-360` |
| Empty feedback pool | All counts 0 and not ready while thresholds are positive | Same |
| Threshold input `0` | Stored as 1 | `features/settings.py:109-113`; `database.py:571-581` |
| Negative threshold | Stored as 1 | Same |
| Missing/non-numeric threshold | Falls back to default 10 | `features/settings.py:109-113` |
| Invalid threshold mode | Falls back to global mode | `features/settings.py:116-118` |
| Correct feedback | Reward `+1`; resolved label is current final predicted class | `features/feedback.py:23-25` |
| Incorrect feedback with valid category | Reward `-1`; selected category becomes resolved label | `features/feedback.py:26-30` |
| Incorrect feedback with no category | Raises correct-category validation error | Same |
| Duplicate feedback for one detection | Existing row is deleted and replaced | `services/database.py:353-378` |
| Duplicate ready notification while unread | No second row; returns `None` | `services/database.py:737-764` |
| Same event after earlier notification is read | A new unread row can be inserted | Same |
| Unknown model ID | No active flags change; route flashes not found | `database.py:703-716`; `model_versions.py:137-142` |
| Already-active model selected | It is activated again, cache reset, and notification created | `model_versions.py:148-157` |
| Empty classification history | Empty list/template state; no exception expected | `history.py:51-84` |
| Empty review queue | Empty list and Queue is clear state | `review.py:14-30` |
| Review record has feedback | Excluded even if `needs_review=1` | `database.py:267-325,462-473` |
| Missing camera frame | Server capture returns unavailable; browser route returns 400 without file | `camera.py:47-51,78-81` |
| Browser motion exactly `18.00` | Eligible for auto capture if cooldown passed | `static/js/camera.js:393-397` |
| Browser cooldown exactly/under six seconds | No new automatic capture because condition is `>6000` | Same |
| Unsupported upload suffix or uppercase supported suffix | Unsupported rejects; supported uppercase is lowered and accepted | `upload.py:37-41` |
| Safe image path equal to/below `images/` | Child path accepted; a path outside root rejected | `history.py:41-47` |
| Missing progress file | Starting state, 0% | `features/retraining.py:124-132` |
| Malformed progress JSON | Running state, 0% | `features/retraining.py:133-140` |
| Empty feedback-ID list on mark-used | Returns without issuing an UPDATE | `database.py:632-640` |
| Cancellation after process has already exited | Returns no-running-job 404 | `features/retraining.py:493-504` |

# 10. Testing Suitability Classification

| Source File | Function or Feature | Recommended Testing Type | Suitable for Unit Testing? | Reason | Dependencies to Mock |
|---|---|---|---|---|---|
| `main.py` | `create_app()` | Integration testing | No | It creates directories/schema, discovers models, builds services, and registers all routes | Filesystem, database, model discovery if partially isolated |
| `features/landing.py` | Landing route | Functional testing | No | Value is route/template/navigation behavior rather than isolated logic | Flask template environment |
| `features/upload.py` | Upload workflow | Functional testing | No | Multipart request, filesystem, classification, DB, and template are one feature flow | Classifier pipeline and temporary upload path |
| `features/camera.py` | Browser capture route | Functional testing | No | Multipart route orchestration and persisted result span components | Classification, file save, request context |
| `services/camera_service.py` | Real camera operation | Hardware or camera testing | No | Depends on webcam, DirectShow, timing, OpenCV, and frame conditions | A fake capture can support component tests only |
| `static/js/camera.js` | Browser camera/motion workflow | Hardware or camera testing | No | Browser permission, media stream, canvas, and timing are central behavior | MediaDevices, canvas, fetch, timers |
| `services/camera_service.py` | `_roi_bounds()` | Unit testing | Yes | Deterministic geometry from dimensions | None |
| `features/classification.py` | `classify_and_store()` | Unit testing | Yes | Orchestration has controlled inputs/outputs and observable insert calls | Classifier, decision support, DB inserts, `url_for` |
| `features/feedback.py` | `save_feedback_for_detection()` | Unit testing | Yes | Reward/label validation and calls are deterministic | Copy, DB insert, readiness notifier |
| `services/rl_service.py` | `decide()` / `_best_label_for()` | Unit testing | Yes | Threshold and feedback-score rules are deterministic | Score query functions |
| `features/history.py` | `resolve_stored_image_path()` | Unit testing | Yes | Security boundary is deterministic for controlled paths | Project path constants if necessary |
| `features/history.py` | History filtering/deletion routes | Integration testing | No | Combines request parsing, SQLite, filesystem, template/redirect | Temporary DB/files and selected helpers |
| `features/review.py` | Review queue | Integration testing | No | Correct result depends on SQL existence filters and template context | Temporary DB or query mock |
| `features/hooks.py` | Developer/retraining guards | Functional testing | No | Meaning is access behavior across actual Flask requests | Setting and job-state helpers |
| `features/settings.py` | Threshold parsing/update | Unit testing | Yes | Form values produce deterministic mode and positive thresholds when DB calls are mocked | Request context, DB setters, readiness notifier |
| `services/retraining.py` | `check_retraining_ready()` | Unit testing | Yes | Pure comparison after a single controllable count dependency | Unused-count query |
| `services/retraining.py` | `copy_detection_for_retraining()` | Unit testing | Yes | Validates controlled path/class and produces observable copy/no-copy | Temporary filesystem or copy mock |
| `services/retraining.py` | `prepare_retraining_dataset()` | Integration testing | No | Its purpose is a complete multi-directory dataset construction | Temporary dataset tree, hardlink/copy |
| `features/retraining.py` | `read_retraining_progress()` | Unit testing | Yes | Deterministic missing/valid/malformed JSON branches | Temporary file |
| `features/retraining.py` | `retraining_job_snapshot()` | Unit testing | Yes | Can use a fake process/progress reader and fixed AppState | Flask context, fake process, lock |
| `features/retraining.py` | Retraining start route | Integration testing | No | Readiness, dataset build, logs, command, process, state, and thread are coupled | All external calls and process/thread |
| `features/retraining.py` | Cancellation route | Functional testing | No | Best verified as HTTP/state behavior with a fake process | AppState process and Flask client |
| `features/retraining.py` | `monitor_retraining_job()` | Integration testing | No | Long-running asynchronous finalisation changes many stores and runtime model state | Fake process, filesystem, database, classifier |
| `services/retrain_worker.py` | `validate_dataset()` | Unit testing | Yes | Deterministic file/count validation with tiny fixtures | Temporary directory only |
| `services/retrain_worker.py` | Full `main()` retraining | Performance testing | No | Loads/trains YOLO and depends on compute, dataset, and generated weights | Not appropriate to mock for proof of retraining |
| `features/model_versions.py` | Filename/version selection helpers | Unit testing | Yes | Deterministic path/name selection with temporary files | Date or filesystem where applicable |
| `features/model_versions.py` | Activation/rollback route | Integration testing | No | Must coordinate DB active row, file, Flask config, classifier cache, and notification | Temporary DB/file, fake classifier |
| `services/database.py` | Individual SQL rules/helpers | Integration testing | No | A temporary real SQLite database gives more meaningful evidence than mocking SQL | Temporary DB only |
| `services/database.py` | `create_notification_once()` rule | Unit testing | Yes | Small deterministic duplicate rule can be isolated with temporary SQLite | Temporary DB |
| `features/notifications.py` | Notification board/read workflow | Functional testing | No | User-observable behavior spans routes, SQLite, navigation count, and template | Temporary DB |
| `services/model_service.py` | Model-result parsing in `predict()` | Unit testing | Yes | A fake loaded model can supply classification/box/empty structures | `_load()`/YOLO result |
| `services/model_service.py` | Real inference | Model evaluation | No | Correctness and confidence depend on learned weights and representative images | None; use controlled evaluation dataset |
| `train_yolo26n.py` | Dataset/path validation helpers | Unit testing | Yes | Deterministic filesystem rules | Temporary directories |
| `train_yolo26n.py` | Full original training | Model evaluation | No | Training quality is experimental evidence, not a function unit | Dataset, PyTorch, Ultralytics, GPU |
| `static/js/app.js` | Dialogs, progress overlay, toasts | User acceptance testing | No | Primary concern is visual and interaction usability | Browser automation may mock fetch/timers |
| `static/js/history.js` | Modals and instant filters | User acceptance testing | No | Primary value is browser interaction, focus, and understandable feedback | Browser/DOM |

# 11. Recommended Unit-Test Functions

The following ten subsections provide a focused, defensible FYP unit-testing set. They test meaningful rules and controlled orchestration rather than model accuracy, physical hardware, or full web workflows.

## 11.1 Classification pipeline orchestration

- **Source/function:** `features/classification.py`, `classify_and_store()` (`21-76`).
- **Why suitable:** A known fake prediction and fake decision produce deterministic insert arguments and return fields.
- **Mocks:** `get_state().classifier.predict`, `rl_support.decide`, `insert_detection`, `insert_rl_decision`, and `url_for`/application context.
- **Normal cases:** High-confidence YOLO decision; low-confidence RL-supported decision; low-confidence YOLO fallback.
- **Invalid/error cases:** Classifier raises `ModelLoadError`; detection insert raises a database exception and decision insert must not be reached.
- **Boundaries:** Confidence exactly, below, and above `0.75`.
- **Expected evidence:** Returned final class/source/review flag/probability rows and exact database-call arguments.

## 11.2 Feedback validation and reward assignment

- **Source/function:** `features/feedback.py`, `save_feedback_for_detection()` (`16-52`).
- **Why suitable:** The central feedback rule has small inputs, explicit exceptions, and observable outputs.
- **Mocks:** `copy_detection_for_retraining`, `insert_feedback`, `notify_if_retraining_ready`.
- **Normal cases:** Correct gives `(+1,predicted_class,status)`; wrong plus valid class gives `(-1,correct_class,status)`.
- **Invalid cases:** Wrong with blank/unsupported class; unknown feedback type; predicted class outside configured set for Correct.
- **Boundary cases:** Each of the five valid corrected labels.
- **Expected evidence:** Tuple, `ValueError` message, and whether copy/insert/readiness calls occur.

## 11.3 Confidence and feedback decision support

- **Source/function:** `services/rl_service.py`, `RLDecisionSupport.decide()` and `_best_label_for()` (`24-61`).
- **Why suitable:** This is the central deterministic decision-support rule and does not need YOLO.
- **Mocks:** `get_rl_label_scores`, `get_global_rl_label_scores`.
- **Normal cases:** High confidence; positive class-specific suggestion; global positive fallback; no feedback.
- **Invalid/edge cases:** Empty rows; score 0; negative score; malformed non-integer score if robustness is required.
- **Boundaries:** Confidence `0.75`, `0.7499`, and `0.7501`.
- **Expected evidence:** Exact `Decision.final_class`, `decision_source`, `rl_suggested_class`, and threshold.

## 11.4 Stored-image path and retraining-copy safety

- **Source/functions:** `features/history.py:resolve_stored_image_path()` (`41-47`) and `services/retraining.py:copy_detection_for_retraining()` (`63-88`).
- **Why suitable:** They enforce the important filesystem boundary and return a clear Path/`None` outcome.
- **Mocks/setup:** Temporary `images` and `retrain_dataset` roots; optionally mock `shutil.copy2` and UUID.
- **Normal cases:** Existing safe upload/camera image and valid category copies successfully.
- **Invalid cases:** Missing source, path outside images, invalid category, unsupported/malformed stored path.
- **Boundaries:** Direct child versus nested child; a sibling path sharing only a text prefix must remain rejected.
- **Expected evidence:** Safe resolved path/relative copied path, or `None`, with no outside file changed.

## 11.5 Class-balanced retraining readiness

- **Source/function:** `services/retraining.py`, `check_retraining_ready()` (`44-60`).
- **Why suitable:** It is the core class-balance rule and has a deterministic dictionary result.
- **Mocks:** `get_unused_retraining_counts`.
- **Normal cases:** All counts exceed thresholds; mixed per-class thresholds.
- **Invalid/edge cases:** Empty count dictionary and omitted class count.
- **Boundaries:** Every class exactly at threshold; one class one below; zero feedback.
- **Expected evidence:** Exact `ready`, `counts`, `thresholds`, and `missing` mappings.

## 11.6 Threshold input processing

- **Source/function:** `features/settings.py`, `update_retraining_thresholds()` and nested `parse_threshold()` (`108-139`).
- **Why suitable:** With a Flask request context and mocked storage, form inputs map predictably to stored per-class values.
- **Mocks:** `set_setting`, `set_retraining_thresholds`, `notify_if_retraining_ready`, redirect/flash observation.
- **Normal cases:** Global value; five individual values.
- **Invalid cases:** Unknown mode, blank, alphabetic, or decimal text.
- **Boundaries:** `1`, `0`, negative integer, and a large positive integer.
- **Expected evidence:** Exact threshold mapping and threshold mode passed to storage, plus selected flash branch.

## 11.7 Retraining progress-file handling

- **Source/function:** `features/retraining.py`, `read_retraining_progress()` (`124-140`).
- **Why suitable:** Every branch depends only on an optional file and JSON content.
- **Mocks/setup:** Temporary path; no database/process/model needed.
- **Normal cases:** Valid running and completed JSON dictionaries.
- **Invalid cases:** Missing file; malformed JSON; unreadable file (where platform permissions allow).
- **Boundaries:** Percent 0 and 100 are returned as stored; browser code separately clamps display values.
- **Expected evidence:** Parsed dictionary or exact fallback status/stage/percent/message.

## 11.8 Model version naming and selection

- **Source/functions:** `features/model_versions.py`, `model_version_number()`, `model_version_name()`, and `resolve_model_path()` (`32-68`).
- **Why suitable:** Selection rules are deterministic over controlled filenames.
- **Mocks/setup:** Temporary model directory or patched model constants.
- **Normal cases:** Multiple numeric versions choose highest; dated numeric display name; legacy file fallback.
- **Invalid/edge cases:** Unrecognised filename; no numeric model; configured fallback only; no files.
- **Boundaries:** `v1`, `v2`, and double-digit version ordering.
- **Expected evidence:** Numeric version, display name, and selected path.

## 11.9 Duplicate notification prevention

- **Source/function:** `services/database.py`, `create_notification_once()` (`737-764`).
- **Why suitable:** It is a meaningful event rule that can be isolated in a temporary SQLite schema.
- **Mocks/setup:** Fresh temporary database initialised by `init_db()`.
- **Normal cases:** First event inserts; a different event type inserts.
- **Invalid/edge cases:** Same unread event type returns `None`; same type after mark-read inserts again.
- **Boundaries:** Same type with different title/message is still considered duplicate while unread.
- **Expected evidence:** Returned ID/`None`, row count, and unread count.

## 11.10 Retraining dataset validation

- **Source/function:** `services/retrain_worker.py`, `validate_dataset()` (`57-110`).
- **Why suitable:** It validates structure/count contracts without starting YOLO or a GPU job.
- **Mocks/setup:** Tiny temporary `train`/`val` folder trees with dummy supported files.
- **Normal cases:** Every expected class has train/val files and counts match expected original/feedback totals.
- **Invalid cases:** Missing split, no classes, empty train class, empty validation class, and mismatched totals.
- **Boundaries:** Exactly one file per required class and expected feedback count zero.
- **Expected evidence:** Returned actual count dictionary or exact exception type/message.

# 12. Recommended Functional and Integration Tests

| Feature | Recommended level | What to verify | Why it is not a strict unit test |
|---|---|---|---|
| Image upload workflow | Functional testing | Blank/unsupported/valid multipart request, saved image, result page, model-error message | It spans HTTP parsing, filesystem, pipeline, persistence, and template rendering |
| Browser camera classification | Functional testing | Mock frame POST, JSON result, saved camera image, feedback dialog data | It spans multipart HTTP, file storage, classification, and database writes |
| Physical/OpenCV camera | Hardware or camera testing | Device opening, feed stability, frame capture, lighting, permissions, fallback | Hardware and drivers are the behavior under test |
| Classification history filtering | Integration testing | Source/class/feedback/date/review filters against prepared records | SQL, feedback joins, route query parsing, and template output interact |
| Classification deletion | Integration testing | Correct DB cascade-by-code and safe source/retrain file removal | Transaction and two filesystem roots must remain consistent |
| Low-confidence review workflow | Integration testing | Only below-threshold/no-feedback rows appear and disappear after feedback | Requires classification flags, feedback absence, query, and route rendering |
| Developer Mode route protection | Functional testing | Protected route redirects off and succeeds on; operator routes remain accessible | Behavior exists at Flask request-hook and route level |
| Notification board | Functional testing | Events display, unread badge changes, mark-all-read works | Route, context processor, SQLite, and template state interact |
| Retraining start validation | Integration testing | Not-ready/already-running/start-failure branches with fake process | Readiness, dataset builder, logs, notifications, and process state interact |
| Retraining progress/cancellation | Integration testing | Fake process transitions, progress JSON, cancellation, final audit state | In-memory state, process, thread, file, API, and database interact |
| Model activation/rollback | Integration testing | Existing model selection updates DB/config/cache and future classifier path | Correctness requires several state holders to change together |
| Full operator journey | System testing | Landing -> camera -> result -> feedback -> history | It is an end-to-end workflow across the complete application |
| Full developer journey | System testing | Enable mode -> upload/review/settings/notifications/model management | It validates the assembled system, not one function |

# 13. Model and Retraining Testing Boundaries

## 13.1 Web application logic

Mocked predictions are sufficient to test upload/camera routing, decision thresholds, persistence arguments, feedback validation, review flags, readiness, progress, cancellation, and activation orchestration. These tests prove software behavior; they do not prove that the classifier recognises waste accurately.

## 13.2 Model prediction accuracy

Accuracy, precision/recall, confusion matrix, per-class accuracy, confidence calibration, and performance on unseen natural images belong under **Model evaluation**. They require a labelled hold-out test set that was not used for training or feedback-based retraining. A unit test must not assert that a real image will always produce a predetermined confidence percentage.

## 13.3 Full original training

`train_yolo26n.py` validation helpers can be unit tested, but the 100-epoch Ultralytics operation requires **Model evaluation** and **Performance testing**. Evidence should include dataset split, parameters, learning curves, best epoch, output weights, runtime, and hardware.

## 13.4 Feedback-based retraining

Readiness and dataset-count contracts are testable without training. A complete retraining run is **Integration testing**, **Performance testing**, and subsequent **Model evaluation**. Success requires worker exit code 0, a valid new model output, an active model-version row, used-feedback updates, completed log/notification, and evaluation showing whether the new model improved or regressed.

## 13.5 GPU compatibility

CUDA detection, compatible PyTorch build, NVIDIA driver, memory use, batch size, and training stability are environment concerns. They require **Performance testing** and manual environment verification, not normal unit testing.

## 13.6 Camera hardware

Browser permission behavior, webcam discovery, DirectShow/OpenCV fallback, frame rate, image quality, motion sensitivity, and lighting require **Hardware or camera testing**. Fake frames can test control flow but cannot prove physical reliability.

# 14. Suggested FYP Test-Plan Structure

## 14.1 Chapter 5 structure

```text
5.1 Testing Objectives and Environment
5.2 Unit Testing
    5.2.1 Classification Pipeline Orchestration
    5.2.2 Feedback Validation and Reward Assignment
    5.2.3 Confidence and Feedback Decision Support
    5.2.4 Stored-Image Path and Retraining-Copy Safety
    5.2.5 Class-Balanced Retraining Readiness
    5.2.6 Threshold Input Processing
    5.2.7 Retraining Progress-File Handling
    5.2.8 Model Version Naming and Selection
    5.2.9 Duplicate Notification Prevention
    5.2.10 Retraining Dataset Validation
5.3 Functional and Integration Testing
5.4 System Testing
5.5 User Acceptance Testing
5.6 Model Evaluation
5.7 Performance, GPU, and Camera Testing
5.8 Testing Results and Discussion
```

Ten unit-testing subsections are recommended. This is enough to represent the core deterministic logic without inflating the chapter with trivial getters or database CRUD.

## 14.2 Suggested unit-test table headers

| Unit-testing subsection | Suggested table headers |
|---|---|
| Classification Pipeline Orchestration | `TC-No`, `Predicted Category`, `Confidence`, `Decision-Support Result`, `Expected Stored/Returned Result`, `Actual Result`, `Status` |
| Feedback Validation and Reward Assignment | `TC-No`, `Feedback Option`, `Predicted Category`, `Correct Category`, `Expected Reward/Result`, `Actual Result`, `Status` |
| Confidence and Feedback Decision Support | `TC-No`, `YOLO Category`, `Confidence`, `Feedback Scores`, `Expected Final Decision`, `Actual Decision`, `Status` |
| Stored-Image Path and Retraining-Copy Safety | `TC-No`, `Stored Path`, `Correct Category`, `File State`, `Expected Path/Copy Result`, `Actual Result`, `Status` |
| Class-Balanced Retraining Readiness | `TC-No`, `Unused Count by Class`, `Threshold by Class`, `Expected Readiness/Missing`, `Actual Result`, `Status` |
| Threshold Input Processing | `TC-No`, `Threshold Mode`, `Submitted Value(s)`, `Expected Stored Thresholds`, `Actual Result`, `Status` |
| Retraining Progress-File Handling | `TC-No`, `Progress File State`, `JSON Content`, `Expected Status/Percent`, `Actual Result`, `Status` |
| Model Version Naming and Selection | `TC-No`, `Available Model Filenames`, `Expected Selected Model/Name`, `Actual Result`, `Status` |
| Duplicate Notification Prevention | `TC-No`, `Existing Event State`, `New Event Type`, `Expected Insert Result`, `Actual Result`, `Status` |
| Retraining Dataset Validation | `TC-No`, `Dataset Structure`, `Expected Counts`, `Expected Output/Exception`, `Actual Result`, `Status` |

## 14.3 Other test sections

- **Functional/integration tables:** use user input/request, precondition, expected page/API/database/file result, actual result, and status.
- **User Acceptance Testing:** use task, participant, expected usability outcome, participant result, comments, and acceptance status.
- **Model evaluation:** use model version, held-out dataset, metric, baseline result, candidate result, and interpretation.
- **Results/discussion:** distinguish passed software rules from observed model metrics and hardware constraints.

# 15. Important Accuracy Notes

## 15.1 "Reinforcement learning" terminology

The current `RLDecisionSupport` is **not a complete reinforcement-learning implementation**. It does not define an agent, environment state, actions, policy, exploration, Q-table, value function, or neural policy optimisation. It aggregates `+1/-1` user feedback scores and applies a deterministic rule to low-confidence classifications. In the report, the most accurate description is **feedback-based reward decision support** or **RL-inspired feedback decision support**.

## 15.2 Evidence of successful retraining

The code contains a real original-plus-feedback retraining pipeline and a real Ultralytics worker. However, a read-only inspection of the current SQLite database on 6 August 2026 found **11 retraining log rows, all with status `failed`**, no completed retraining log, and no retraining output path. The registered models are the three 24 June 2026 files (`waste_v1`, `waste_v2`, and legacy). Therefore, successful full feedback-based retraining is **implemented but not currently demonstrated by the stored audit evidence**. It should not be claimed as successfully validated until a completed run and post-training model evaluation are recorded.

## 15.3 Camera behavior

Browser camera classification is **motion-triggered still-image classification**, not continuous per-frame object detection. JavaScript checks motion every 1.2 seconds and posts one captured frame when the threshold and cooldown permit. The model is an image-classification model and does not locate multiple objects with bounding boxes in this workflow.

## 15.4 Model activation behavior

Activation verifies that the selected database row and file exist, then changes the active path and clears the model cache. It does **not** run validation data, compare accuracy, verify the model architecture/classes, or perform a test inference before activation. Rollback proves version switching, not model quality.

## 15.5 Developer Mode behavior

Developer Mode is controlled by `app_settings.developer_mode` and request hooks. There is no password, session identity, account, permission level, or authentication. It is an interface/operation mode and must not be described as administrative security.

## 15.6 Feedback-derived "accuracy"

The Class-Wise Accuracy Estimate is based only on submitted feedback for each predicted class. It is useful operational evidence but may be biased by which records users choose to review. It is not a replacement for accuracy measured on a fixed labelled test dataset.

## 15.7 Review threshold and final decision

`needs_review` is calculated from the original model prediction confidence, even when feedback support changes the final category. Thus a record can show an RL-supported final decision and still be flagged because its YOLO confidence was below `0.75`. At exactly `0.75`, it is not flagged.

# 16. Final Testing Recommendation

## Best functions for Unit Testing

Use the ten subsections in Section 11:

1. Classification pipeline orchestration
2. Feedback validation and reward assignment
3. Confidence and feedback decision support
4. Stored-image path and retraining-copy safety
5. Class-balanced retraining readiness
6. Threshold input processing
7. Retraining progress-file handling
8. Model version naming and selection
9. Duplicate notification prevention
10. Retraining dataset validation

## Features for Functional or Integration Testing

Test upload, mocked browser-camera capture, history filtering/deletion, review queue, Developer Mode guards, notification board, retraining start/progress/cancellation with a fake process, and model activation with temporary files/database as functional or integration features.

## Features for User Acceptance Testing

Ask representative users to complete camera classification, provide Correct/Incorrect feedback, find and filter history, review an uncertain result, enable Developer Mode, understand readiness/status messages, and switch a model version. Evaluate clarity, task completion, error recovery, and responsiveness rather than source-code branches.

## Results for Model Evaluation

Report hold-out top-1 accuracy, confusion matrix, per-class precision/recall/F1, representative correct/incorrect images, confidence distribution/calibration, baseline versus retrained results, and inference time. Keep these results separate from unit-test pass/fail tables.

## Features excluded from Unit Testing

Exclude full original YOLO training, full feedback-based retraining, actual GPU execution, real model accuracy, physical webcam reliability, complete browser workflows, visual usability, and end-to-end rollback from strict unit testing. Their supporting deterministic validators may still be unit tested.

## Recommended total

Use **10 focused unit-testing subsections**, followed by separate functional/integration, system, user acceptance, model evaluation, performance, and camera-testing evidence. This gives broad coverage while keeping each claim aligned with what the current code and test method can genuinely prove.
