# YOLOv26n Classification Experiment

This folder is a separate YOLOv26n experiment that you can open and run on
its own.

It does not replace the current app model at:

```text
model/waste_yolov8s.pt
```

The experiment uses its own local folders when they exist:

```text
./input/
./dataset/
./model/
./output/
```

If `./dataset/` is missing, training stops with a clear error.

If `./yolo26n-cls.pt` is missing, training stops with a clear error.

## Dataset

The script prefers a dataset stored in this folder:

```text
./dataset
```

Expected classes:

- general
- glass
- metal
- paper_cardboard
- plastic

## Train

Run training from this folder:

```powershell
python train_yolov26n.py
```

Or run it from inside this folder:

```powershell
python train_yolov26n.py
```

Optional CPU-friendly example:

```powershell
python train_yolov26n.py --epochs 100 --imgsz 320 --batch 16 --device cpu
```

If `yolo26n-cls.pt` is not already cached, Ultralytics may need internet access
on the first run to download the base weights.

To keep everything inside this folder, put the starting weights at:

```text
./yolo26n-cls.pt
```

## Outputs

Training runs are saved inside:

```text
./runs/
```

The best trained model is copied to a timestamped file in:

```text
./model/waste_yolov26n_YYYYMMDD_HHMMSSffffff.pt
```

`main.py` automatically loads the newest file that matches that pattern.

## Test The Experiment Model

After training, test images from this folder's local `input/` folder:

```powershell
python main.py
```

Or run from inside this folder:

```powershell
python main.py
```

Prediction images and CSV results are saved inside:

```text
./output/
```
