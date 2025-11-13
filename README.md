# Known Faces Security Demo

This project combines face recognition with YOLO-based person detection to recognize known individuals from a webcam feed. Encodings for known faces are generated once and stored in a pickle file. During runtime, YOLO narrows detections to people before the face recognition step attempts to match against the stored encodings.

## Features
- Generate face encodings from labeled images and persist them for later use.
- Run a real-time security feed that detects people with YOLOv3 and recognizes faces with the `face_recognition` library.
- Click on a detected face to surface custom detail overlays for that identity.

## Requirements
- Python 3.8+
- OpenCV (`opencv-python`)
- `face_recognition` and its dependency `dlib`
- NumPy
- YOLOv3 weights (`yolov3.weights`), configuration (`yolov3.cfg`), and class labels (`coco.names`)

Install Python dependencies:

```bash
pip install opencv-python face_recognition numpy
```

Installing `face_recognition` can require CMake and Visual Studio Build tools on Windows. Refer to the [face_recognition installation guide](https://github.com/ageitgey/face_recognition#installation) if you run into build errors.

## Preparing Known Faces
1. Place labeled images for each person you want to recognize.
2. Update the `face_images` dictionary in `known_faces.py` with the display name as the key and the absolute or relative path to the image as the value.
3. Run `known_faces.py` to generate `known_faces.pkl`. The script currently writes to an absolute path—adjust the output path to a location inside the project (for example `known_faces.pkl` in the root folder) before running.

## Running Real-Time Recognition
1. Make sure the YOLO files (`yolov3.weights`, `yolov3.cfg`, `coco.names`) exist and update the hard-coded paths in `testingfyp.py` to point to their locations.
2. Update the path used to load `known_faces.pkl` so it matches where you saved it.
3. Launch the webcam pipeline:

```bash
python testingfyp.py
```

Press `q` while the window is focused to exit. Clicking on a labeled face will open a details window populated from the `details` dictionary in `testingfyp.py`.

## Customization Tips
- Replace the absolute paths in both scripts with paths relative to this repository for easier portability.
- Extend the `details` dictionary to show richer information per person.
- Retrain or swap the detection model if you want a faster or more compact detector than YOLOv3.

## Repository Description
Suggested GitHub description:

> Real-time YOLO + face_recognition demo that labels known faces from a webcam feed.


