# YOLOv8 TFLite Android (Java)

Real-time object detection Android Studio project using:
- CameraX for live camera stream
- TensorFlow Lite Interpreter for inference
- Custom overlay for bounding boxes + labels

## Setup

1. Open `android-yolo-tflite` in Android Studio.
2. Put your model file at:
   - `app/src/main/assets/model.tflite`
3. Labels are already provided in:
   - `app/src/main/assets/labels.txt`
4. Sync Gradle and run on a real Android device.

## Notes

- The app expects YOLOv8-style output tensor shape:
  - `[1, 84, 8400]` or `[1, 8400, 84]`
- The postprocess assumes normalized XYWH boxes and applies class-wise NMS.
