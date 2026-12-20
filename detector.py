

from pathlib import Path

from ultralytics import YOLO


class FireSmokeDetector:
    """YOLO-based Fire and Smoke object detector."""

    CLASS_NAMES = {
        0: "Fire",
        1: "Smoke"
    }

    def __init__(self, model_path="models/best.pt", confidence=0.25):

        self.model_path = Path(model_path)
        self.confidence = confidence

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}. "
                "Place best.pt inside the models folder."
            )

        self.model = YOLO(str(self.model_path))

    def set_confidence(self, confidence):
        """Update the minimum detection confidence."""

        if not 0 <= confidence <= 1:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        self.confidence = confidence

    def detect_frame(self, frame):
        """
        Detect Fire and Smoke in one OpenCV frame.

        Returns:
            annotated_frame: Frame with bounding boxes.
            detections: List of detected objects.
            summary: Detection counts by class.
        """

        if frame is None or frame.size == 0:
            raise ValueError("Invalid or empty image frame.")

        result = self.model.predict(
            source=frame,
            conf=self.confidence,
            verbose=False
        )[0]

        # Draw bounding boxes without confidence values
        annotated_frame = result.plot(conf=False)

        detections = []

        summary = {
            "Fire": 0,
            "Smoke": 0
        }

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())

                class_name = self.CLASS_NAMES.get(
                    class_id,
                    f"Unknown_{class_id}"
                )

                x1, y1, x2, y2 = (
                    int(value)
                    for value in box.xyxy[0].tolist()
                )

                detection = {
                    "class": class_name,
                    "bbox": [x1, y1, x2, y2]
                }

                detections.append(detection)

                if class_name in summary:
                    summary[class_name] += 1

        return annotated_frame, detections, summary

    def detect_image(self, image):
        """Run detection on a single image."""

        return self.detect_frame(image)