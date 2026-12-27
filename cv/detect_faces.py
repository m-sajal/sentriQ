"""Step 1 of SentriQ: open a camera and draw a box around every face.

Run from the sentriQ folder:
    python cv/detect_faces.py                        (laptop webcam)
    python cv/detect_faces.py http://PI-ADDRESS/...  (Raspberry Pi stream)

Press q in the video window to stop.
"""

import sys
from pathlib import Path

import cv2

MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
MIN_SCORE = 0.8  # how sure the model must be (0 to 1) before we accept a face


def load_detector():
    """Load the ready-trained face detection model from its file."""
    # The size here is a placeholder. find_faces sets the real one for each frame.
    return cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (320, 320), MIN_SCORE)


def find_faces(detector, frame):
    """Return a list of faces, each one as (x, y, width, height, score)."""
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:  # OpenCV gives None, not an empty list, when nobody is there
        return []
    # Each face is a row of 15 numbers: 4 for the box, 10 for the eyes, nose and
    # mouth corners, and the last one is the score.
    return [(*[int(n) for n in face[:4]], float(face[14])) for face in faces]


def draw_faces(frame, faces):
    """Draw a green box and the score on the frame for every face."""
    green = (0, 255, 0)  # OpenCV orders colours blue, green, red
    for x, y, w, h, score in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), green, 2)
        cv2.putText(frame, f"{score:.2f}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, green, 2)


def main():
    # 0 means the first webcam. A web address means a network stream.
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        sys.exit(f"Could not open the camera: {source}")

    detector = load_detector()
    while True:
        ok, frame = camera.read()
        if not ok:
            print("No more frames from the camera.")
            break
        faces = find_faces(detector, frame)
        draw_faces(frame, faces)
        cv2.imshow("SentriQ (press q to stop)", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
