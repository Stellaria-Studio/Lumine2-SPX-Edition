import cv2
import numpy as np

SOURCE = (1920, 1080)
TARGET = (1280, 720)


def process_frame(frame):
    """Lumine2 client process_frame for 16:9 Full HD BGR/BGRA, including default JPEG."""
    if (frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] not in (3, 4)
            or frame.shape[1::-1] != SOURCE):
        raise ValueError("Expected native 1920x1080 8-bit color input. For smaller images use --height 720 or 360.")
    resized = cv2.resize(frame, TARGET, interpolation=cv2.INTER_LINEAR)
    if resized.shape[2] == 4:
        resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2BGR)
    ok, jpg = cv2.imencode(".jpg", resized)
    if not ok:
        raise ValueError("Failed to encode 720p observation")
    return jpg.tobytes()
