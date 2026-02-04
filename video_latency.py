import cv2
import mediapipe as mp
import time

# Initialize MediaPipe Face Detection (The "Reflex" path)
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

cap = cv2.VideoCapture(0) # Uses your PC webcam

while cap.isOpened():
    start_time = time.perf_counter() # Start the "Brain" timer
    
    success, image = cap.read()
    if not success: break

    # Convert to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detection.process(image_rgb)

    # Calculate Latency
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    
    # Visual Feedback
    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            cv2.putText(image, f"Latency: {latency_ms:.2f}ms", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('BDX Brain Benchmark', image)
    if cv2.waitKey(5) & 0xFF == 27: break

cap.release()
