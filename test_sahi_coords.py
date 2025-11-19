"""
Test if SAHI properly transforms bbox coordinates to full image
"""

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

# Load video and get one frame
video_path = r'D:\pythonlearn\video_retrieval\data\AeroEyes\public_test\samples\BlackBox_0\drone_video.mp4'
cap = cv2.VideoCapture(video_path)

# Get frame 5352 (first detection from submission)
cap.set(cv2.CAP_PROP_POS_FRAMES, 5352)
ret, frame = cap.read()
cap.release()

print(f"Frame shape: {frame.shape}")  # Should be (576, 1024, 3)
print()

# Load YOLO model via SAHI
detection_model = AutoDetectionModel.from_pretrained(
    model_type='yolov8',
    model_path='yolo11n.pt',
    confidence_threshold=0.1,
    device='cuda:0'
)

# Run SAHI
print("Running SAHI with slice_size=512, overlap=0.2...")
result = get_sliced_prediction(
    frame,
    detection_model,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
    verbose=1
)

print()
print(f"Total predictions: {len(result.object_prediction_list)}")
print()

# Check first 5 bboxes
print("First 5 bbox coordinates:")
for i, pred in enumerate(result.object_prediction_list[:5]):
    bbox = pred.bbox.to_xyxy()
    score = pred.score.value
    print(f"  {i+1}. ({bbox[0]:.1f}, {bbox[1]:.1f}) -> ({bbox[2]:.1f}, {bbox[3]:.1f})  score={score:.3f}")

print()
print(f"Expected: x coords in [0, 1024], y coords in [0, 576]")
print(f"If x2 ≈ 512, then SAHI is NOT transforming coordinates!")
