"""
Debug bbox coordinates from process_video()
"""

from pathlib import Path
from pipeline import V36_14_Ultimate
import cv2

# Initialize pipeline
pipeline = V36_14_Ultimate(
    use_sahi=True,
    sahi_slice_size=512,
    sahi_overlap=0.2,
    device='cuda:0'
)

# Process BlackBox_0
video_path = r'D:\pythonlearn\video_retrieval\data\AeroEyes\public_test\samples\BlackBox_0\drone_video.mp4'
ref_dir = Path(r'D:\pythonlearn\video_retrieval\data\AeroEyes\public_test\samples\BlackBox_0\object_images')
ref_images = [str(p) for p in sorted(ref_dir.glob('*.jpg'))[:3]]

print("Processing BlackBox_0...")
predictions = pipeline.process_video(video_path, ref_images)

print(f"\nTotal predictions: {len(predictions)}")

if len(predictions) > 0:
    print("\nFirst 10 predictions (directly from process_video):")
    for i, (frame_idx, bbox) in enumerate(sorted(predictions.items())[:10]):
        print(f"  Frame {frame_idx}: ({bbox[0]:.1f}, {bbox[1]:.1f}) -> ({bbox[2]:.1f}, {bbox[3]:.1f})")

    # Check video resolution
    cap = cv2.VideoCapture(video_path)
    h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()

    print(f"\nVideo resolution: {w}×{h}")
    print(f"Expected bbox range: x in [0, {w}], y in [0, {h}]")

    # Check if any bbox exceeds 512
    all_x2 = [bbox[2] for bbox in predictions.values()]
    max_x2 = max(all_x2)
    print(f"\nMax x2 in predictions: {max_x2:.1f}")

    if max_x2 < 600:
        print("❌ BBOX COORDINATES ARE WRONG (x2 < 600, likely tile coordinates!)")
    else:
        print("✓ BBOX COORDINATES LOOK CORRECT")
