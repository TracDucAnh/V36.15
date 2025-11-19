"""
Quick test script for Backpack_1 with V36.15 (WITH SEGMENTATION)

This script:
1. Runs V36.15 pipeline on Backpack_1
2. Detects object appearance/disappearance (segment detection)
3. Evaluates with correct ST-IoU calculation (flattened GT segments)
4. Saves submission JSON with multiple segments
5. Validates submission format

Expected runtime: 7-8 minutes
Expected ST-IoU: 25-35%
Expected segments: 4-6 (GT has 5)
"""

from pathlib import Path
from pipeline import V36_14_Ultimate, test_single_video
import time

def main():
    print("="*80)
    print("V36.15 WITH SEGMENTATION - Test on Backpack_1")
    print("="*80)
    print()
    print("Configuration:")
    print("  - SAHI: Enabled (512x512, overlap 0.2)")
    print("  - Adaptive threshold: Top 15% (lowered to catch more frames)")
    print("  - Temporal tracking: Enabled (gap=10)")
    print("  - Interpolation: Enabled (max_gap=5)")
    print("  - Spatial prior: 1.2x for top-left")
    print("  - Segment detection: Enabled (gap=60 frames, merge=40, min_len=20)")
    print("  - Outlier filtering: IMPROVED (cluster-based removal)")
    print("  ** PHASE 1 IMPROVEMENTS **")
    print("  - Appearance filter: Enabled (removes false positives)")
    print("  - Temporal smoothing: Enabled (reduces bbox jitter)")
    print()
    print("Expected runtime: 8-9 minutes (slightly slower due to improvements)")
    print("Expected segments: 4 (GT has 5)")
    print("Expected: Remove false segment at 1212-1345!")
    print("Expected ST-IoU: 58-62% (improved from 54%)")
    print("="*80)
    print()

    # Initialize pipeline with all features + PHASE 1 IMPROVEMENTS
    print("[1/3] Initializing V36.15 with PHASE 1 IMPROVEMENTS...")
    pipeline = V36_14_Ultimate(
        use_sahi=True,
        sahi_slice_size=512,
        sahi_overlap=0.2,
        spatial_prior_boost=1.2,
        adaptive_threshold=True,
        percentile=15,  # FIXED: lowered from 10% to 15%
        temporal_tracking=True,
        temporal_max_gap=10,
        temporal_min_length=1,
        interpolate_gaps=True,
        max_interp_gap=5,
        segment_detection=True,
        segment_gap_threshold=60,  # FIXED: tuned to 60 (was 70)
        segment_min_length=20,     # FIXED: raised from 10 to 20
        # Phase 1 Improvements (NEW!)
        appearance_filter=True,      # Filter false positive segments
        appearance_threshold=0.55,   # Similarity threshold
        confidence_extension=False,  # Disabled (needs frame_detections)
        temporal_smoothing=True,     # Smooth bbox trajectories
        smoothing_window=5,          # Moving average window
        device='cuda:0'
    )
    print()

    # Test on Backpack_1
    print("[2/3] Running test on Backpack_1...")
    data_dir = Path(r'D:\\pythonlearn\\video_retrieval\\data\\AeroEyes\\train')

    start_time = time.time()
    result = test_single_video(
        pipeline,
        video_name='Backpack_1',
        data_dir=data_dir,
        save_submission=True
    )
    elapsed_time = time.time() - start_time

    if result is None:
        print("\\n[ERROR] Test failed!")
        return

    print()
    print("[3/3] Validating submission format...")

    # Validate submission
    import json
    with open('submission_Backpack_1.json', 'r') as f:
        submission = json.load(f)

    # Check format
    assert isinstance(submission, list), "Submission must be a list"
    assert len(submission) == 1, "Should have 1 video"
    assert submission[0]['video_id'] == 'Backpack_1'
    assert 'detections' in submission[0]
    assert isinstance(submission[0]['detections'], list)

    # Report segments
    num_segments = len(submission[0]['detections'])
    print(f"[OK] Submission has {num_segments} segment(s)")

    if num_segments > 0:
        total_bboxes = sum(len(det['bboxes']) for det in submission[0]['detections'])
        print(f"[OK] Total bboxes across all segments: {total_bboxes}")

        # Show segment details
        print(f"\\nSegment details:")
        for i, det in enumerate(submission[0]['detections'][:10]):
            frames = [b['frame'] for b in det['bboxes']]
            print(f"  Segment {i+1}: {len(frames):4d} frames, range {min(frames):4d}-{max(frames):4d}")

        if len(submission[0]['detections']) > 10:
            print(f"  ... and {num_segments-10} more segments")

    print(f"\\n[OK] Submission format is VALID")
    print()

    # Summary
    print("="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Video:            Backpack_1")
    print(f"Runtime:          {elapsed_time/60:.1f} minutes")
    print(f"GT segments:      5")
    print(f"Predicted segments: {num_segments}")
    print(f"GT frames:        {result['gt_frames']}")
    print(f"Predicted frames: {result['predicted_frames']}")
    print(f"Intersect frames: {result['intersect_frames']}")
    print(f"ST-IoU:           {result['st_iou']*100:.2f}%")
    print(f"Precision:        {result['precision']*100:.2f}%")
    print(f"Recall:           {result['recall']*100:.2f}%")
    print()
    print("Output files:")
    print("  - submission_Backpack_1.json (submission format with segments)")
    print()

    # Performance assessment
    st_iou_pct = result['st_iou'] * 100
    if st_iou_pct >= 30:
        print("Performance: EXCELLENT (>=30%)")
    elif st_iou_pct >= 25:
        print("Performance: GOOD (25-30%)")
    elif st_iou_pct >= 20:
        print("Performance: MODERATE (20-25%)")
    elif st_iou_pct >= 10:
        print("Performance: LOW (10-20%)")
    else:
        print("Performance: VERY LOW (<10%)")

    # Segment assessment
    if abs(num_segments - 5) <= 2:
        print(f"Segmentation: GOOD ({num_segments} segments, GT has 5)")
    else:
        print(f"Segmentation: NEEDS TUNING ({num_segments} segments, GT has 5)")

    print("="*80)


if __name__ == '__main__':
    main()
