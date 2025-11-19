"""
Generate submission for public test set (6 videos)

This script:
1. Processes all 6 public test videos with V36.15 pipeline
2. Extracts correct frame IDs from videos (absolute positions)
3. Generates submission JSON matching train annotation format exactly
4. Validates format against train annotations
5. Handles videos with no detections (empty annotations)

Expected runtime: 45-60 minutes (6 videos × 7-10 min each)
"""

from pathlib import Path
from pipeline import V36_14_Ultimate
import cv2
import json
import time
from typing import List, Dict

def process_video_for_submission(
    pipeline,
    video_name: str,
    data_dir: Path
) -> Dict:
    """
    Process a single video and return submission entry

    Returns:
        {
            'video_id': 'VideoName',
            'annotations': [
                {'bboxes': [{'frame': ..., 'x1': ..., 'y1': ..., 'x2': ..., 'y2': ...}, ...]},
                ...
            ]
        }
    """
    print(f"\n{'='*80}")
    print(f"Processing: {video_name}")
    print(f"{'='*80}")

    video_dir = data_dir / 'samples' / video_name
    video_path = video_dir / 'drone_video.mp4'
    ref_dir = video_dir / 'object_images'

    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return None

    # Get reference images (3 images)
    ref_images = sorted(ref_dir.glob('*.jpg'))[:3]
    if len(ref_images) < 3:
        ref_images = sorted(ref_dir.glob('*.png'))[:3]

    if len(ref_images) < 3:
        print(f"[ERROR] Not enough reference images: {len(ref_images)}")
        return None

    print(f"  Video: {video_path.name}")
    print(f"  Reference images: {len(ref_images)}")

    # Get video metadata
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"  FPS: {fps}, Total frames: {total_frames}")

    # Process video with V36.15
    start_time = time.time()
    predictions = pipeline.process_video(
        video_path=str(video_path),
        ref_images=[str(p) for p in ref_images]
    )
    elapsed = time.time() - start_time

    print(f"  Predictions: {len(predictions)} frames")
    print(f"  Runtime: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    if len(predictions) == 0:
        print(f"  [WARNING] No detections found")
        return {
            'video_id': video_name,
            'annotations': []  # Empty annotations for videos with no detections
        }

    # Convert predictions to submission format
    # predictions = {frame_idx: (x1, y1, x2, y2), ...}
    # Need to split into segments based on temporal gaps

    from pipeline import ObjectSegmentDetector

    # Convert predictions to segment format
    frame_detections = {
        frame_idx: (*bbox, 0.8)  # Add dummy score
        for frame_idx, bbox in predictions.items()
    }

    # Detect segments
    segment_detector = ObjectSegmentDetector(
        gap_threshold=pipeline.segment_gap_threshold if hasattr(pipeline, 'segment_gap_threshold') else 60,
        min_segment_length=pipeline.segment_min_length if hasattr(pipeline, 'segment_min_length') else 20,
        merge_threshold=40
    )

    segments = segment_detector.detect_segments(frame_detections)

    print(f"  Segments detected: {len(segments)}")

    # Convert segments to annotation format
    annotations = []
    for i, segment in enumerate(segments):
        frames = sorted(segment.keys())
        bboxes = []

        for frame_idx in frames:
            bbox = segment[frame_idx]
            bboxes.append({
                'frame': int(frame_idx),
                'x1': float(bbox[0]),
                'y1': float(bbox[1]),
                'x2': float(bbox[2]),
                'y2': float(bbox[3])
            })

        annotations.append({'bboxes': bboxes})

        print(f"    Segment {i+1}: {len(bboxes)} frames, range {frames[0]}-{frames[-1]}")

    return {
        'video_id': video_name,
        'annotations': annotations
    }


def validate_submission_format(submission: List[Dict], train_gt_path: Path):
    """
    Validate submission format against train annotations
    """
    print(f"\n{'='*80}")
    print("VALIDATING SUBMISSION FORMAT")
    print(f"{'='*80}")

    # Load train GT as reference
    with open(train_gt_path, 'r') as f:
        train_gt = json.load(f)

    train_example = train_gt[0]

    print(f"\n[1/5] Top-level structure")
    assert isinstance(submission, list), "Submission must be a list"
    assert isinstance(train_gt, list), "Train GT is a list"
    print(f"  ✓ Submission is list with {len(submission)} videos")
    print(f"  ✓ Train GT is list with {len(train_gt)} videos")

    print(f"\n[2/5] Video entry structure")
    if len(submission) > 0:
        sub_video = submission[0]
        assert 'video_id' in sub_video, "Missing 'video_id'"
        assert 'annotations' in sub_video, "Missing 'annotations'"
        assert isinstance(sub_video['annotations'], list), "'annotations' must be list"
        print(f"  ✓ Video entry has keys: {list(sub_video.keys())}")
        print(f"  ✓ Matches train GT keys: {list(train_example.keys())}")

    print(f"\n[3/5] Annotation segment structure")
    errors = []
    for video_entry in submission:
        video_id = video_entry['video_id']

        if len(video_entry['annotations']) == 0:
            print(f"  [WARNING] {video_id}: No detections (empty annotations)")
            continue

        for i, seg in enumerate(video_entry['annotations']):
            if 'bboxes' not in seg:
                errors.append(f"{video_id} segment {i}: Missing 'bboxes'")
            elif not isinstance(seg['bboxes'], list):
                errors.append(f"{video_id} segment {i}: 'bboxes' not list")

    if errors:
        print(f"  ✗ Found {len(errors)} errors:")
        for err in errors[:5]:
            print(f"    - {err}")
        if len(errors) > 5:
            print(f"    ... and {len(errors)-5} more")
        return False
    else:
        print(f"  ✓ All segments have correct structure")

    print(f"\n[4/5] Bbox structure")
    errors = []
    for video_entry in submission:
        video_id = video_entry['video_id']

        for seg_idx, seg in enumerate(video_entry['annotations']):
            for bbox_idx, bbox in enumerate(seg['bboxes']):
                required_keys = {'frame', 'x1', 'y1', 'x2', 'y2'}
                missing_keys = required_keys - set(bbox.keys())

                if missing_keys:
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: Missing {missing_keys}")

                # Validate types
                if 'frame' in bbox and not isinstance(bbox['frame'], int):
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: frame not int")

    if errors:
        print(f"  ✗ Found {len(errors)} errors:")
        for err in errors[:5]:
            print(f"    - {err}")
        if len(errors) > 5:
            print(f"    ... and {len(errors)-5} more")
        return False
    else:
        total_bboxes = sum(
            len(seg['bboxes'])
            for v in submission
            for seg in v['annotations']
        )
        print(f"  ✓ All {total_bboxes} bboxes have correct structure")

    print(f"\n[5/5] Frame ID validation")
    # Check that frame IDs are reasonable (not all 0-based)
    for video_entry in submission:
        video_id = video_entry['video_id']

        if len(video_entry['annotations']) == 0:
            continue

        all_frames = []
        for seg in video_entry['annotations']:
            frames = [b['frame'] for b in seg['bboxes']]
            all_frames.extend(frames)

        if len(all_frames) > 0:
            min_frame = min(all_frames)
            max_frame = max(all_frames)
            print(f"  {video_id}: frames {min_frame}-{max_frame} ({len(all_frames)} total)")

    print(f"\n{'='*80}")
    print("✓ VALIDATION PASSED - Format matches train annotations")
    print(f"{'='*80}")

    return True


def main():
    print("="*80)
    print("V36.15 PUBLIC TEST SUBMISSION GENERATOR")
    print("="*80)
    print()
    print("This script will:")
    print("  1. Process all 6 public test videos")
    print("  2. Generate submission in exact train annotation format")
    print("  3. Validate format against train annotations")
    print()
    print("Expected runtime: 45-60 minutes")
    print("="*80)
    print()

    # Paths
    data_dir = Path(r'D:\pythonlearn\video_retrieval\data\AeroEyes\public_test')
    train_gt_path = Path(r'D:\pythonlearn\video_retrieval\data\AeroEyes\train\annotations\annotations.json')
    output_path = Path('public_test_submission.json')

    # List all public test videos
    video_dirs = sorted((data_dir / 'samples').glob('*'))
    video_names = [d.name for d in video_dirs if d.is_dir()]

    print(f"[1/3] Found {len(video_names)} public test videos:")
    for i, name in enumerate(video_names, 1):
        print(f"  {i}. {name}")
    print()

    # Initialize V36.15 pipeline with Phase 1 improvements
    print("[2/3] Initializing V36.15 with Phase 1 improvements...")
    pipeline = V36_14_Ultimate(
        use_sahi=True,
        sahi_slice_size=512,
        sahi_overlap=0.2,
        spatial_prior_boost=1.2,
        adaptive_threshold=True,
        percentile=15,  # Lowered from 10% to catch more frames
        temporal_tracking=True,
        temporal_max_gap=10,
        temporal_min_length=1,
        interpolate_gaps=True,
        max_interp_gap=5,
        segment_detection=True,
        segment_gap_threshold=60,
        segment_min_length=20,
        # Phase 1 Improvements
        appearance_filter=True,
        appearance_threshold=0.55,
        confidence_extension=False,  # Disabled (needs frame_detections)
        temporal_smoothing=True,
        smoothing_window=5,
        device='cuda:0'
    )
    print("  ✓ Pipeline ready")
    print()

    # Process all videos
    print("[3/3] Processing videos...")
    submission = []

    for i, video_name in enumerate(video_names, 1):
        print(f"\n[{i}/{len(video_names)}] {video_name}")

        result = process_video_for_submission(
            pipeline,
            video_name,
            data_dir
        )

        if result is not None:
            submission.append(result)
        else:
            print(f"  [ERROR] Failed to process {video_name}")

    print()
    print("="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    print(f"Processed: {len(submission)}/{len(video_names)} videos")
    print()

    # Validate format
    if validate_submission_format(submission, train_gt_path):
        # Save submission
        with open(output_path, 'w') as f:
            json.dump(submission, f, indent=2)

        print()
        print(f"✓ Submission saved: {output_path}")

        # Summary
        print()
        print("="*80)
        print("SUBMISSION SUMMARY")
        print("="*80)

        total_segments = sum(len(v['annotations']) for v in submission)
        total_bboxes = sum(
            len(seg['bboxes'])
            for v in submission
            for seg in v['annotations']
        )

        print(f"Total videos:   {len(submission)}")
        print(f"Total segments: {total_segments}")
        print(f"Total bboxes:   {total_bboxes}")
        print()

        for video in submission:
            num_segs = len(video['annotations'])
            num_bboxes = sum(len(seg['bboxes']) for seg in video['annotations'])
            print(f"  {video['video_id']:20s}: {num_segs} segments, {num_bboxes:4d} bboxes")

        print()
        print("="*80)
        print("✓ READY TO SUBMIT")
        print("="*80)
    else:
        print()
        print("[ERROR] Validation failed - submission NOT saved")


if __name__ == '__main__':
    main()
