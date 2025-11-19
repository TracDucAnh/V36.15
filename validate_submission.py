"""
Standalone submission format validator

Usage:
    python validate_submission.py public_test_submission.json

This script validates:
1. JSON structure matches train annotation format
2. All required fields present
3. Correct data types
4. Frame IDs are reasonable (not all 0-based indices)
5. Bbox coordinates are valid
"""

import json
import sys
from pathlib import Path


def validate_submission(submission_path: Path, train_gt_path: Path):
    """
    Validate submission format against train annotations
    """
    print("="*80)
    print("SUBMISSION FORMAT VALIDATOR")
    print("="*80)
    print()

    # Load submission
    print(f"Loading submission: {submission_path}")
    with open(submission_path, 'r') as f:
        submission = json.load(f)
    print(f"  ✓ Loaded {len(submission)} videos")

    # Load train GT as reference
    print(f"Loading train GT: {train_gt_path}")
    with open(train_gt_path, 'r') as f:
        train_gt = json.load(f)
    print(f"  ✓ Loaded {len(train_gt)} videos (reference)")
    print()

    train_example = train_gt[0]

    # Validation checks
    errors = []
    warnings = []

    print("="*80)
    print("VALIDATION CHECKS")
    print("="*80)
    print()

    # Check 1: Top-level structure
    print("[1/7] Top-level structure")
    if not isinstance(submission, list):
        errors.append("Submission must be a list")
        print("  ✗ Submission is not a list")
    else:
        print(f"  ✓ Submission is list with {len(submission)} entries")

    # Check 2: Video entry keys
    print("\n[2/7] Video entry structure")
    for i, video_entry in enumerate(submission):
        if not isinstance(video_entry, dict):
            errors.append(f"Video {i}: Entry is not a dict")
            continue

        if 'video_id' not in video_entry:
            errors.append(f"Video {i}: Missing 'video_id'")
        if 'annotations' not in video_entry:
            errors.append(f"Video {i}: Missing 'annotations'")
        elif not isinstance(video_entry['annotations'], list):
            errors.append(f"Video {i}: 'annotations' must be list")

        # Check for extra keys
        extra_keys = set(video_entry.keys()) - {'video_id', 'annotations'}
        if extra_keys:
            warnings.append(f"Video {i}: Extra keys {extra_keys}")

    if errors:
        print(f"  ✗ Found {len(errors)} errors")
    else:
        print(f"  ✓ All video entries have correct structure")

    # Check 3: Annotation segments
    print("\n[3/7] Annotation segment structure")
    for video_entry in submission:
        video_id = video_entry.get('video_id', 'UNKNOWN')

        if 'annotations' not in video_entry:
            continue

        annotations = video_entry['annotations']

        if len(annotations) == 0:
            warnings.append(f"{video_id}: Empty annotations (no detections)")
            continue

        for seg_idx, seg in enumerate(annotations):
            if not isinstance(seg, dict):
                errors.append(f"{video_id} segment {seg_idx}: Not a dict")
                continue

            if 'bboxes' not in seg:
                errors.append(f"{video_id} segment {seg_idx}: Missing 'bboxes'")
            elif not isinstance(seg['bboxes'], list):
                errors.append(f"{video_id} segment {seg_idx}: 'bboxes' not list")

            # Check for extra keys
            extra_keys = set(seg.keys()) - {'bboxes'}
            if extra_keys:
                warnings.append(f"{video_id} segment {seg_idx}: Extra keys {extra_keys}")

    if errors:
        print(f"  ✗ Found {len(errors)} errors")
    else:
        print(f"  ✓ All segments have correct structure")

    # Check 4: Bbox structure
    print("\n[4/7] Bbox structure and keys")
    bbox_count = 0
    for video_entry in submission:
        video_id = video_entry.get('video_id', 'UNKNOWN')

        if 'annotations' not in video_entry:
            continue

        for seg_idx, seg in enumerate(video_entry['annotations']):
            if 'bboxes' not in seg:
                continue

            for bbox_idx, bbox in enumerate(seg['bboxes']):
                bbox_count += 1

                if not isinstance(bbox, dict):
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: Not a dict")
                    continue

                # Check required keys
                required_keys = {'frame', 'x1', 'y1', 'x2', 'y2'}
                missing_keys = required_keys - set(bbox.keys())
                if missing_keys:
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: Missing {missing_keys}")

                # Check extra keys
                extra_keys = set(bbox.keys()) - required_keys
                if extra_keys:
                    warnings.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: Extra keys {extra_keys}")

    if errors:
        print(f"  ✗ Found {len(errors)} errors")
    else:
        print(f"  ✓ All {bbox_count} bboxes have correct structure")

    # Check 5: Data types
    print("\n[5/7] Data types")
    for video_entry in submission:
        video_id = video_entry.get('video_id', 'UNKNOWN')

        if 'annotations' not in video_entry:
            continue

        for seg_idx, seg in enumerate(video_entry['annotations']):
            if 'bboxes' not in seg:
                continue

            for bbox_idx, bbox in enumerate(seg['bboxes'][:100]):  # Check first 100 per segment
                if 'frame' in bbox and not isinstance(bbox['frame'], int):
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: frame={bbox['frame']} not int")

                for key in ['x1', 'y1', 'x2', 'y2']:
                    if key in bbox and not isinstance(bbox[key], (int, float)):
                        errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: {key}={bbox[key]} not numeric")

    if errors:
        print(f"  ✗ Found {len(errors)} errors")
    else:
        print(f"  ✓ All data types are correct")

    # Check 6: Frame IDs
    print("\n[6/7] Frame ID validation")
    for video_entry in submission:
        video_id = video_entry.get('video_id', 'UNKNOWN')

        if 'annotations' not in video_entry or len(video_entry['annotations']) == 0:
            continue

        all_frames = []
        for seg in video_entry['annotations']:
            if 'bboxes' not in seg:
                continue
            frames = [b.get('frame', -1) for b in seg['bboxes']]
            all_frames.extend(frames)

        if len(all_frames) > 0:
            min_frame = min(all_frames)
            max_frame = max(all_frames)

            # Check for negative frames
            if min_frame < 0:
                errors.append(f"{video_id}: Negative frame ID ({min_frame})")

            # Warn if looks like 0-based indexing (starts at 0 with many frames)
            if min_frame == 0 and len(all_frames) > 100:
                warnings.append(f"{video_id}: Starts at frame 0 with {len(all_frames)} frames - verify not 0-based indexing!")

            print(f"  {video_id}: frames {min_frame}-{max_frame} ({len(all_frames)} total)")

    # Check 7: Bbox coordinates
    print("\n[7/7] Bbox coordinate validation")
    for video_entry in submission:
        video_id = video_entry.get('video_id', 'UNKNOWN')

        if 'annotations' not in video_entry:
            continue

        for seg_idx, seg in enumerate(video_entry['annotations']):
            if 'bboxes' not in seg:
                continue

            for bbox_idx, bbox in enumerate(seg['bboxes'][:100]):  # Check first 100
                x1 = bbox.get('x1')
                y1 = bbox.get('y1')
                x2 = bbox.get('x2')
                y2 = bbox.get('y2')

                # Check x1 < x2
                if x1 is not None and x2 is not None and x1 >= x2:
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: x1={x1} >= x2={x2}")

                # Check y1 < y2
                if y1 is not None and y2 is not None and y1 >= y2:
                    errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: y1={y1} >= y2={y2}")

                # Check non-negative
                for key, val in [('x1', x1), ('y1', y1), ('x2', x2), ('y2', y2)]:
                    if val is not None and val < 0:
                        errors.append(f"{video_id} seg{seg_idx} bbox{bbox_idx}: {key}={val} < 0")

    if errors:
        print(f"  ✗ Found {len(errors)} errors")
    else:
        print(f"  ✓ All bbox coordinates are valid")

    # Summary
    print()
    print("="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    print()

    if errors:
        print(f"✗ VALIDATION FAILED - {len(errors)} error(s)")
        print()
        print("Errors:")
        for i, err in enumerate(errors[:20], 1):
            print(f"  {i}. {err}")
        if len(errors) > 20:
            print(f"  ... and {len(errors)-20} more errors")
    else:
        print("✓ VALIDATION PASSED - No errors found")

    if warnings:
        print()
        print(f"⚠ {len(warnings)} warning(s):")
        for i, warn in enumerate(warnings[:10], 1):
            print(f"  {i}. {warn}")
        if len(warnings) > 10:
            print(f"  ... and {len(warnings)-10} more warnings")

    print()
    print("="*80)
    print("SUBMISSION STATISTICS")
    print("="*80)
    print()

    total_segments = sum(
        len(v.get('annotations', []))
        for v in submission
    )
    total_bboxes = sum(
        len(seg.get('bboxes', []))
        for v in submission
        for seg in v.get('annotations', [])
    )

    print(f"Total videos:   {len(submission)}")
    print(f"Total segments: {total_segments}")
    print(f"Total bboxes:   {total_bboxes}")
    print()

    for video in submission:
        video_id = video.get('video_id', 'UNKNOWN')
        annotations = video.get('annotations', [])
        num_segs = len(annotations)
        num_bboxes = sum(len(seg.get('bboxes', [])) for seg in annotations)

        if num_segs == 0:
            print(f"  {video_id:20s}: NO DETECTIONS")
        else:
            print(f"  {video_id:20s}: {num_segs} segments, {num_bboxes:4d} bboxes")

    print()
    print("="*80)

    if errors:
        print("✗ FIX ERRORS BEFORE SUBMITTING")
        print("="*80)
        return False
    else:
        print("✓ SUBMISSION IS VALID - READY TO SUBMIT")
        print("="*80)
        return True


def main():
    if len(sys.argv) < 2:
        print("Usage: python validate_submission.py <submission.json>")
        print()
        print("Example:")
        print("  python validate_submission.py public_test_submission.json")
        sys.exit(1)

    submission_path = Path(sys.argv[1])

    if not submission_path.exists():
        print(f"[ERROR] File not found: {submission_path}")
        sys.exit(1)

    train_gt_path = Path(r'D:\pythonlearn\video_retrieval\data\AeroEyes\train\annotations\annotations.json')

    if not train_gt_path.exists():
        print(f"[ERROR] Train GT not found: {train_gt_path}")
        sys.exit(1)

    valid = validate_submission(submission_path, train_gt_path)

    sys.exit(0 if valid else 1)


if __name__ == '__main__':
    main()
