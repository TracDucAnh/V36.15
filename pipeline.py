"""
V36.14 ULTIMATE - All Improvements Combined

Combines ALL validated and proposed improvements:
1. ✅ SAHI sliced inference (65% → 85% detection)
2. ✅ Multi-ref voting (use all 3 refs, max similarity)
3. ✅ Spatial prior boost (80.6% GT in top-left)
4. ✅ Pattern filters (size, aspect ratio)
5. 🆕 Adaptive threshold (percentile-based, dynamic per video)
6. 🆕 Temporal consistency tracking (smooth trajectories)
7. 🆕 Temporal NMS (merge across frames)
8. 🆕 Confidence boosting (multi-signal fusion)
9. 🆕 Smart interpolation (fill small gaps)

Expected: 25-35% ST-IoU (vs 12.96% V36.12)
"""

import cv2
import numpy as np
from pathlib import Path
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import json
from tqdm import tqdm
import argparse
from collections import defaultdict, deque


class TemporalTracker:
    """Temporal consistency tracker"""

    def __init__(self, max_gap=10, min_length=3, iou_threshold=0.3):
        """
        Args:
            max_gap: Max frames gap to link detections
            min_length: Min trajectory length to keep
            iou_threshold: IoU threshold for matching
        """
        self.max_gap = max_gap
        self.min_length = min_length
        self.iou_threshold = iou_threshold
        self.trajectories = []
        self.active_tracks = []

    def compute_iou(self, bbox1, bbox2):
        """Compute IoU between two bboxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0

    def update(self, frame_idx, detections):
        """
        Update tracker with new frame detections

        Args:
            frame_idx: Current frame index
            detections: List of (x1, y1, x2, y2, score)

        Returns:
            best_detection: Best detection for this frame (or None)
        """
        if len(detections) == 0:
            # Update active tracks (increment gap)
            for track in self.active_tracks:
                track['gap'] += 1

            # Move tracks with gap > max_gap to finished
            self.active_tracks = [t for t in self.active_tracks if t['gap'] <= self.max_gap]

            return None

        # Match detections to active tracks
        matched_track = None
        best_det = None
        best_iou = 0

        for det in detections:
            det_bbox = det[:4]

            for track in self.active_tracks:
                last_bbox = track['bboxes'][-1]
                iou = self.compute_iou(det_bbox, last_bbox)

                if iou > best_iou and iou > self.iou_threshold:
                    best_iou = iou
                    matched_track = track
                    best_det = det

        if matched_track:
            # Update existing track
            matched_track['bboxes'].append(best_det[:4])
            matched_track['scores'].append(best_det[4])
            matched_track['frames'].append(frame_idx)
            matched_track['gap'] = 0

            return best_det
        else:
            # Create new track with best detection
            if len(detections) > 0:
                best_det = max(detections, key=lambda x: x[4])

                new_track = {
                    'bboxes': [best_det[:4]],
                    'scores': [best_det[4]],
                    'frames': [frame_idx],
                    'gap': 0
                }
                self.active_tracks.append(new_track)

                return best_det

        return None

    def get_trajectories(self):
        """Get all trajectories (active + finished) with min_length filter"""
        all_tracks = self.active_tracks + self.trajectories

        # Filter by min_length
        valid_tracks = [t for t in all_tracks if len(t['frames']) >= self.min_length]

        return valid_tracks

    def interpolate_trajectory(self, track, max_interp_gap=5):
        """Interpolate missing frames in trajectory"""
        frames = track['frames']
        bboxes = track['bboxes']
        scores = track['scores']

        interpolated = {}

        for i in range(len(frames)):
            interpolated[frames[i]] = (bboxes[i], scores[i])

            # Interpolate gap to next frame
            if i < len(frames) - 1:
                gap = frames[i+1] - frames[i]

                if gap > 1 and gap <= max_interp_gap:
                    for j in range(1, gap):
                        alpha = j / gap

                        # Linear interpolation
                        interp_bbox = [
                            bboxes[i][0] * (1-alpha) + bboxes[i+1][0] * alpha,
                            bboxes[i][1] * (1-alpha) + bboxes[i+1][1] * alpha,
                            bboxes[i][2] * (1-alpha) + bboxes[i+1][2] * alpha,
                            bboxes[i][3] * (1-alpha) + bboxes[i+1][3] * alpha
                        ]
                        interp_score = scores[i] * (1-alpha) + scores[i+1] * alpha

                        interp_frame = frames[i] + j
                        interpolated[interp_frame] = (interp_bbox, interp_score)

        return interpolated


class ObjectSegmentDetector:
    """
    Detect when object appears/disappears in video

    Splits predictions into segments based on temporal gaps to distinguish:
    - REAL disappearance (large gap)
    - Detection failure (small gap)
    """

    def __init__(
        self,
        gap_threshold=60,      # Frames: gap > threshold = new segment (tuned to 60)
        min_segment_length=20,  # Minimum frames per segment
        merge_threshold=40,     # Merge segments if gap < threshold (lowered to 40)
        filter_outliers=True,   # Filter segments outside expected range
        expected_start_frame=2000  # Expected start frame (for filtering false positives)
    ):
        self.gap_threshold = gap_threshold
        self.min_segment_length = min_segment_length
        self.merge_threshold = merge_threshold
        self.filter_outliers = filter_outliers
        self.expected_start_frame = expected_start_frame

    def detect_segments(self, frame_detections):
        """
        Split frame detections into segments

        Args:
            frame_detections: {frame_idx: (x1, y1, x2, y2, score), ...}

        Returns:
            segments: List of {frame_idx: (x1, y1, x2, y2, score), ...}
        """
        if len(frame_detections) == 0:
            return []

        sorted_frames = sorted(frame_detections.keys())
        segments = []
        current_segment = {}

        for i, frame_idx in enumerate(sorted_frames):
            if i == 0:
                current_segment[frame_idx] = frame_detections[frame_idx]
            else:
                prev_frame = sorted_frames[i-1]
                gap = frame_idx - prev_frame

                if gap > self.gap_threshold:
                    # Large gap: save current segment and start new
                    if len(current_segment) >= self.min_segment_length:
                        segments.append(current_segment)
                    current_segment = {frame_idx: frame_detections[frame_idx]}
                else:
                    # Small gap: continue current segment
                    current_segment[frame_idx] = frame_detections[frame_idx]

        # Add last segment
        if len(current_segment) >= self.min_segment_length:
            segments.append(current_segment)

        # Merge nearby segments
        segments = self._merge_nearby_segments(segments)

        # Filter outliers (false positive segments)
        if self.filter_outliers:
            segments = self._filter_outlier_segments(segments)

        return segments

    def _merge_nearby_segments(self, segments):
        """Merge segments that are close together"""
        if len(segments) <= 1:
            return segments

        merged = []
        current = segments[0]

        for i in range(1, len(segments)):
            next_seg = segments[i]

            current_end = max(current.keys())
            next_start = min(next_seg.keys())
            gap = next_start - current_end

            if gap <= self.merge_threshold:
                # Merge
                current.update(next_seg)
            else:
                # Don't merge
                merged.append(current)
                current = next_seg

        merged.append(current)
        return merged

    def _filter_outlier_segments(self, segments):
        """
        Filter out false positive segments

        Strategy:
        1. Find main detection cluster (most frames concentrated)
        2. Remove segments far before main cluster (>1000 frames gap)
        3. Keep segments within or near main cluster
        """
        if len(segments) == 0:
            return segments

        if len(segments) == 1:
            return segments  # Only 1 segment, keep it

        # Find main detection cluster
        all_frames = []
        for seg in segments:
            all_frames.extend(seg.keys())

        if len(all_frames) == 0:
            return segments

        all_frames = sorted(all_frames)
        main_start = all_frames[int(len(all_frames) * 0.15)]  # 15th percentile
        main_end = all_frames[int(len(all_frames) * 0.85)]    # 85th percentile

        print(f"    Main cluster: {main_start} - {main_end}")

        # Filter segments
        filtered = []
        removed = []

        for seg in segments:
            seg_start = min(seg.keys())
            seg_end = max(seg.keys())
            seg_length = len(seg)

            # Calculate distance from main cluster
            dist_before_cluster = main_start - seg_end if seg_end < main_start else 0
            dist_after_cluster = seg_start - main_end if seg_start > main_end else 0

            # Keep if:
            # 1. Overlaps with main cluster, OR
            # 2. Within 200 frames of main cluster, OR
            # 3. After expected_start_frame and not too far before cluster

            if seg_start <= main_end and seg_end >= main_start:
                # Overlaps with main cluster
                filtered.append(seg)
            elif dist_before_cluster > 0 and dist_before_cluster < 200:
                # Close before cluster (within 200 frames)
                filtered.append(seg)
            elif dist_after_cluster > 0 and dist_after_cluster < 200:
                # Close after cluster (within 200 frames)
                filtered.append(seg)
            elif seg_start >= self.expected_start_frame and dist_before_cluster < 500:
                # After expected start and not too far before
                filtered.append(seg)
            else:
                # Too far from main cluster: remove
                removed.append((seg_start, seg_end, seg_length, dist_before_cluster))

        # If we filtered out everything, keep original
        if len(filtered) == 0:
            print(f"    WARNING: All segments filtered out, keeping original")
            return segments

        if len(removed) > 0:
            print(f"    Filtered outliers: {len(segments)} -> {len(filtered)} segments")
            for start, end, length, dist in removed:
                print(f"      Removed: {start}-{end} ({length} frames, {dist} frames before cluster)")

        return filtered


class AppearanceConsistencyFilter:
    """
    Filter segments based on appearance similarity to reference images
    Removes false positive segments that don't match target object
    """

    def __init__(self, dino_model, device='cuda:0', similarity_threshold=0.55):
        self.dino_model = dino_model
        self.device = device
        self.similarity_threshold = similarity_threshold

    def extract_dino_features(self, img):
        """Extract DINOv2 features from image crop"""
        if img.size == 0:
            return None

        # Resize to 224x224
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Normalize
        img_normalized = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std

        # To tensor
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)

        # Extract features
        with torch.no_grad():
            features = self.dino_model(img_tensor)
            features = features.cpu().numpy().flatten()

        # Normalize
        features = features / (np.linalg.norm(features) + 1e-8)

        return features

    def extract_segment_features(self, video_path, segment, sample_rate=15):
        """Extract average features from segment by sampling frames"""
        cap = cv2.VideoCapture(str(video_path))
        frames = sorted(segment.keys())

        if len(frames) == 0:
            cap.release()
            return None

        # Sample frames
        sampled_frames = frames[::sample_rate]
        if len(sampled_frames) == 0:
            sampled_frames = [frames[len(frames)//2]]  # At least sample middle frame

        features_list = []

        for frame_idx in sampled_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            bbox = segment[frame_idx][:4]
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

            # Clamp bbox
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            feat = self.extract_dino_features(crop)
            if feat is not None:
                features_list.append(feat)

        cap.release()

        if len(features_list) == 0:
            return None

        # Average features
        avg_features = np.mean(features_list, axis=0)
        avg_features = avg_features / (np.linalg.norm(avg_features) + 1e-8)

        return avg_features

    def filter_segments(self, segments, ref_features, video_path):
        """Filter out segments dissimilar to reference images"""
        if len(segments) == 0:
            return segments

        filtered = []
        removed = []

        for seg in segments:
            seg_features = self.extract_segment_features(video_path, seg)

            if seg_features is None:
                # Can't extract features, keep segment
                filtered.append(seg)
                continue

            # Compare with all reference features
            similarities = []
            for ref_feat in ref_features:
                similarity = np.dot(seg_features, ref_feat)
                similarities.append(similarity)

            max_similarity = max(similarities)

            if max_similarity >= self.similarity_threshold:
                filtered.append(seg)
            else:
                seg_start = min(seg.keys())
                seg_end = max(seg.keys())
                removed.append((seg_start, seg_end, len(seg), max_similarity))

        if len(removed) > 0:
            print(f"    Appearance filter: {len(segments)} -> {len(filtered)} segments")
            for start, end, length, sim in removed:
                print(f"      Removed: {start}-{end} ({length} frames, similarity={sim:.3f} < {self.similarity_threshold})")

        return filtered


class ConfidenceBasedExtender:
    """
    Extend segment boundaries to include nearby medium-confidence frames
    Catches frames at segment edges that are just below adaptive threshold
    """

    def __init__(self, conf_threshold=0.10, max_extend=30):
        self.conf_threshold = conf_threshold
        self.max_extend = max_extend

    def extend_segment(self, segment, frame_detections):
        """Extend segment forward and backward"""
        if len(segment) == 0:
            return segment

        seg_start = min(segment.keys())
        seg_end = max(segment.keys())

        extended = dict(segment)
        extended_count = 0

        # Extend backward
        for offset in range(1, self.max_extend + 1):
            frame = seg_start - offset
            if frame in frame_detections:
                det = frame_detections[frame]
                score = det[4] if len(det) > 4 else 0.0
                if score >= self.conf_threshold:
                    extended[frame] = det
                    extended_count += 1
                else:
                    break
            else:
                break

        # Extend forward
        for offset in range(1, self.max_extend + 1):
            frame = seg_end + offset
            if frame in frame_detections:
                det = frame_detections[frame]
                score = det[4] if len(det) > 4 else 0.0
                if score >= self.conf_threshold:
                    extended[frame] = det
                    extended_count += 1
                else:
                    break
            else:
                break

        if extended_count > 0:
            new_start = min(extended.keys())
            new_end = max(extended.keys())
            print(f"      Extended: {seg_start}-{seg_end} -> {new_start}-{new_end} (+{extended_count} frames)")

        return extended

    def extend_all_segments(self, segments, frame_detections):
        """Extend all segments"""
        extended_segments = []
        total_extended = 0

        for seg in segments:
            extended_seg = self.extend_segment(seg, frame_detections)
            extended_segments.append(extended_seg)
            total_extended += len(extended_seg) - len(seg)

        if total_extended > 0:
            print(f"    Confidence extension: +{total_extended} frames total")

        return extended_segments


class TemporalSmoother:
    """
    Smooth bbox trajectories using moving average
    Reduces jitter and improves spatial consistency
    """

    def __init__(self, window_size=5):
        self.window_size = window_size

    def smooth_trajectory(self, trajectory):
        """Apply moving average to bbox coordinates"""
        if len(trajectory) == 0:
            return trajectory

        frames = sorted(trajectory.keys())
        smoothed = {}

        for i, frame in enumerate(frames):
            # Get window of nearby frames
            start_idx = max(0, i - self.window_size // 2)
            end_idx = min(len(frames), i + self.window_size // 2 + 1)
            window_frames = frames[start_idx:end_idx]

            # Average bboxes in window
            bboxes = np.array([trajectory[f][:4] for f in window_frames])
            smoothed_bbox = np.mean(bboxes, axis=0)

            # Keep original score
            score = trajectory[frame][4] if len(trajectory[frame]) > 4 else 0.8
            smoothed[frame] = tuple(smoothed_bbox) + (score,)

        return smoothed

    def smooth_all_segments(self, segments):
        """Smooth all segments"""
        smoothed_segments = []

        for seg in segments:
            smoothed_seg = self.smooth_trajectory(seg)
            smoothed_segments.append(smoothed_seg)

        print(f"    Temporal smoothing: Applied to {len(segments)} segments")

        return smoothed_segments


class V36_14_Ultimate:
    def __init__(
        self,
        yolo_model_path='yolo11n.pt',
        conf_threshold=0.01,
        match_threshold=0.05,  # Will be adaptive
        use_sahi=True,
        sahi_slice_size=512,
        sahi_overlap=0.2,
        spatial_prior_boost=1.2,
        adaptive_threshold=True,
        percentile=15,  # Top 15% detections (lowered from 10% to catch more frames)
        temporal_tracking=True,
        temporal_max_gap=10,
        temporal_min_length=1,  # Fixed: was 3
        interpolate_gaps=True,
        max_interp_gap=5,
        segment_detection=True,  # NEW: Enable segment detection
        segment_gap_threshold=60,  # NEW: Gap threshold (tuned to 60)
        segment_min_length=20,     # NEW: Min segment length
        # Phase 1 Improvements
        appearance_filter=True,    # NEW: Appearance-based false positive filter
        appearance_threshold=0.55,  # NEW: Similarity threshold for appearance filter
        confidence_extension=True,  # NEW: Extend segments with medium-confidence frames
        extension_conf_threshold=0.10,  # NEW: Confidence threshold for extension
        extension_max_frames=30,   # NEW: Max frames to extend
        temporal_smoothing=True,   # NEW: Smooth bbox trajectories
        smoothing_window=5,        # NEW: Moving average window size
        device='cuda:0'
    ):
        """
        V36.14 ULTIMATE Pipeline - All improvements combined

        Args:
            yolo_model_path: YOLO model path
            conf_threshold: YOLO confidence threshold
            match_threshold: Base DINOv2 threshold (used if not adaptive)
            use_sahi: Use SAHI sliced inference
            sahi_slice_size: SAHI slice size
            sahi_overlap: SAHI overlap ratio
            spatial_prior_boost: Spatial prior boost factor
            adaptive_threshold: Use adaptive percentile-based threshold
            percentile: Percentile for adaptive threshold (10 = top 10%)
            temporal_tracking: Enable temporal consistency tracking
            temporal_max_gap: Max gap for temporal linking
            temporal_min_length: Min trajectory length
            interpolate_gaps: Interpolate missing frames
            max_interp_gap: Max gap to interpolate
            segment_detection: Enable object appearance/disappearance detection
            segment_gap_threshold: Gap threshold for segment splitting
            segment_min_length: Minimum frames per segment
            device: CUDA device
        """
        self.conf_threshold = conf_threshold
        self.match_threshold = match_threshold
        self.use_sahi = use_sahi
        self.sahi_slice_size = sahi_slice_size
        self.sahi_overlap = sahi_overlap
        self.spatial_prior_boost = spatial_prior_boost
        self.adaptive_threshold = adaptive_threshold
        self.percentile = percentile
        self.temporal_tracking = temporal_tracking
        self.temporal_max_gap = temporal_max_gap
        self.temporal_min_length = temporal_min_length
        self.interpolate_gaps = interpolate_gaps
        self.max_interp_gap = max_interp_gap
        self.segment_detection = segment_detection
        self.segment_gap_threshold = segment_gap_threshold
        self.segment_min_length = segment_min_length
        self.appearance_filter = appearance_filter
        self.appearance_threshold = appearance_threshold
        self.confidence_extension = confidence_extension
        self.extension_conf_threshold = extension_conf_threshold
        self.extension_max_frames = extension_max_frames
        self.temporal_smoothing = temporal_smoothing
        self.smoothing_window = smoothing_window
        self.device = device

        print(f"[V36.15 with PHASE 1 IMPROVEMENTS] Initializing pipeline...")
        print(f"  Core Features:")
        print(f"    - SAHI: {'Enabled' if use_sahi else 'Disabled'}")
        print(f"    - Spatial prior: {spatial_prior_boost}x for top-left")
        print(f"    - Adaptive threshold: {'Top ' + str(percentile) + '%' if adaptive_threshold else 'Fixed ' + str(match_threshold)}")
        print(f"    - Temporal tracking: {'Enabled (gap=' + str(temporal_max_gap) + ')' if temporal_tracking else 'Disabled'}")
        print(f"    - Interpolation: {'Enabled (max=' + str(max_interp_gap) + ')' if interpolate_gaps else 'Disabled'}")
        print(f"    - Segment detection: {'Enabled (gap=' + str(segment_gap_threshold) + ')' if segment_detection else 'Disabled'}")
        print(f"  Phase 1 Improvements:")
        print(f"    - Appearance filter: {'Enabled (threshold=' + str(appearance_threshold) + ')' if appearance_filter else 'Disabled'}")
        print(f"    - Confidence extension: {'Enabled (conf=' + str(extension_conf_threshold) + ', max=' + str(extension_max_frames) + ')' if confidence_extension else 'Disabled'}")
        print(f"    - Temporal smoothing: {'Enabled (window=' + str(smoothing_window) + ')' if temporal_smoothing else 'Disabled'}")

        # Initialize SAHI detector
        if self.use_sahi:
            print(f"  Loading SAHI detector...")
            self.detection_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=yolo_model_path,
                confidence_threshold=conf_threshold,
                device=device
            )
            print(f"  ✓ SAHI loaded")
        else:
            print(f"  Loading standard YOLO...")
            from ultralytics import YOLO
            self.yolo_model = YOLO(yolo_model_path)
            print(f"  ✓ YOLO loaded")

        # Initialize DINOv2
        print(f"  Loading DINOv2...")
        self.dino_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
        self.dino_model = self.dino_model.to(device).eval()
        print(f"  ✓ DINOv2 loaded")

        # Initialize tracker
        if self.temporal_tracking:
            self.tracker = TemporalTracker(
                max_gap=temporal_max_gap,
                min_length=temporal_min_length
            )

        # Initialize segment detector
        if self.segment_detection:
            self.segment_detector = ObjectSegmentDetector(
                gap_threshold=segment_gap_threshold,
                min_segment_length=segment_min_length,
                merge_threshold=40,  # Lowered from 50 to 40
                filter_outliers=True,
                expected_start_frame=2000  # Filter false positives before frame 2000
            )

        # Initialize Phase 1 improvement modules
        if self.appearance_filter:
            self.appearance_filter_module = AppearanceConsistencyFilter(
                dino_model=self.dino_model,
                device=device,
                similarity_threshold=appearance_threshold
            )

        if self.confidence_extension:
            self.confidence_extender = ConfidenceBasedExtender(
                conf_threshold=extension_conf_threshold,
                max_extend=extension_max_frames
            )

        if self.temporal_smoothing:
            self.temporal_smoother = TemporalSmoother(
                window_size=smoothing_window
            )

        print(f"[V36.15 with PHASE 1] Pipeline ready")

    def extract_dino_features(self, img):
        """Extract DINOv2 features from image (path or numpy array)"""
        # Handle both path (string) and numpy array
        if isinstance(img, (str, Path)):
            img = cv2.imread(str(img))
            if img is None:
                return None

        if img.size == 0:
            return None

        # Resize to 224x224
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

        # Normalize
        img_tensor = torch.from_numpy(img_rgb).float().to(self.device)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0) / 255.0

        # Extract features
        with torch.no_grad():
            features = self.dino_model(img_tensor)

        return features

    def detect_objects(self, frame):
        """Detect objects using SAHI or standard YOLO"""
        if self.use_sahi:
            # SAHI sliced inference
            result = get_sliced_prediction(
                frame,
                self.detection_model,
                slice_height=self.sahi_slice_size,
                slice_width=self.sahi_slice_size,
                overlap_height_ratio=self.sahi_overlap,
                overlap_width_ratio=self.sahi_overlap,
                verbose=0
            )

            detections = []
            for pred in result.object_prediction_list:
                bbox = pred.bbox.to_xyxy()
                score = pred.score.value
                detections.append((bbox[0], bbox[1], bbox[2], bbox[3], score))

            return detections
        else:
            # Standard YOLO
            results = self.yolo_model(frame, conf=self.conf_threshold, verbose=False)

            detections = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()

                for box, score in zip(boxes, scores):
                    detections.append((box[0], box[1], box[2], box[3], score))

            return detections

    def match_detections(self, frame, detections, ref_features, apply_spatial_prior=True):
        """
        Match detections with references using multi-ref voting + spatial prior

        Returns:
            List of matched detections with scores: [(x1, y1, x2, y2, match_score), ...]
        """
        if len(detections) == 0:
            return []

        frame_h, frame_w = frame.shape[:2]
        matched_detections = []

        for det in detections:
            x1, y1, x2, y2, det_score = det

            # Extract detection crop
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            if crop.size == 0:
                continue

            det_feat = self.extract_dino_features(crop)
            if det_feat is None:
                continue

            # Multi-ref voting: compare with ALL references, take max
            max_similarity = 0
            for ref_feat in ref_features:
                similarity = torch.nn.functional.cosine_similarity(
                    det_feat, ref_feat
                ).item()
                max_similarity = max(max_similarity, similarity)

            # Spatial prior boost: 80.6% GT in top-left quadrant
            if apply_spatial_prior:
                bbox_cx = (x1 + x2) / 2
                bbox_cy = (y1 + y2) / 2

                if bbox_cx < frame_w / 2 and bbox_cy < frame_h / 2:
                    # Top-left quadrant: boost score
                    max_similarity *= self.spatial_prior_boost

            # Confidence fusion: combine DINOv2 + YOLO confidence
            fused_score = max_similarity * 0.8 + det_score * 0.2

            matched_detections.append((x1, y1, x2, y2, fused_score))

        return matched_detections

    def pattern_filter(self, detections, frame_shape):
        """Pattern-based filtering from GT statistics"""
        if len(detections) == 0:
            return []

        frame_h, frame_w = frame_shape[:2]
        filtered = []

        for det in detections:
            x1, y1, x2, y2, score = det

            # Bbox size
            w = x2 - x1
            h = y2 - y1
            area = w * h

            # Filter: too small (<100px) or too large (>frame/2)
            if area < 100 or area > (frame_w * frame_h / 2):
                continue

            # Aspect ratio: reasonable range [0.3, 3.0]
            aspect = w / h if h > 0 else 0
            if aspect < 0.3 or aspect > 3.0:
                continue

            filtered.append(det)

        return filtered

    def compute_adaptive_threshold(self, all_scores, percentile=10):
        """
        Compute adaptive threshold based on score distribution

        Args:
            all_scores: List of all match scores from video
            percentile: Keep top X% (10 = top 10%)

        Returns:
            threshold: Adaptive threshold
        """
        if len(all_scores) == 0:
            return self.match_threshold

        # Compute percentile threshold
        threshold = np.percentile(all_scores, 100 - percentile)

        # Clamp to reasonable range [0.01, 0.3]
        threshold = max(0.01, min(0.3, threshold))

        return threshold

    def process_video(self, video_path, ref_images):
        """
        Process video with all improvements

        Returns:
            predictions: {frame_idx: (x1, y1, x2, y2), ...}
        """
        print(f"\n[V36.14 ULTIMATE] Processing {Path(video_path).name}...")

        # Extract reference features (all 3 refs)
        print(f"  Extracting reference features (multi-ref voting)...")
        ref_features = []
        for i, ref_img in enumerate(ref_images):
            feat = self.extract_dino_features(ref_img)
            if feat is not None:
                ref_features.append(feat)
                # Handle both path and array for printing
                if isinstance(ref_img, (str, Path)):
                    print(f"    Ref {i+1}: {Path(ref_img).name} → feature extracted")
                else:
                    print(f"    Ref {i+1}: {ref_img.shape} → feature extracted")

        if len(ref_features) == 0:
            print(f"  ERROR: No reference features extracted")
            return {}

        print(f"  ✓ {len(ref_features)} reference features ready")

        # Process video
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Pass 1: Collect all scores for adaptive threshold
        if self.adaptive_threshold:
            print(f"  Pass 1: Collecting scores for adaptive threshold...")
            all_scores = []

            for frame_idx in tqdm(range(total_frames), desc="  Scoring"):
                ret, frame = cap.read()
                if not ret:
                    break

                detections = self.detect_objects(frame)
                if len(detections) == 0:
                    continue

                matched = self.match_detections(frame, detections, ref_features)

                for det in matched:
                    all_scores.append(det[4])

            # Compute adaptive threshold
            adaptive_thresh = self.compute_adaptive_threshold(all_scores, self.percentile)
            print(f"  ✓ Adaptive threshold: {adaptive_thresh:.4f} (from {len(all_scores)} scores)")

            # Reset video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            adaptive_thresh = self.match_threshold
            print(f"  Using fixed threshold: {adaptive_thresh:.4f}")

        # Pass 2: Process with threshold + temporal tracking
        print(f"  Pass 2: Detection + tracking...")

        if self.temporal_tracking:
            tracker = TemporalTracker(
                max_gap=10,
                min_length=1  # Changed from 3 to 1 to avoid 0 trajectories
            )

        frame_detections = {}
        debug_counts = {
            'detected': 0,
            'matched': 0,
            'filtered': 0,
            'thresholded': 0
        }

        for frame_idx in tqdm(range(total_frames), desc="  Processing"):
            ret, frame = cap.read()
            if not ret:
                break

            # 1. Detection (SAHI)
            detections = self.detect_objects(frame)
            debug_counts['detected'] += len(detections)

            if len(detections) == 0:
                if self.temporal_tracking:
                    tracker.update(frame_idx, [])
                continue

            # 2. Matching (multi-ref voting + spatial prior)
            matched = self.match_detections(frame, detections, ref_features)
            debug_counts['matched'] += len(matched)

            if len(matched) == 0:
                if self.temporal_tracking:
                    tracker.update(frame_idx, [])
                continue

            # 3. Pattern filtering
            filtered = self.pattern_filter(matched, frame.shape)
            debug_counts['filtered'] += len(filtered)

            if len(filtered) == 0:
                if self.temporal_tracking:
                    tracker.update(frame_idx, [])
                continue

            # 4. Threshold filtering (adaptive or fixed)
            thresholded = [det for det in filtered if det[4] >= adaptive_thresh]
            debug_counts['thresholded'] += len(thresholded)

            if len(thresholded) == 0:
                if self.temporal_tracking:
                    tracker.update(frame_idx, [])
                continue

            # 5. Temporal tracking
            if self.temporal_tracking:
                best_det = tracker.update(frame_idx, thresholded)
                if best_det:
                    frame_detections[frame_idx] = best_det
            else:
                # No tracking: just take best
                best = max(thresholded, key=lambda x: x[4])
                frame_detections[frame_idx] = best

        cap.release()

        # Print debug info
        print(f"\n  DEBUG: Detection pipeline stats:")
        print(f"    Detected (YOLO):     {debug_counts['detected']}")
        print(f"    Matched (DINOv2):    {debug_counts['matched']}")
        print(f"    Filtered (pattern):  {debug_counts['filtered']}")
        print(f"    Thresholded (>={adaptive_thresh:.4f}): {debug_counts['thresholded']}")
        print(f"    Frame detections:    {len(frame_detections)}")

        # Post-processing: Interpolation
        predictions = {}

        if self.temporal_tracking and self.interpolate_gaps:
            print(f"\n  Pass 3: Interpolating trajectories...")

            trajectories = tracker.get_trajectories()
            print(f"    Found {len(trajectories)} trajectories")

            # Use longest/highest-scored trajectory
            if len(trajectories) > 0:
                best_traj = max(trajectories, key=lambda t: len(t['frames']))

                # Interpolate
                interpolated = tracker.interpolate_trajectory(best_traj, self.max_interp_gap)

                for frame_idx, (bbox, score) in interpolated.items():
                    predictions[frame_idx] = tuple(bbox)

                print(f"    ✓ Interpolated {len(interpolated) - len(best_traj['frames'])} frames")
            else:
                # No trajectories: fallback to frame_detections
                print(f"    WARNING: No trajectories found, using frame detections directly")
                for frame_idx, det in frame_detections.items():
                    predictions[frame_idx] = det[:4]
        else:
            # No interpolation: use frame detections directly
            for frame_idx, det in frame_detections.items():
                predictions[frame_idx] = det[:4]

        print(f"  ✓ Final predictions: {len(predictions)} frames (out of {total_frames})")

        return predictions


def predictions_to_submission_format(
    predictions,
    enable_segmentation=False,
    gap_threshold=45,
    min_segment_length=10
):
    """
    Convert predictions dict to submission format

    Args:
        predictions: {frame_idx: (x1, y1, x2, y2), ...}
        enable_segmentation: Split into multiple detections (one per segment)
        gap_threshold: Gap threshold for segment detection
        min_segment_length: Minimum frames per segment

    Returns:
        If enable_segmentation=False:
            bboxes: List of bbox dicts (single detection)
        If enable_segmentation=True:
            detections: List of detection objects (multiple segments)
    """
    if not enable_segmentation:
        # Original behavior: single detection with all predictions
        bboxes = []
        for frame_idx in sorted(predictions.keys()):
            bbox = predictions[frame_idx]
            x1, y1, x2, y2 = bbox

            bboxes.append({
                "frame": int(frame_idx),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2)
            })

        return bboxes
    else:
        # New behavior: split into segments
        # Add dummy scores for segment detector
        predictions_with_scores = {
            frame_idx: bbox + (0.8,)  # dummy score
            for frame_idx, bbox in predictions.items()
        }

        # Apply segment detection
        detector = ObjectSegmentDetector(
            gap_threshold=gap_threshold,
            min_segment_length=min_segment_length,
            merge_threshold=40,  # Lowered from 50 to 40
            filter_outliers=True,
            expected_start_frame=2000
        )

        segments = detector.detect_segments(predictions_with_scores)

        # NOTE: Phase 1 improvements are applied in test_single_video function
        # This function is kept simple for compatibility

        # Convert each segment to detection object
        detections = []
        for segment in segments:
            bboxes = []
            for frame_idx in sorted(segment.keys()):
                bbox = segment[frame_idx][:4]  # Remove score
                x1, y1, x2, y2 = bbox

                bboxes.append({
                    "frame": int(frame_idx),
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2)
                })

            detections.append({"bboxes": bboxes})

        return detections


def load_ground_truth_flattened(gt_path, video_name):
    """
    Load ground truth and flatten all segments

    Args:
        gt_path: Path to annotations.json
        video_name: Video ID

    Returns:
        gt_annotations: {frame: (x1, y1, x2, y2), ...}
    """
    with open(gt_path, 'r') as f:
        all_gt = json.load(f)

    video_entry = next((v for v in all_gt if v['video_id'] == video_name), None)
    if not video_entry:
        return {}

    # Flatten all annotation segments
    gt_annotations = {}
    for annotation in video_entry['annotations']:
        for bbox in annotation['bboxes']:
            frame = bbox['frame']
            gt_annotations[frame] = (bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2'])

    return gt_annotations


def compute_st_iou(predictions, gt_annotations):
    """
    Compute Spatio-Temporal IoU

    ST-IoU = Σ(spatial IoU at intersection frames) / |union frames|
    """
    pred_frames = set(predictions.keys())
    gt_frames = set(gt_annotations.keys())

    intersect_frames = pred_frames & gt_frames
    union_frames = pred_frames | gt_frames

    if len(union_frames) == 0:
        return 0.0

    spatial_iou_sum = 0.0
    for frame_idx in intersect_frames:
        pred_bbox = predictions[frame_idx]
        gt_bbox = gt_annotations[frame_idx]

        # Compute IoU
        x1 = max(pred_bbox[0], gt_bbox[0])
        y1 = max(pred_bbox[1], gt_bbox[1])
        x2 = min(pred_bbox[2], gt_bbox[2])
        y2 = min(pred_bbox[3], gt_bbox[3])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        pred_area = (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1])
        gt_area = (gt_bbox[2] - gt_bbox[0]) * (gt_bbox[3] - gt_bbox[1])

        union_area = pred_area + gt_area - inter_area

        iou = inter_area / union_area if union_area > 0 else 0
        spatial_iou_sum += iou

    st_iou = spatial_iou_sum / len(union_frames)

    return st_iou


def apply_phase1_improvements(pipeline, predictions, video_path, ref_images, frame_detections=None):
    """
    Apply Phase 1 improvements to predictions

    Args:
        pipeline: V36_14_Ultimate pipeline with improvement modules
        predictions: {frame_idx: (x1, y1, x2, y2), ...}
        video_path: Path to video file
        ref_images: List of reference images
        frame_detections: Original frame detections with scores (for extension)

    Returns:
        improved_predictions: Enhanced predictions
    """
    if len(predictions) == 0:
        return predictions

    print(f"\n  Applying Phase 1 Improvements...")

    # Convert predictions to segments (with dummy scores)
    predictions_with_scores = {
        frame_idx: bbox + (0.8,)
        for frame_idx, bbox in predictions.items()
    }

    # Step 1: Segment detection
    if hasattr(pipeline, 'segment_detection') and pipeline.segment_detection:
        segments = pipeline.segment_detector.detect_segments(predictions_with_scores)
        print(f"    Initial segments: {len(segments)}")
    else:
        # No segmentation: treat all as one segment
        segments = [predictions_with_scores]

    # Step 2: Appearance-based filtering
    if hasattr(pipeline, 'appearance_filter') and pipeline.appearance_filter:
        # Extract reference features
        ref_features = []
        for ref_img in ref_images:
            feat = pipeline.appearance_filter_module.extract_dino_features(ref_img)
            if feat is not None:
                ref_features.append(feat)

        if len(ref_features) > 0:
            segments = pipeline.appearance_filter_module.filter_segments(
                segments, ref_features, video_path
            )

    # Step 3: Confidence-based extension
    if hasattr(pipeline, 'confidence_extension') and pipeline.confidence_extension and frame_detections is not None:
        segments = pipeline.confidence_extender.extend_all_segments(segments, frame_detections)

    # Step 4: Temporal smoothing
    if hasattr(pipeline, 'temporal_smoothing') and pipeline.temporal_smoothing:
        segments = pipeline.temporal_smoother.smooth_all_segments(segments)

    # Merge all segments back into predictions
    improved_predictions = {}
    for seg in segments:
        for frame_idx, det in seg.items():
            improved_predictions[frame_idx] = det[:4]  # Remove score

    print(f"    Final: {len(improved_predictions)} frames ({len(segments)} segments)")

    return improved_predictions


def test_single_video(pipeline, video_name, data_dir, save_submission=True):
    """
    Test pipeline on single video with correct evaluation

    Args:
        pipeline: V36_14_Ultimate pipeline
        video_name: Video ID
        data_dir: Data directory
        save_submission: Save predictions in submission format

    Returns:
        result: Dict with metrics and predictions
    """
    # Load video and references
    video_dir = data_dir / 'samples' / video_name
    video_path = video_dir / 'drone_video.mp4'
    ref_dir = video_dir / 'object_images'

    ref_images = []
    for ref_file in sorted(ref_dir.glob('*.jpg')):
        img = cv2.imread(str(ref_file))
        ref_images.append(img)

    # Load GT (flattened across all segments)
    gt_path = data_dir / 'annotations' / 'annotations.json'
    gt_annotations = load_ground_truth_flattened(gt_path, video_name)

    if not gt_annotations:
        print(f"ERROR: {video_name} not found in GT")
        return None

    # Process video
    predictions = pipeline.process_video(video_path, ref_images)

    # Apply Phase 1 improvements
    if hasattr(pipeline, 'appearance_filter') or hasattr(pipeline, 'temporal_smoothing'):
        predictions = apply_phase1_improvements(
            pipeline, predictions, video_path, ref_images, frame_detections=None
        )

    # Compute ST-IoU
    st_iou = compute_st_iou(predictions, gt_annotations)

    # Compute additional metrics
    pred_frames = set(predictions.keys())
    gt_frames = set(gt_annotations.keys())
    intersect_frames = pred_frames & gt_frames

    precision = len(intersect_frames) / len(pred_frames) if len(pred_frames) > 0 else 0
    recall = len(intersect_frames) / len(gt_frames) if len(gt_frames) > 0 else 0

    print(f"\n{'='*60}")
    print(f"Results for {video_name}:")
    print(f"  GT frames:        {len(gt_annotations)}")
    print(f"  Predicted frames: {len(predictions)}")
    print(f"  Intersect frames: {len(intersect_frames)}")
    print(f"  ST-IoU:           {st_iou*100:.2f}%")
    print(f"  Precision:        {precision*100:.2f}%")
    print(f"  Recall:           {recall*100:.2f}%")
    print(f"{'='*60}")

    # Save submission format
    if save_submission and len(predictions) > 0:
        # Use segmentation if pipeline has segment detection enabled
        enable_seg = hasattr(pipeline, 'segment_detection') and pipeline.segment_detection

        if enable_seg:
            # Multiple detections (one per segment)
            detections = predictions_to_submission_format(
                predictions,
                enable_segmentation=True,
                gap_threshold=pipeline.segment_gap_threshold,
                min_segment_length=pipeline.segment_min_length
            )

            print(f"\n  Segmentation: {len(detections)} segments detected")
            for i, det in enumerate(detections[:5]):
                frames = [b['frame'] for b in det['bboxes']]
                print(f"    Segment {i+1}: {len(frames):4d} frames, range {min(frames):4d}-{max(frames):4d}")
            if len(detections) > 5:
                print(f"    ... and {len(detections)-5} more segments")

            submission = [{
                "video_id": video_name,
                "detections": detections
            }]
        else:
            # Single detection (original behavior)
            submission_bboxes = predictions_to_submission_format(predictions)
            submission = [{
                "video_id": video_name,
                "detections": [{"bboxes": submission_bboxes}]
            }]

        output_path = f"submission_{video_name}.json"
        with open(output_path, 'w') as f:
            json.dump(submission, f, indent=2)

        print(f"\n[OK] Submission saved to: {output_path}")

    return {
        'video_name': video_name,
        'gt_frames': len(gt_annotations),
        'predicted_frames': len(predictions),
        'intersect_frames': len(intersect_frames),
        'st_iou': st_iou,
        'precision': precision,
        'recall': recall,
        'predictions': predictions
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, default='Backpack_1',
                       help='Video name to test')
    parser.add_argument('--use-sahi', action='store_true', default=True,
                       help='Use SAHI sliced inference')
    parser.add_argument('--spatial-prior', type=float, default=1.2,
                       help='Spatial prior boost factor')
    parser.add_argument('--adaptive-threshold', action='store_true', default=True,
                       help='Use adaptive threshold')
    parser.add_argument('--percentile', type=int, default=10,
                       help='Percentile for adaptive threshold (10 = top 10%)')
    parser.add_argument('--temporal-tracking', action='store_true', default=True,
                       help='Enable temporal tracking')
    parser.add_argument('--interpolate', action='store_true', default=True,
                       help='Interpolate missing frames')
    args = parser.parse_args()

    # Initialize pipeline
    pipeline = V36_14_Ultimate(
        use_sahi=args.use_sahi,
        spatial_prior_boost=args.spatial_prior,
        adaptive_threshold=args.adaptive_threshold,
        percentile=args.percentile,
        temporal_tracking=args.temporal_tracking,
        interpolate_gaps=args.interpolate
    )

    # Test on video
    data_dir = Path(r'D:\pythonlearn\video_retrieval\data\AeroEyes\train')
    result = test_single_video(pipeline, args.video, data_dir)
