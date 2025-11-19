# V36.15 - Improvement Proposals

## Current Performance Analysis

**Backpack_1 Results:**
- ST-IoU: 54.48% ✓ (target: >30%)
- Recall: 92.57% ✓ (catching most frames)
- Precision: 85.84% ⚠️ (some false positives)
- Segments: 3/5 ⚠️ (should be 4-5)
- False positive: Segment 1212-1345 still present

**Key Issues:**
1. ❌ False positive segments not fully filtered
2. ⚠️ Over-merging: GT segments 2+3+4+5 merged into 2 segments
3. ⚠️ Threshold 0.1774 may miss early frames (GT starts 2524, predicted starts 2534)
4. ⚠️ No bbox trajectory smoothing (jittery predictions)
5. ⚠️ No object re-identification (can't verify same object across segments)

---

## Proposed Improvements (Priority Order)

### 🔥 PRIORITY 1: Quick Wins (Easy to Implement)

#### 1. Temporal Smoothing (Kalman Filter or Moving Average)
**Problem:** Bbox predictions jitter frame-to-frame
**Solution:** Smooth trajectories using Kalman filter
**Expected Impact:** +2-3% ST-IoU (better bbox alignment)
**Complexity:** Medium
**Code:**
```python
class KalmanBboxSmoother:
    def smooth_trajectory(self, trajectory):
        # Apply Kalman filter to bbox coordinates
        # Reduces jitter, improves consistency
```

#### 2. Confidence-Based Segment Extension
**Problem:** Missing early/late frames at segment boundaries
**Solution:** Extend segments if neighboring frames have medium confidence
**Expected Impact:** +3-5% recall (catch boundary frames)
**Complexity:** Easy
**Code:**
```python
def extend_segment_boundaries(segment, all_detections, conf_threshold=0.1):
    # Extend segment forward/backward if conf > threshold
    # Captures frames just below adaptive threshold
```

#### 3. Appearance-Based False Positive Filter
**Problem:** Segment 1212-1345 is false positive (different object)
**Solution:** Compare appearance similarity between segments
**Expected Impact:** Remove false positives completely
**Complexity:** Medium
**Code:**
```python
def filter_by_appearance_consistency(segments, ref_features):
    # Compute avg feature for each segment
    # Remove segments with low similarity to reference
    # Threshold: cosine similarity < 0.5
```

---

### 🔥 PRIORITY 2: Significant Improvements (Moderate Effort)

#### 4. Dynamic Threshold Per Segment
**Problem:** Single global threshold 0.1774 may not fit all segments
**Solution:** Adaptive threshold per segment based on local score distribution
**Expected Impact:** +5-8% ST-IoU (better frame coverage)
**Complexity:** Medium
**Code:**
```python
def compute_segment_adaptive_threshold(segment_scores, percentile=20):
    # Each segment gets its own threshold
    # Helps with varying lighting/occlusion conditions
```

#### 5. Segment Boundary Refinement
**Problem:** Segment boundaries may not align with actual appearance/disappearance
**Solution:** Analyze confidence trends to refine boundaries
**Expected Impact:** +2-3% precision (tighter segments)
**Complexity:** Medium
**Code:**
```python
def refine_segment_boundaries(segment, confidence_history):
    # Find where confidence drops/rises sharply
    # Trim or extend based on confidence gradient
```

#### 6. Object Re-Identification (ReID)
**Problem:** Can't verify if segments contain same object
**Solution:** Extract appearance features, compute similarity across segments
**Expected Impact:** Remove false positives, verify consistency
**Complexity:** High
**Code:**
```python
class ObjectReID:
    def verify_segment_identity(self, segment1, segment2, threshold=0.7):
        # Extract ReID features from both segments
        # Return True if same object (similarity > threshold)
```

---

### 🚀 PRIORITY 3: Advanced Techniques (High Impact, High Effort)

#### 7. Optical Flow for Motion Analysis
**Problem:** Can't distinguish object motion from camera motion
**Solution:** Use optical flow to track actual object movement
**Expected Impact:** Better segmentation boundaries (+5% ST-IoU)
**Complexity:** High
**Code:**
```python
import cv2
def analyze_motion_pattern(frames, bbox_trajectory):
    # Compute optical flow
    # Detect when object truly stops moving (disappears)
    # vs when camera pans away
```

#### 8. Multi-Model Ensemble
**Problem:** Single pipeline may have systematic errors
**Solution:** Combine multiple detectors (YOLO + Faster R-CNN + RetinaNet)
**Expected Impact:** +10-15% overall performance
**Complexity:** Very High
**Cost:** 3-5x slower

#### 9. Learned Segmentation Boundaries
**Problem:** Hand-tuned gap_threshold may not be optimal
**Solution:** Train classifier to predict segment boundaries
**Expected Impact:** Perfect segmentation alignment
**Complexity:** Very High
**Requires:** Labeled training data

#### 10. Active Object Search
**Problem:** Passive detection may miss object when occluded
**Solution:** Search in expected locations based on motion model
**Expected Impact:** +10% recall (find heavily occluded objects)
**Complexity:** Very High

---

## Recommended Implementation Plan

### Phase 1: Quick Wins (1-2 days)
1. ✅ Appearance-based false positive filter (PRIORITY!)
2. ✅ Confidence-based segment extension
3. ✅ Temporal smoothing (moving average)

**Expected Result:**
- Remove false segment 1212-1345
- ST-IoU: 54% → 58-60%
- Segments: 3 → 4-5

### Phase 2: Moderate Improvements (2-3 days)
4. Dynamic threshold per segment
5. Segment boundary refinement
6. Object ReID

**Expected Result:**
- ST-IoU: 60% → 65-70%
- Precision: 85% → 90%+
- Perfect segmentation alignment

### Phase 3: Advanced (1-2 weeks)
7. Optical flow integration
8. Multi-model ensemble
9. Learned segmentation

**Expected Result:**
- ST-IoU: 70%+ (top-tier performance)
- Robust across all videos

---

## Detailed Implementation: Top 3 Quick Wins

### 1. Appearance-Based False Positive Filter

```python
class AppearanceConsistencyFilter:
    """Filter segments based on appearance similarity to reference"""

    def __init__(self, dino_model, similarity_threshold=0.6):
        self.dino_model = dino_model
        self.similarity_threshold = similarity_threshold

    def extract_segment_features(self, video_path, segment, sample_rate=10):
        """Extract average features from segment"""
        cap = cv2.VideoCapture(video_path)
        frames = sorted(segment.keys())

        # Sample frames from segment
        sampled_frames = frames[::sample_rate]
        features = []

        for frame_idx in sampled_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            bbox = segment[frame_idx][:4]
            crop = frame[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])]
            feat = self.extract_features(crop)
            features.append(feat)

        cap.release()

        # Average features
        return np.mean(features, axis=0)

    def filter_segments(self, segments, ref_features, video_path):
        """Filter out segments dissimilar to reference"""
        filtered = []

        for seg in segments:
            seg_features = self.extract_segment_features(video_path, seg)

            # Compare with all 3 reference images
            similarities = [
                np.dot(seg_features, ref_feat)
                for ref_feat in ref_features
            ]
            max_similarity = max(similarities)

            if max_similarity >= self.similarity_threshold:
                filtered.append(seg)
            else:
                seg_start = min(seg.keys())
                seg_end = max(seg.keys())
                print(f"      Filtered by appearance: {seg_start}-{seg_end} "
                      f"(similarity={max_similarity:.3f} < {self.similarity_threshold})")

        return filtered
```

### 2. Confidence-Based Segment Extension

```python
def extend_segment_boundaries(segment, frame_detections,
                              conf_threshold=0.1, max_extend=30):
    """Extend segment to include nearby medium-confidence frames"""

    seg_start = min(segment.keys())
    seg_end = max(segment.keys())

    # Extend backward
    for offset in range(1, max_extend+1):
        frame = seg_start - offset
        if frame in frame_detections:
            det = frame_detections[frame]
            if det[4] >= conf_threshold:  # Score above threshold
                segment[frame] = det
            else:
                break  # Stop if confidence too low
        else:
            break

    # Extend forward
    for offset in range(1, max_extend+1):
        frame = seg_end + offset
        if frame in frame_detections:
            det = frame_detections[frame]
            if det[4] >= conf_threshold:
                segment[frame] = det
            else:
                break
        else:
            break

    return segment
```

### 3. Temporal Smoothing (Moving Average)

```python
class TemporalSmoother:
    """Smooth bbox trajectories using moving average"""

    def __init__(self, window_size=5):
        self.window_size = window_size

    def smooth_trajectory(self, trajectory):
        """Apply moving average to bbox coordinates"""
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
```

---

## Implementation Priority

**IMMEDIATE (Today):**
1. Appearance-based false positive filter → Remove segment 1212-1345

**THIS WEEK:**
2. Confidence-based extension → +5% recall
3. Temporal smoothing → +2% ST-IoU

**NEXT WEEK:**
4. Dynamic threshold per segment
5. Segment boundary refinement
6. Object ReID

**FUTURE:**
- Optical flow
- Ensemble methods
- Learned boundaries

---

## Expected Final Performance

**After Phase 1 (Quick Wins):**
- ST-IoU: 54% → 58-62%
- Segments: 3 → 4-5 (correct)
- False positives: 0

**After Phase 2 (Moderate):**
- ST-IoU: 62% → 68-72%
- Precision: 90%+
- Perfect alignment

**After Phase 3 (Advanced):**
- ST-IoU: 72%+ (top-tier)
- Robust across all 14 videos
- Competition-ready

---

## Questions for User

1. **Priority:** Which improvements should we implement first?
2. **Time:** How much time do we have? (Quick wins vs full pipeline)
3. **Goal:** Target ST-IoU? (60% good, 70% excellent, 80% state-of-art)
4. **Scope:** Test on all 14 videos or focus on Backpack_1?
5. **Resources:** GPU memory OK for ensemble? (3-5x slower)

---

## Next Steps

**Recommended:**
1. Implement appearance-based filter (30 mins)
2. Test on Backpack_1 → should remove false segment
3. Implement confidence extension (30 mins)
4. Test again → should improve recall
5. Add temporal smoothing (30 mins)
6. Final test → evaluate improvements

**Total time:** 2-3 hours for Phase 1
**Expected gain:** +5-8% ST-IoU, remove false positives
