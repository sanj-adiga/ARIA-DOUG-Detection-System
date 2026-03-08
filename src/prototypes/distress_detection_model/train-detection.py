import os, sys, time, argparse, json, math
import cv2
import torch
import torch.nn as nn
import numpy as np
from collections import deque
from pathlib import Path
from ultralytics import YOLO


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
POSE_WEIGHTS = "yolo11s-pose.pt"
VIDEO_SOURCE = int(os.environ.get("VIDEO_SOURCE", 0))
CONF = 0.3
IMGSZ = 640

# Distress Detection Parameters
MOTION_THRESHOLD = 5.0
STATIONARY_FRAMES = 15
HISTORY_LENGTH = 20

# Transfer-learning classifier paths
CLASSIFIER_PATH = "distress_classifier.pt"
TRAINING_DATA_PATH = "training_data.json"

# COCO keypoint indices
KP_NOSE = 0
KP_L_EYE = 1;  KP_R_EYE = 2
KP_L_EAR = 3;  KP_R_EAR = 4
KP_L_SHOULDER = 5;  KP_R_SHOULDER = 6
KP_L_ELBOW = 7;     KP_R_ELBOW = 8
KP_L_WRIST = 9;     KP_R_WRIST = 10
KP_L_HIP = 11;      KP_R_HIP = 12
KP_L_KNEE = 13;     KP_R_KNEE = 14
KP_L_ANKLE = 15;    KP_R_ANKLE = 16

LABEL_NAMES = {0: "Standing", 1: "Sitting", 2: "Lying Down"}
LABEL_KEYS  = {ord("1"): 0, ord("2"): 1, ord("3"): 2}  # keyboard → label


# ─────────────────────────────────────────────
# Feature Engineering  (pose model = frozen feature extractor)
# ─────────────────────────────────────────────
def extract_pose_features(kps, bbox):
    """
    Turn raw COCO keypoints (17,3) + bbox into a fixed-length
    feature vector that a small classifier can learn from.

    Features (all normalised to 0-1 relative to the bounding box):
      • 17 × (norm_x, norm_y, conf)          = 51
      • pairwise angles between key joints     = 8
      • bbox aspect ratio                      = 1
      • torso angle from vertical               = 1
      • body vertical-span ratio                = 1
                                          total = 62
    """
    x1, y1, x2, y2 = bbox
    bw = max(x2 - x1, 1)
    bh = max(y2 - y1, 1)

    # --- normalised keypoints ---
    norm_kps = np.zeros((17, 3), dtype=np.float32)
    for i in range(17):
        if kps[i][2] > 0.2:
            norm_kps[i, 0] = (kps[i][0] - x1) / bw   # norm x
            norm_kps[i, 1] = (kps[i][1] - y1) / bh   # norm y
            norm_kps[i, 2] = kps[i][2]                # confidence
    flat_kps = norm_kps.flatten()                      # 51

    # --- pairwise angles (radians / π → [-1, 1]) ---
    pairs = [
        (KP_L_SHOULDER, KP_L_HIP),
        (KP_R_SHOULDER, KP_R_HIP),
        (KP_L_HIP,      KP_L_KNEE),
        (KP_R_HIP,      KP_R_KNEE),
        (KP_L_KNEE,     KP_L_ANKLE),
        (KP_R_KNEE,     KP_R_ANKLE),
        (KP_L_SHOULDER, KP_L_ELBOW),
        (KP_R_SHOULDER, KP_R_ELBOW),
    ]
    angles = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, b) in enumerate(pairs):
        if kps[a][2] > 0.3 and kps[b][2] > 0.3:
            dx = kps[b][0] - kps[a][0]
            dy = kps[b][1] - kps[a][1]
            angles[i] = math.atan2(dy, dx + 1e-6) / math.pi

    # --- bbox aspect ratio ---
    aspect = np.array([bw / bh], dtype=np.float32)

    # --- torso angle from vertical (0 = upright, 1 = horizontal) ---
    torso_angle = np.array([0.0], dtype=np.float32)
    l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
    l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]
    if (l_sh[2] > 0.3 and r_sh[2] > 0.3 and
            l_hip[2] > 0.3 and r_hip[2] > 0.3):
        sh_mid  = np.array([(l_sh[0]+r_sh[0])/2,  (l_sh[1]+r_sh[1])/2])
        hip_mid = np.array([(l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2])
        d = sh_mid - hip_mid
        torso_angle[0] = abs(math.atan2(abs(d[0]), abs(d[1]) + 1e-6)) / (math.pi / 2)

    # --- vertical span ratio ---
    span_ratio = np.array([1.0], dtype=np.float32)
    if kps[KP_NOSE][2] > 0.3:
        best_ankle_y = None
        for idx in [KP_L_ANKLE, KP_R_ANKLE]:
            if kps[idx][2] > 0.3:
                if best_ankle_y is None or kps[idx][1] > best_ankle_y:
                    best_ankle_y = kps[idx][1]
        if best_ankle_y is not None:
            span_ratio[0] = abs(best_ankle_y - kps[KP_NOSE][1]) / bh

    return np.concatenate([flat_kps, angles, aspect, torso_angle, span_ratio])

FEATURE_DIM = 62  # length of extract_pose_features output


# ─────────────────────────────────────────────
# Lightweight Pose Classifier  (transfer-learned head)
# ─────────────────────────────────────────────
class PoseClassifier(nn.Module):
    """Small MLP trained on features extracted by the frozen pose model."""
    def __init__(self, input_dim=FEATURE_DIM, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def predict(self, features_np):
        """Convenience: numpy in → class index + probabilities out."""
        self.eval()
        x = torch.tensor(features_np, dtype=torch.float32).unsqueeze(0)
        logits = self.net(x)
        probs  = torch.softmax(logits, dim=1).squeeze().numpy()
        return int(probs.argmax()), probs


# ─────────────────────────────────────────────
# Per-person Tracker  (temporal smoothing)
# ─────────────────────────────────────────────
class PersonTracker:
    def __init__(self, track_id):
        self.track_id = track_id
        self.keypoint_history = deque(maxlen=HISTORY_LENGTH)
        self.stationary_count = 0
        self.is_distressed = False

    def update(self, keypoints, bbox, pose_label):
        self.keypoint_history.append(keypoints.copy())
        is_lying = (pose_label == 2)   # class 2 = Lying Down
        is_moving = self._check_movement()

        if is_lying and not is_moving:
            self.stationary_count += 1
        else:
            self.stationary_count = max(0, self.stationary_count - 2)

        self.is_distressed = self.stationary_count >= STATIONARY_FRAMES
        return is_lying, is_moving, self.is_distressed

    def _check_movement(self):
        if len(self.keypoint_history) < 2:
            return True
        prev_kps = self.keypoint_history[-2]
        curr_kps = self.keypoint_history[-1]
        tracked = [KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP,
                   KP_R_HIP, KP_L_ANKLE, KP_R_ANKLE]
        dists = []
        for idx in tracked:
            if curr_kps[idx][2] > 0.3 and prev_kps[idx][2] > 0.3:
                dx = curr_kps[idx][0] - prev_kps[idx][0]
                dy = curr_kps[idx][1] - prev_kps[idx][1]
                dists.append(math.hypot(dx, dy))
        if dists:
            return (sum(dists) / len(dists)) > MOTION_THRESHOLD
        return True


# ─────────────────────────────────────────────
# Heuristic fallback (used when no classifier exists)
# ─────────────────────────────────────────────
def heuristic_pose_label(kps, bbox):
    """Rule-based lying-down check — same logic as before."""
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1

    if bw / max(bh, 1) > 1.2:
        return 2  # Lying

    l_sh, r_sh = kps[KP_L_SHOULDER], kps[KP_R_SHOULDER]
    l_hip, r_hip = kps[KP_L_HIP], kps[KP_R_HIP]
    if (l_sh[2] > 0.3 and r_sh[2] > 0.3 and
            l_hip[2] > 0.3 and r_hip[2] > 0.3):
        sh_mid  = np.array([(l_sh[0]+r_sh[0])/2, (l_sh[1]+r_sh[1])/2])
        hip_mid = np.array([(l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2])
        d = sh_mid - hip_mid
        angle = abs(math.degrees(math.atan2(abs(d[1]), abs(d[0])+1e-6)))
        if angle < 35:
            return 2

    if kps[KP_NOSE][2] > 0.3 and (kps[KP_L_ANKLE][2] > 0.3 or kps[KP_R_ANKLE][2] > 0.3):
        ankle_y = max(kps[KP_L_ANKLE][1], kps[KP_R_ANKLE][1])
        if abs(ankle_y - kps[KP_NOSE][1]) < bh * 0.5:
            return 2

    return 0  # Standing (default)


# ═════════════════════════════════════════════
#  MODE 1 — Collect labelled training data
# ═════════════════════════════════════════════
def collect_data():
    pose_model = YOLO(POSE_WEIGHTS)
    device = 0 if torch.cuda.is_available() else "cpu"

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source")

    # Load existing data if any
    data = []
    if Path(TRAINING_DATA_PATH).exists():
        with open(TRAINING_DATA_PATH) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} existing samples")

    print("\n╔══════════════════════════════════════════╗")
    print("║        DATA COLLECTION MODE              ║")
    print("╠══════════════════════════════════════════╣")
    print("║  Press 1 = Standing                      ║")
    print("║  Press 2 = Sitting                       ║")
    print("║  Press 3 = Lying Down                    ║")
    print("║  Press S = Save  |  Press Q = Quit       ║")
    print("╚══════════════════════════════════════════╝\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = pose_model.track(
            source=frame, conf=CONF, imgsz=IMGSZ,
            device=device, half=torch.cuda.is_available(),
            persist=True, tracker="bytetrack.yaml", verbose=False,
        )
        r = results[0]
        annotated = frame.copy()

        features_this_frame = []

        if r.boxes is not None and r.keypoints is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            kps_all = r.keypoints.data.cpu().numpy()

            for box, kps in zip(boxes, kps_all):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
                feats = extract_pose_features(kps, box)
                features_this_frame.append(feats.tolist())

        cv2.putText(annotated, f"Samples: {len(data)}  |  People: {len(features_this_frame)}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(annotated, "1=Stand  2=Sit  3=Lying  S=Save  Q=Quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.imshow("Collect Training Data", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in LABEL_KEYS and features_this_frame:
            label = LABEL_KEYS[key]
            for f in features_this_frame:
                data.append({"features": f, "label": label})
            print(f"  +{len(features_this_frame)} samples labelled "
                  f"'{LABEL_NAMES[label]}'  (total {len(data)})")
        elif key == ord("s"):
            with open(TRAINING_DATA_PATH, "w") as f:
                json.dump(data, f)
            print(f"💾 Saved {len(data)} samples → {TRAINING_DATA_PATH}")
        elif key == ord("q"):
            with open(TRAINING_DATA_PATH, "w") as f:
                json.dump(data, f)
            print(f"💾 Saved {len(data)} samples → {TRAINING_DATA_PATH}")
            break

    cap.release()
    cv2.destroyAllWindows()


# ═════════════════════════════════════════════
#  MODE 2 — Train the classifier
# ═════════════════════════════════════════════
def train_classifier(epochs=100, lr=1e-3, batch_size=32):
    if not Path(TRAINING_DATA_PATH).exists():
        print("❌ No training data found. Run with --collect first.")
        return

    with open(TRAINING_DATA_PATH) as f:
        raw = json.load(f)
    print(f"📂 Loaded {len(raw)} labelled samples")

    X = np.array([s["features"] for s in raw], dtype=np.float32)
    y = np.array([s["label"]    for s in raw], dtype=np.int64)

    # Print class distribution
    for cls_id, name in LABEL_NAMES.items():
        count = (y == cls_id).sum()
        print(f"   {name}: {count} samples")

    # Normalise features (save mean/std with the model)
    mean = X.mean(axis=0)
    std  = X.std(axis=0) + 1e-8
    X    = (X - mean) / std

    # Train / val split (80/20)
    idx = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    X_train, X_val = X[idx[:split]], X[idx[split:]]
    y_train, y_val = y[idx[:split]], y[idx[split:]]

    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train)
    X_val_t   = torch.tensor(X_val)
    y_val_t   = torch.tensor(y_val)

    # Handle class imbalance with weighted loss
    class_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = 1.0 / (class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * len(LABEL_NAMES)
    weights_t = torch.tensor(class_weights)

    model = PoseClassifier(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=weights_t)

    best_val_acc = 0.0
    print(f"\n🏋️ Training for {epochs} epochs …\n")

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        for i in range(0, len(perm), batch_size):
            batch_idx = perm[i:i+batch_size]
            xb, yb = X_train_t[batch_idx], y_train_t[batch_idx]
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_preds  = val_logits.argmax(dim=1)
            val_acc    = (val_preds == y_val_t).float().mean().item()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}  loss={epoch_loss:.4f}  val_acc={val_acc:.1%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "mean": mean.tolist(),
                "std": std.tolist(),
                "input_dim": X.shape[1],
                "num_classes": len(LABEL_NAMES),
            }, CLASSIFIER_PATH)

    print(f"\n✅ Best validation accuracy: {best_val_acc:.1%}")
    print(f"💾 Classifier saved → {CLASSIFIER_PATH}\n")


# ═════════════════════════════════════════════
#  MODE 3 — Live Inference
# ═════════════════════════════════════════════
def run_inference():
    pose_model = YOLO(POSE_WEIGHTS)
    device = 0 if torch.cuda.is_available() else "cpu"

    # Try to load the trained classifier
    classifier = None
    feat_mean = None
    feat_std  = None

    if Path(CLASSIFIER_PATH).exists():
        ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=True)
        classifier = PoseClassifier(ckpt["input_dim"], ckpt["num_classes"])
        classifier.load_state_dict(ckpt["state_dict"])
        classifier.eval()
        feat_mean = np.array(ckpt["mean"], dtype=np.float32)
        feat_std  = np.array(ckpt["std"],  dtype=np.float32)
        print("🧠 Loaded trained classifier ✓")
    else:
        print("⚠️  No trained classifier found — using heuristic fallback.")
        print("   Run with --collect then --train to improve accuracy.\n")

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source")

    trackers: dict[int, PersonTracker] = {}
    prev_t = time.time()

    print("🚁 Distress Detection System Active — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        results = pose_model.track(
            source=frame, conf=CONF, imgsz=IMGSZ,
            device=device, half=torch.cuda.is_available(),
            persist=True, tracker="bytetrack.yaml", verbose=False,
        )
        r = results[0]
        annotated = frame.copy()

        distressed_count = 0
        total_people = 0
        current_ids = set()

        if r.boxes is not None and r.keypoints is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            kps_all = r.keypoints.data.cpu().numpy()

            if hasattr(r.boxes, "id") and r.boxes.id is not None:
                track_ids = r.boxes.id.cpu().numpy().astype(int)
            else:
                track_ids = np.arange(len(boxes))

            total_people = len(boxes)

            for box, kps, tid in zip(boxes, kps_all, track_ids):
                x1, y1, x2, y2 = map(int, box)
                current_ids.add(int(tid))

                # ── Classify pose ──
                if classifier is not None:
                    feats = extract_pose_features(kps, box)
                    feats_norm = (feats - feat_mean) / (feat_std + 1e-8)
                    pose_label, probs = classifier.predict(feats_norm)
                    confidence = probs[pose_label]
                else:
                    pose_label = heuristic_pose_label(kps, box)
                    confidence = 1.0

                # ── Update tracker ──
                if tid not in trackers:
                    trackers[tid] = PersonTracker(tid)
                tracker = trackers[tid]
                is_lying, is_moving, is_distressed = tracker.update(kps, box, pose_label)

                if is_distressed:
                    distressed_count += 1

                # ── Colour / label ──
                if is_distressed:
                    color = (0, 0, 255);       label = "DISTRESS";  thick = 3
                elif is_lying:
                    color = (0, 165, 255);     label = "Lying";     thick = 2
                elif pose_label == 1:
                    color = (255, 200, 0);     label = "Sitting";   thick = 2
                else:
                    color = (0, 255, 0);       label = "OK";        thick = 2

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick)

                status = f"ID:{tid} {label} {confidence:.0%}"
                if is_lying:
                    status += f" Still:{tracker.stationary_count}/{STATIONARY_FRAMES}"

                (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(annotated, (x1, y1-th-10), (x1+tw+10, y1), color, -1)
                cv2.putText(annotated, status, (x1+5, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)

                # skeleton
                skel = [(KP_L_SHOULDER, KP_R_SHOULDER),
                        (KP_L_SHOULDER, KP_L_HIP), (KP_R_SHOULDER, KP_R_HIP),
                        (KP_L_HIP, KP_R_HIP),
                        (KP_L_HIP, KP_L_KNEE), (KP_R_HIP, KP_R_KNEE),
                        (KP_L_KNEE, KP_L_ANKLE), (KP_R_KNEE, KP_R_ANKLE)]
                for a, b in skel:
                    if kps[a][2] > 0.3 and kps[b][2] > 0.3:
                        cv2.line(annotated,
                                 (int(kps[a][0]), int(kps[a][1])),
                                 (int(kps[b][0]), int(kps[b][1])), color, 2)
                for i in range(17):
                    if kps[i][2] > 0.3:
                        cv2.circle(annotated, (int(kps[i][0]), int(kps[i][1])), 3, color, -1)

        # Remove stale trackers
        trackers = {t: s for t, s in trackers.items() if t in current_ids}

        # ── HUD panel ──
        cv2.rectangle(annotated, (10, 10), (310, 130), (0,0,0), -1)
        cv2.rectangle(annotated, (10, 10), (310, 130), (255,255,255), 2)
        mode_str = "ML Classifier" if classifier else "Heuristic"
        cv2.putText(annotated, f"Distress Detection [{mode_str}]", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
        cv2.putText(annotated, f"People: {total_people}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        dist_color = (0,0,255) if distressed_count else (0,255,0)
        cv2.putText(annotated, f"In Distress: {distressed_count}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, dist_color, 2)
        curr_t = time.time()
        fps = 1.0 / (curr_t - prev_t) if (curr_t - prev_t) > 0 else 0
        prev_t = curr_t
        cv2.putText(annotated, f"FPS: {fps:.1f}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        cv2.imshow("Distress Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ═════════════════════════════════════════════
#  Entry point
# ═════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Distress Detection System")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--collect", action="store_true",
                       help="Collect labelled training data from camera")
    group.add_argument("--train", action="store_true",
                       help="Train the pose classifier on collected data")
    group.add_argument("--run", action="store_true", default=True,
                       help="Run live inference (default)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    if args.collect:
        collect_data()
    elif args.train:
        train_classifier(epochs=args.epochs, lr=args.lr)
    else:
        run_inference()
