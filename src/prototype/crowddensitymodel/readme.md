## Crowd Counting with CSRNet

Link to the dataset: https://github.com/VisDrone/VisDrone-Dataset

This project trains and runs a crowd density estimation model.

Instead of detecting each person individually, the model predicts a density map.
The sum of the density map ≈ estimated crowd count.

The system supports:

• Dataset preparation
• Model training
• Validation/testing
• MP4 video inference
• Live stream inference
• Alert monitoring with ROI and smoothing

How Everything Connects
Step 1 – Generate Density Maps

Annotations (person head points) are converted into Gaussian density maps.

Script:

make_visdrone_cc2020_density.py


Output:

*.npy density maps


These density maps are used as training labels.

Step 2 – Create Train / Validation Splits

Sequences are split into train and validation sets.

Script:

make_split.py


Output:

splits/train_seqs.txt
splits/val_seqs.txt

Step 3 – Train the Model

The dataset loader reads images + density maps.
The model predicts density maps.
Training minimizes pixel-wise loss.

Scripts:

dataset_visdrone_cc_patches.py
model_csrnet.py
train_csrnet.py


Output:

checkpoints/best_csrnet.pt

Step 4 – Test / Evaluate

Run the trained model on validation frames and compare predicted count to ground truth.

Script:

test_csrnet_agent.py

Step 5 – Run on Video or Stream

Run the trained model on:

• MP4 files
• RTSP streams
• Raspberry Pi feed

Scripts:

alert_monitor.py
stream_infer_csrnetlite_ffmpeg.py
ffmpeg2.py
mp4test.py

File Overview
Dataset & Density Generation
make_visdrone_cc2020_density.py

Creates density maps from annotation points using Gaussian kernels.
Supports downsampling and correct scaling.

make_split.py

Creates train and validation sequence lists.

check_density.py

Verifies that:

density_map.sum() ≈ number_of_annotations

Dataset Loaders
dataset_visdrone_cc.py

Loads full image frames + density maps.

dataset_visdrone_cc_patches.py

Loads random patches from images for training.
Includes horizontal flip augmentation.

Models
model_csrnet.py

Main model (CSRNetLite).
Outputs a 1-channel density map.

model_baseline.py

Smaller baseline CNN for comparison.

Training
train_csrnet.py

Trains CSRNet.
Saves best checkpoint.

train_baseline.py

Trains baseline model.

Testing
test_csrnet_agent.py

Runs CSRNetLite on random frames and prints error metrics.

test_random_frames.py

Baseline testing script.

infer_one_frame.py

Runs inference on a single frame and saves heatmaps.

Video / Stream Inference
alert_monitor.py (for MP4 testing)

Includes:

• ROI counting
• EMA smoothing
• Alert thresholds
• Hysteresis
• Cooldown
• Optional webhook
• Optional event logging

mp4test.py

Simpler MP4 inference script (older version).

stream_infer_csrnetlite_ffmpeg.py

Reads live stream using FFmpeg and runs inference.

ffmpeg2.py

Threaded stream reader that always processes the latest frame (prevents lag).

How to Use
1. Generate Density Maps
python make_visdrone_cc2020_density.py \
  --data_root /path/to/VisDrone_CC2020 \
  --downsample 4

2. Create Train / Val Splits
python make_split.py

3. Train CSRNetLite
python train_csrnet.py \
  --data_root /path/to/VisDrone_CC2020 \
  --epochs 50 \
  --batch_size 8 \
  --patch_size 256 \
  --downsample 4 \
  --out_dir checkpoints


Checkpoint saved to:

checkpoints/best_csrnet.pt

4. Test Model
python test_csrnet_agent.py \
  --data_root /path/to/VisDrone_CC2020 \
  --ckpt checkpoints/best_csrnet.pt \
  --split val \
  --num_samples 25

5. Run on MP4 with Alerts
python alert_monitor.py \
  --video input.mp4 \
  --ckpt checkpoints/best_csrnet.pt \
  --roi "0.1,0.2,0.9,0.9" \
  --warn 25 \
  --crit 40 \
  --show


ROI format:

"x1,y1,x2,y2"   (values between 0 and 1)


Counts are calculated only inside ROI.

6. Run on Live Stream
python stream_infer_csrnetlite_ffmpeg.py \
  --url "rtsp://your_stream" \
  --ckpt checkpoints/best_csrnet.pt

Important Notes

• The model predicts density maps at inference time.
• Ground-truth density maps are only used during training.
• Accuracy depends on similarity between training data and deployment camera.

Recommended Deployment Entry Points

For MP4 + alerts:

alert_monitor.py


For live streaming:

ffmpeg2.py


For validation:

test_csrnet_agent.py
