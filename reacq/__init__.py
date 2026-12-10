"""Uncertainty-aware re-acquisition around a frozen ORTrack.

Modules
  paths          where ORTrack, the datasets and the saved files live
  datasets       evaluation sets, frame paths and the saved ORTrack baseline runs
  kalman         constant-velocity Kalman filter on the target box
  ortrack        loading the frozen ORTrack and running one search on a chosen crop
  presence_head  the learned presence head (features and MLP)
  tracker        the method: ORTrack alone, score trust and learned trust
  bars           the synthetic full-occlusion benchmark (ground-fixed black bars)
  homography     frame-to-frame camera motion, used to fix the bars to the ground
  background     real-background patches that hide the target in head-training crops
  calibration    isotonic regression (score or head output -> probability of a correct box)
  metrics        IoU, frames to recover, Success AUC, bootstrap intervals
  smoothness     box jumps and centre error while the target is hidden
"""
