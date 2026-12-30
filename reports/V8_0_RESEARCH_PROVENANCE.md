# VISTA-VLM V8.0 Research Provenance Manifest

**Generated:** `2026-12-30T08:29:48Z`

```json
{
  "experiment_id": "v8_0_real_visa_full12_20261230T082303Z_s42_627a5855",
  "vista_version": "8.0.0",
  "evaluation_code_commit": "df497e56f7e04f2d614dd3dd31a5d2cccbf7a6ea",
  "model_source_commit": "df497e56f7e04f2d614dd3dd31a5d2cccbf7a6ea",
  "artifact_type": "non_parametric_memory_bank",
  "model_checkpoint_sha256": "none",
  "memory_bank_sha256": "49d3671c416627fa60f1284fd885eeed34d301a6e2211b49b60002654a02005e",
  "backbone_model_id": "facebook/dinov2-small",
  "backbone_revision": "ed25f3a31f01632728cabb09d1542f84ab7b0056",
  "backbone_checkpoint_sha256": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
  "backbone_weights_status": "pretrained_verified",
  "dataset_provenance": "real_public_dataset",
  "dataset_manifest_sha256": "27f32afe598d48cbd67752becfb7aea424609a8fac7702c88773ee042040aad0",
  "config_path": "configs/qualification_v8_0.yaml",
  "config_sha256": "a385500831f113802d8b724d9f18e4799523444764e4738b36b044c1f0854b92",
  "calibration_sha256": "35afa0cb4b4ce289b57a6266907d34eac179388172cc6f46d7e5b38fc1d06d7e",
  "seed": 42,
  "epochs_budget": 0,
  "epochs_completed": 0,
  "device": "cuda",
  "hardware_summary": "NVIDIA GeForce RTX 2050 (12 threads, CUDA=True)",
  "python_version": "3.12.16",
  "torch_version": "2.6.0+cu124",
  "software_versions": {
    "python": "3.12.16",
    "torch": "2.6.0+cu124",
    "transformers": "5.27.1",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "sklearn": "1.10.0",
    "cv2": "5.1.0",
    "PIL": "13.0.0"
  },
  "timestamp": "2026-12-30T08:23:03Z",
  "git_dirty": true,
  "is_provisional": true,
  "reproduce_command": "python scripts/run_v8_0_experiments.py",
  "is_real": true,
  "dataset_archive_sha256": "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
  "split_protocol": "official_visa_split_csv_v8_5partition",
  "sample_count": 1298,
  "categories_evaluated": 12,
  "selected_config_name": "b4812_cs4000_s2.5_3nn_mean_max_f1",
  "selected_config": {
    "layers": [
      4,
      8,
      12
    ],
    "max_patches": 4000,
    "k_neighbors": 3,
    "agg": "mean",
    "smooth_sigma": 2.5,
    "score_mode": "max",
    "thresh_objective": "f1"
  },
  "selection_split": "val_select_only_no_test_leakage",
  "runtime_seconds": 2978.81,
  "note": "Non-parametric Track A (VISTA-Memory) selected strictly on val_select. Track B (VISTA-Full learned decoder + HighResSkip) trained & evaluated separately in experiments/v8_0/track_b_vista_full_training.json. All 12 VisA categories carry V7.4 historical exposure disclosure."
}
```
