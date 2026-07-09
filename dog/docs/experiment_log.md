# Experiment log

Runs are appended automatically by `train_baseline.py`.

## synthetic
- **run_id**: synthetic
- **models**: ['rf', 'cnn1d', 'cnn_lstm']
- **metrics**: {'rf': 1.0, 'cnn1d': 1.0, 'cnn_lstm': 0.9738980422562513}

## dog/outputs/smoke_test/synthetic/synthetic_smoke
- **run_id**: dog/outputs/smoke_test/synthetic/synthetic_smoke
- **models**: ['rf', 'cnn1d', 'cnn_lstm']
- **metrics**: {'rf': 0.9879, 'cnn1d': 0.4743, 'cnn_lstm': 0.2767}

## dog/outputs/smoke_test/real_posture/neck_acc_25hz_smoke
- **run_id**: dog/outputs/smoke_test/real_posture/neck_acc_25hz_smoke
- **models**: ['rf', 'cnn1d', 'cnn_lstm']
- **metrics**: {'rf': 0.371, 'cnn1d': 0.1727, 'cnn_lstm': 0.1474}

## dog/outputs/smoke_test/holdout_check/synthetic_smoke
- **run_id**: dog/outputs/smoke_test/holdout_check/synthetic_smoke
- **split**: holdout
- **models**: ['rf']
- **metrics**: {'rf': 0.9749}

## dog/outputs/hierarchical/neck_6_50hz_4cls_smoke
- **run_id**: dog/outputs/hierarchical/neck_6_50hz_4cls_smoke
- **hierarchical**: True
- **split**: holdout
- **e2e_macro_f1**: 0.6109

## dog/outputs/ablation/E1_neck_acc/neck_acc_50hz_4cls
- **run_id**: dog/outputs/ablation/E1_neck_acc/neck_acc_50hz_4cls
- **split**: holdout
- **models**: ['rf']
- **metrics**: {'rf': 0.5386}

## dog/outputs/ablation/E1_neck_6/neck_6_50hz_4cls
- **run_id**: dog/outputs/ablation/E1_neck_6/neck_6_50hz_4cls
- **split**: holdout
- **models**: ['rf']
- **metrics**: {'rf': 0.5398}

## dog/outputs/ablation/E3_hierarchical/neck_6_50hz_4cls
- **run_id**: dog/outputs/ablation/E3_hierarchical/neck_6_50hz_4cls
- **hierarchical**: True
- **split**: holdout
- **e2e_macro_f1**: 0.5543

## dog/outputs/ablation/E3_flat_rf/neck_6_50hz_4cls
- **run_id**: dog/outputs/ablation/E3_flat_rf/neck_6_50hz_4cls
- **split**: holdout
- **models**: ['rf']
- **metrics**: {'rf': 0.5398}

## dog/outputs/ablation/E4_hier_balanced/neck_6_50hz_4cls
- **run_id**: dog/outputs/ablation/E4_hier_balanced/neck_6_50hz_4cls
- **hierarchical**: True
- **split**: holdout
- **e2e_macro_f1**: 0.5466

## Ablation E1–E4 (holdout, 2026-06-12)

| Run | macro-F1 | lie recall |
|-----|----------|------------|
| E1 neck_acc | 0.539 | 0.110 |
| E1 neck_6 | 0.540 | 0.108 |
| E3 flat RF | 0.540 | 0.108 |
| E3 hierarchical | **0.554** | **0.131** |
| E4 hier + class_weight | 0.547 | 0.113 |

Hierarchical beats flat on lie recall (+0.02) and macro-F1 (+0.015).

## dog/outputs/filternet/neck_6_50hz_4cls
- **stage1_filternet_lite macro-F1**: 0.868 (holdout smoke, 3 dogs)

## dog/outputs/onnx
- **stage1 ONNX**: exported; ~0.42 ms/window CPU (batch 32)
- **stage2 ONNX**: exported; ~0.42 ms/window CPU

## Cross-dataset (posture neck_6 → collar)
- **train**: `neck_6_50hz_4cls.npz` (mpph6bmn7g)
- **test**: `collar_25hz.npz` (smoke proxy from df_raw until MATLAB export)
- **macro-F1**: 0.955 (smoke — same source domain; re-run with real vxhx export for domain shift)
