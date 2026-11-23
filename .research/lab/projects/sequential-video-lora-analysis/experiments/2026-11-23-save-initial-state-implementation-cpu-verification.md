---
project: sequential-video-lora-analysis
date: 2026-11-23
record_type: implementation-cpu-verification
status: verified
research_repository: tamaki-lab/2026_09_ishikawa_sequential-video-lora
research_branch: feature-save-initial-state
base_commit: 59bade2
research_commits: [b885fda]
spec: ../specs/2026-11-23-save-initial-state-and-seed1-sequential-run-spec.md
---

# 学習前の状態の保存：実装と CPU での確認

[承認済み spec](../specs/2026-11-23-save-initial-state-and-seed1-sequential-run-spec.md) に従って実装し、`feature-save-initial-state@b885fda` として commit し、GitHub に push した（`feature-vit-moco@59bade2` から切った）。

- CPU での確認（spec §6 の S1〜S6）はすべて満たした。
- GPU の学習（seed 1、§3.2）はまだ行っていない。研究サーバでユーザーが実行する。

## 変更したファイル（研究コード）

| ファイル | 変更 |
|---|---|
| `conf/moco/config.yaml` | `training.save_initial_state: false` を追加 |
| `training/checkpoint.py` | `save_initial_state(model, ctx)` を追加。rank 0 が `initial_state.pt` を書き、ハッシュを返す |
| `training/loop.py` | `build_model` の直後に、設定が `true` のときだけ `save_initial_state` を呼ぶ |
| `training/launcher.py` | `run_report.json` に `initial_state` を入れる（`true` のときだけ）。`RUN_ARTIFACTS` に `initial_state.pt` を追加 |
| `test/model/test_vit_moco_initial_state.py` | CPU のテスト 7 件（新規） |

## 保存されるもの

`initial_state.pt`：

```python
{"format": "moco_vit_initial_state/v1", "global_step": 0, "model": <state_dict>}
```

- `model` は checkpoint の `model` と同じ形式。query と key の LoRA の A（seed で決まる）・B（0）、projector、Queue を含む。
- LoRA の名前は `backbone_q.vit.layers.<i>.attention.{q_proj,v_proj}.lora_{a,b}.weight`。

`run_report.json` の `initial_state`：

| key | 内容 |
|---|---|
| `file` | `initial_state.pt` |
| `file_sha256` | ファイルの sha256 |
| `state_sha256` | state_dict 全体のハッシュ（`utils.hashing.state_sha256`） |
| `query_lora_state_sha256` | query 側の LoRA の A・B だけのハッシュ（Full FT では `null`） |
| `query_lora_tensors` | query 側の LoRA の tensor の数（ViT-B/16・q と v なら 48） |

後から使うときの読み方：

```python
state = torch.load("<run>/initial_state.pt", map_location="cpu", weights_only=True)["model"]
a0 = state["backbone_q.vit.layers.0.attention.q_proj.lora_a.weight"]  # 学習前の A
```

## CPU での確認

この環境（クラウド、CPU のみ）で行った。

- Python 3.13、torch 2.15.0、transformers 5.24.0。研究サーバとは版が違う可能性がある。
- **`conf/moco/data/` は GitHub の commit に入っていない**（`.gitignore` の `data/` に当たる）。そのため、コードが読む key から、テスト用のデータ設定（`imagenet`・`anet_frames`・`anet_clips`）をこの環境だけで組み立てた。commit はしていない。
- 別リポジトリの `sequential_loader` がこの環境にないため、それを読み込む 3 ファイル（`test_vit_moco_sequential_clips.py`、`test_activitynet_vit_clip_feature.py`、`test_50salads_vit_bridge.py`）は、変更前・変更後とも読み込みの段階でエラーになる。順に読む学習の経路は、研究サーバでの実行が最初の確認になる。

### 新しいテスト（7 件すべて PASS）

| spec の条件 | テスト | 結果 |
|---|---|---|
| S1 | 既定は `false`。そのときファイルを作らず、`run_report.json` に `initial_state` がない | PASS |
| S2 | 保存した state_dict が、同じ設定で `build_model` したモデルと全 tensor で bitwise に一致（LoRA・Full FT・4 フレーム clip） | PASS |
| S3 | `run_report.json` のハッシュが、保存したファイルから計算し直した値と一致 | PASS |
| S4 | LoRA の B はすべて 0、A は 0 でない。key 側は query 側の写し。seed 1 では A がすべて変わり、B は 0 のまま | PASS |
| S5 | `true` と `false` の 2 run（CPU 2 プロセス、3 step）で、metrics（時間を除く）、最後の状態のハッシュ、`config_identity_sha256`、step 3 の checkpoint が bitwise に一致 | PASS |

### 既存のテスト（S6）

変更前（`59bade2`）と変更後（`b885fda`）で、`test/` 全体を同じ環境・同じ設定で実行した（`pytest test --continue-on-collection-errors`）。

| | 変更前 | 変更後 |
|---|---|---|
| passed | 658 | 666 |
| failed | 204 | 204 |
| errors | 21 | 21 |
| skipped | 92 | 92 |

- **失敗とエラーの集合（225 件）は、変更前と変更後で完全に同じだった** → S6 PASS。
- passed の増加 8 件は、新しいテスト 7 件と、上書き防止のテスト（`RUN_ARTIFACTS` から作る parametrize）に `initial_state.pt` の場合が 1 件増えた分。
- 変更前から失敗しているのは、`test_image_models.py`（80）、`test_model_factory.py`（72）、`test/utils/test_checkpoint.py`（24）、`test/setup/test_optimizer.py`（16）、`test_videomodels.py`（16）、`test/dataset/test_video_folder.py`（12）、`test/setup/test_scheduler.py`（2）と、`sequential_loader` がない 3 ファイル。ViT MoCo のテスト（`test_vit_moco_*`）に失敗はない。これらの失敗はこの環境（ライブラリの版など）によるものと考えられるが、原因は確かめていない。

## まだ行っていないこと

- GPU での学習（seed 1、spec §3.2）。
- 研究サーバでの、順に読む学習の経路での保存の確認（最初の run で `initial_state.pt` と `run_report.json` の `initial_state` を確かめる）。
