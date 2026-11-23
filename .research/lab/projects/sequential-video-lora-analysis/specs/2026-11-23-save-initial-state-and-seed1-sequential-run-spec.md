---
project: sequential-video-lora-analysis
date: 2026-11-23
spec_type: implementation-and-experiment
status: implemented
research_repository: tamaki-lab/2026_09_ishikawa_sequential-video-lora
research_branch: feature-save-initial-state（feature-vit-moco から切る）
base_commit: 59bade2
source_material: ../materials/2026-11-19-lora-svd-current-state-mtg-materials.md
---

# 学習前の状態の保存と、seed 1 の順に読む学習の spec

**Status: implemented（2026-11-23 ユーザー承認、同日に実装と CPU での確認を完了。GPU の学習は研究サーバでユーザーが実行する）**

## 1. 目的

2026-11-19 の LoRA 特異値分解の資料で、候補 A として挙げた「seed だけを変えて順に読む学習をやり直す」を行う。

- 順に読む 3 run どうしで ΔW の向きが似ていた（φ 0.52〜0.66）が、全 run が seed 0 だったため、理由を切り分けられなかった。
- seed 1 の run を作り、φ の基準を作る。

あわせて、ユーザーの指示（2026-11-23）により、**LoRA の初期値を後から使えるように記録する**。

## 2. 前提（コード調査で確認済み、2026-11-23）

基準：研究コード `feature-vit-moco@59bade2`。

- **学習前の状態は今は残らない**。
  - `training.checkpoint_steps` は 1 以上しか受け付けない（`training/config.py`）。step 0 の checkpoint は作れない。
  - `run_report.json` にも、学習前の LoRA の値やハッシュは入らない。
- **初期値は seed で決まる**（`training/model_factory.py` の `build_model`）。
  - `torch.manual_seed(seed)` の後に backbone を作る。このとき LoRA の A が決まる（`kaiming_uniform`）。B は 0。
  - もう一度 `torch.manual_seed(seed)` してから projector と Queue を作る。
- **seed は loader の乱数にも使われる**（`dataset/activitynet_sequential.py` の `MultiStreamConfig(seed=...)`）。
  - そのため、`training.seed=1` は LoRA の A の初期値だけでなく、projector と Queue の初期値、順に読む loader の乱数も変える。
- `config_identity`（checkpoint の照合に使う情報）は決まった key だけを取り出して作る。`training` からは `seed`・`global_batch_size`・`epochs` だけ。新しい key を足しても、既存の checkpoint の照合は変わらない。

## 3. 採用した内容

### 3.1 研究コードの変更

1. **設定を 1 つ足す**：`training.save_initial_state`（`conf/moco/config.yaml`、既定は `false`）。
2. **`true` のときだけ `initial_state.pt` を保存する**（`training/checkpoint.py` の `save_initial_state`、`training/loop.py` から呼ぶ）。
   - タイミング：`build_model` の直後で、GPU への転送・DDP・最初の更新・resume より前。
   - 中身：`{"format": "moco_vit_initial_state/v1", "global_step": 0, "model": <state_dict>}`。`model` は checkpoint の `model` と同じ形式（query と key の LoRA の A・B、projector、Queue を含む）。
   - rank 0 だけが書く。乱数は使わない。
3. **`run_report.json` に `initial_state` を記録する**（`true` のときだけこの key がある）。
   - `file`、`file_sha256`、`state_sha256`（state_dict 全体）、`query_lora_state_sha256`（query 側の LoRA の A・B だけ）、`query_lora_tensors`。
4. **上書きの防止**：`initial_state.pt` がある出力フォルダには、ほかの run の成果物と同じく run を始めない（`RUN_ARTIFACTS` に追加）。

### 3.2 実験（研究サーバでユーザーが実行）

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python main_moco.py +experiment=g2 training.seed=1 training.save_initial_state=true experiment_name=g2_seed1
```

- 順に読む・4 フレーム・stride 16・6,255step・LoRA・学習率 3e-4。seed と `save_initial_state` 以外は、前回の run（g2、[記録](../experiments/2026-11-04-sequential-loader-clip-moco-lora-g2-gpu-evidence.md)）と同じ。
- 約 20 時間の見込み。

## 4. 対象外

- 学習の計算、既存の checkpoint の形式、`config_identity` は変えない。
- step 0 を `training.checkpoint_steps` に入れられるようにはしない（resume の扱いが変わるため）。
- 既存の run の初期値を後から作り直すことは、この spec では扱わない。
- seed を 2 以上にする run、ほかの設定（stride・フレーム数など）の変更。

## 5. 互換性

- 既定は `false` なので、これまでの実験の出力と `run_report.json` の key は変わらない。
- `resolved_config.yaml` には `training.save_initial_state: false` が 1 行増える。
- 2026-11-11 より前の `resolved_config.yaml`（この key がない）を読むときは、`false` として扱う。
- 既存の checkpoint からの resume は、これまでどおりできる（`config_identity` は変わらない）。
- resume する run で `true` にした場合、保存されるのは resume する前の、作った直後のモデル（seed で決まる初期値）である。

## 6. 成功条件（CPU で確認）

| # | 条件 | 結果 |
|---|---|---|
| S1 | `false`（既定）のとき、`initial_state.pt` を作らず、`run_report.json` に `initial_state` がない | PASS |
| S2 | 保存した state_dict が、同じ設定で `build_model` したモデルと全 tensor で bitwise に一致する（LoRA・Full FT・4 フレーム clip） | PASS |
| S3 | `run_report.json` のハッシュが、保存したファイルから計算し直した値と一致する | PASS |
| S4 | LoRA の B は 0、A は 0 でない。seed 1 では A が変わり、B は 0 のまま。key 側は query 側の写し | PASS |
| S5 | `true` と `false` で、metrics（時間を除く）、最後の状態のハッシュ、`config_identity_sha256`、step 3 の checkpoint が bitwise に一致する | PASS |
| S6 | 既存のテストの失敗の集合が、変更前と同じ | 実装記録を参照 |

GPU の学習（§3.2）の完走と、その結果は別の実験記録に書く。

## 7. Git

- `feature-vit-moco@59bade2` から `feature-save-initial-state` を切って commit し、GitHub に push する（2026-11-23 ユーザー承認）。
- 研究サーバでは、この commit を pull してから §3.2 を実行する（runner は clean な commit でないと GPU で動かない）。

## 8. 参照

- [LoRA 特異値分解の資料（候補 A）](../materials/2026-11-19-lora-svd-current-state-mtg-materials.md)
- [LoRA 特異値分解の結果と考察](../experiments/2026-11-19-lora-svd-results-and-discussion.md)
- [前回の順に読む学習（seed 0、stride 16）](../experiments/2026-11-04-sequential-loader-clip-moco-lora-g2-gpu-evidence.md)
