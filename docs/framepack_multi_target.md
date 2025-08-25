# FramePack Multi-Target Training

## 概要

このドキュメントでは、FramePackの1フレーム学習機能を拡張した**マルチターゲット学習**について説明します。この機能により、1枚のcontrol画像から複数の異なるインデックス位置の画像を同時に学習できます。

## フレーム配分の仕様

### 配分ルール
- **最初のターゲット**: 必ず1フレーム
- **残りのターゲット**: 各4フレームずつ
- **ウィンドウサイズ計算式**: `fp_latent_window_size = 1 + (ターゲット数 - 1) × 4`

### 配分例とパターン

#### 2ターゲット（最小ウィンドウサイズ5）
```toml
fp_latent_window_size = 9        # 1 + (2-1) × 4 = 5が最小、9でも対応可能
fp_custom_indices = [5, 9]       # パターン: 555559999
```

#### 3ターゲット（最小ウィンドウサイズ9）
```toml
fp_latent_window_size = 9        # 1 + (3-1) × 4 = 9（ピッタリ）
fp_custom_indices = [1, 5, 9]    # パターン: 155559999
fp_custom_indices = [2, 4, 6]    # パターン: 244446666
```

#### 3ターゲット（拡張ウィンドウサイズ13）
```toml
fp_latent_window_size = 13       # 1 + (3-1) × 4 = 9が最小、13でも対応可能
fp_custom_indices = [1, 7, 13]   # パターン: 15555777713131313
```

### エラーになる設定例

#### ターゲット数とウィンドウサイズが合わない
```toml
fp_latent_window_size = 9
fp_custom_indices = [1, 3, 7, 9]  # 4ターゲット → 必要サイズ13、実際9 → エラー
```

#### 最小サイズ未満
```toml
fp_latent_window_size = 5
fp_custom_indices = [1, 5, 9]     # 3ターゲット → 必要サイズ9、実際5 → エラー
```

## データセット構成

### ファイル構造
```
dataset/
├── controls/
│   ├── 01.png      <- control画像
│   ├── 02.png      <- 別のcontrol画像
│   └── ...
└── images/
    ├── 01_1.png    <- index 1のtarget画像
    ├── 01_5.png    <- index 5のtarget画像
    ├── 01_9.png    <- index 9のtarget画像
    ├── 01.txt      <- キャプションファイル
    ├── 02_1.png    <- 別のtarget画像
    ├── 02_5.png
    ├── 02_9.png
    ├── 02.txt      <- 別のキャプション
    └── ...
```

### 設定ファイル例
```toml
[datasets.multi_target]
image_directory = "dataset/images"     # target画像とキャプションのディレクトリ
control_directory = "dataset/controls" # control画像のディレクトリ
cache_directory = "dataset/cache"
caption_extension = ".txt"
resolution = [640, 640]
batch_size = 1
num_repeats = 1
enable_bucket = true
bucket_no_upscale = false

# マルチターゲット学習の設定
fp_latent_window_size = 9
fp_custom_indices = [1, 5, 9]  # 学習するtargetインデックス（5-15程度推奨）
```

### ファイル命名規則
- **Control画像**: `basename.extension` (例: `01.png`)
- **Target画像**: `basename_index.extension` (例: `01_1.png`, `01_5.png`, `01_9.png`)
- **キャプション**: `basename.txt` (例: `01.txt`)

## 学習の流れ

### 1. キャッシング
```bash
python src/musubi_tuner/fpack_cache_latents.py \
    --dataset_config config.toml \
    --vae path/to/vae.safetensors \
    --image_encoder path/to/image_encoder.safetensors \
    --multi_frame
```



### 2. テキストエンコーダーキャッシング
```bash
python src/musubi_tuner/fpack_cache_text_encoder_outputs.py \
    --dataset_config config.toml \
    --text_encoder1 path/to/text_encoder1 \
    --text_encoder2 path/to/text_encoder2 \
    --multi_frame
```



### 3. 学習
```bash
accelerate launch --mixed_precision bf16 src/musubi_tuner/fpack_train_network.py \
    --dit path/to/dit_model \
    --vae path/to/vae.safetensors \
    --text_encoder1 path/to/text_encoder1 \
    --text_encoder2 path/to/text_encoder2 \
    --image_encoder path/to/image_encoder.safetensors \
    --dataset_config config.toml \
    --multi_frame \
    --network_module networks.lora_framepack \
    --network_dim 32 \
    --output_dir output \
    --output_name multi_target_lora
```


### 4. 推論
```bash
python src/musubi_tuner/fpack_generate_video.py \
    --dit path/to/dit_model \
    --vae path/to/vae.safetensors \
    --text_encoder1 path/to/text_encoder1 \
    --text_encoder2 path/to/text_encoder2 \
    --image_encoder path/to/image_encoder.safetensors \
    --image_path control_image.png \
    --prompt "description of transformation" \
    --multi_frame_inference "target_index=1,5,9" \
    --lora_weight path/to/multi_target_lora.safetensors \
    --lora_multiplier 1.0 \
    --attn_mode flash \
    --output_type images \
    --save_path output   
```

**重要な設定:**
- `--multi_frame`フラグは**推論時には不要**（学習時のキャッシング専用）
- `--multi_frame_inference "target_index=1,5,9"`で複数インデックス推論を指定
- `--attn_mode flash`でメモリ効率を向上（推奨）
- `--output_type images`で画像形式での出力を指定

**出力ファイル形式:**
- `20250825_143022_42_control_idx001.png` (1フレーム目の変換結果)
- `20250825_143022_42_control_idx005.png` (5フレーム目の変換結果)  
- `20250825_143022_42_control_idx009.png` (9フレーム目の変換結果)

## 推論の特徴

### モデル効率化
- **LoRAマージ**: ベースモデルとLoRAを1回だけマージして全ターゲットインデックスで再利用
- **メモリ効率**: テキストエンコーダー、画像エンコーダーを使い回し
- **高速推論**: キャッシュされたテキストエンコーディングを再利用

### 柔軟な指定方法
- **完全形式**: `--multi_frame_inference "target_index=1,5,9"`
- **簡略形式**: `--multi_frame_inference "1,5,9"`
- **単一指定**: `--multi_frame_inference "target_index=5"`

## 重要な制約と注意事項

### フレーム配分制約
- **配分ルール**: 最初のターゲットが1フレーム、残りのターゲットが各4フレーム
- **計算式**: `fp_latent_window_size ≥ 1 + (ターゲット数 - 1) × 4`
- **エラー条件**: 制約を満たさない場合は学習開始時にエラーで停止

### データセット要件
- **画像データセット**を使用してください（動画データセットではありません）
- **ディレクトリ構成**: `control_directory`と`image_directory`を適切に分離
- **ファイル命名**: target画像は`basename_index.extension`形式で命名

### target_index推奨範囲
- **推奨範囲**: 5から15程度の値（元のFramePackの制限に従う）
- **制限なし**: コード上は任意の正整数が指定可能（推奨値は経験的なもの）

### 学習・推論の注意点
- **一致必須**: 学習時の`fp_custom_indices`と推論時の`target_index`は一致させること
- **キャッシング**: `--multi_frame`フラグは学習時のキャッシングでのみ使用
- **推論効率**: 複数インデックスでもモデルは1回のみ読み込み、メモリ効率が高い
- **出力形式**: 各ターゲットインデックスごとに個別の画像ファイルを出力
