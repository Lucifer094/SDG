# Semantic Density-Guided ResNet for Dense Infrared Small Target Detection

---

## 1. Motivation

Dense infrared small-target scenes usually contain **multiple weak targets in cluttered backgrounds**.  
Compared with single-target scenes, dense scenes show **stronger and more stable high-level semantics**, which can be used to guide lower layers.

![Dense vs. single-target semantics](fig/fig1.png)

SDG-ResNet explicitly leverages this property by learning a **semantic density map** from high-level features and using it to enhance mid- and low-level features.

---

## 2. Method Overview

SDG-ResNet is a **lightweight plug-in** designed for ResNet backbones, targeting **dense infrared small target detection** under a DINO-style detector.

The core idea is:

1. Use the highest-level feature map (e.g., ResNet `res5`) to predict a **semantic density map**:
   - A single-channel map in `[0, 1]` that roughly indicates where targets / dense target clusters are.

2. Use this semantic density map to **refine mid- and low-level features** (e.g., `res4` and `res3`):
   - Emphasize regions with high semantic density.
   - Suppress background clutter.
   - Keep `res5` itself clean, without applying refinement on it.

The plugin is built from three modules (see the overall framework below):

![Overall framework of SDG-ResNet](fig/fig3.jpg)

### `SemanticDensityHead`

- Input: `res5` (e.g., 2048 channels).  
- Output: 1-channel semantic density map of shape `[B, 1, H5, W5]`.  
- Implemented by: 1×1 conv + BN + ReLU + 3×3 conv, followed by sigmoid.

### `SemanticGuidedRefineBlock`

- Inputs: low-level feature (`res3` / `res4`) and the semantic density map.  
- Steps:
  1. Upsample the density map to match the low-level resolution.  
  2. Project both low-level feature and density to a reduced dimension `r = C_low / reduce_ratio`.  
  3. Concatenate and fuse them via a small 3×3 conv block.  
  4. Predict a 1-channel gate and refine the low-level feature in a residual manner:  

     ```text
     enhanced = x_low * gate
     out = x_low + gamma * (enhanced - x_low)
     ```

     where `gamma` is a learnable scalar, initialized to a small value (e.g., `1e-2`).

### `ResNetWithSemanticDensityGuidance`

- A wrapper around a standard detectron2-style ResNet backbone.  
- Forward:

  ```python
  feats = backbone(x)        # {"res3": ..., "res4": ..., "res5": ...}
  density = density_head(feats["res5"])
  res4_enh = SDGR(res4, density)
  res3_enh = SDGR(res3, density)
  return {"res3": res3_enh, "res4": res4_enh, "res5": res5}
  ```

**Key properties**

- **Lightweight**: only 1×1 / 3×3 convolutions.  
- **Plug-and-play**: same interface as a normal ResNet backbone (`"res3"`, `"res4"`, `"res5"`).  
- **Task-friendly**: designed for dense infrared small targets in cluttered backgrounds.

---

## 3. IR-SatDense Dataset

The SDG-ResNet plugin is mainly evaluated on the **IR-SatDense** dense infrared small target dataset, which contains various complex backgrounds and target densities.

![Dataset examples and AMID distribution](fig/fig2.png)

- The left part shows typical background types.  
- The right ring chart illustrates the distribution of scene difficulty and AMID-based density levels.

### 3.1 Download

The dataset is provided as a compressed package **IR-SatDense.zip**:

- Link (Baidu Netdisk):  
  **https://pan.baidu.com/s/14iuBmYMm72bLKVYuU7IQHA**  
- Extraction code: **re4y**

You can unzip the dataset **anywhere** on your disk; it does **not** need to be placed under a specific folder such as `detrex/datasets`.  
After decompression, the root of IR-SatDense is organized as:

```text
IR-SatDense/
  coco/
    annotations/
    image/
    train2025/
    val2025/
    test2025/
    test2025_1/
    test2025_2/
    test2025_3/
  point/
    point/
    point_1/
    point_2/
    point_3/
  segmentation/
    image/
    image_1/
    image_2/
    image_3/
    img_idx/
    mask/
    mask_1/
    mask_2/
    mask_3/
    stats/
    stats_1/
    stats_2/
    stats_3/
    txt/
    txt_1/
    txt_2/
    txt_3/
```

- The **`coco/`** folder contains COCO-style annotations (`annotations/*.json`) and image splits (`train2025`, `val2025`, `test2025*`) used by the detection experiments in this repo.  
- The **`point/`** folder stores point-level annotations.  
- The **`segmentation/`** folder provides pixel-level masks, statistics, and related metadata for segmentation-based experiments.

In your own environment, please modify the dataset path in `dino_sdg_resnet_example.py` (or your custom dataset config) so that it points to the correct `IR-SatDense/coco/` location, for example:

```python
# pseudo code example
DATASET_ROOT = "/path/to/IR-SatDense/coco"
```

---

## 4. Experimental Results

### 4.1 Quantitative Results

The SDG-ResNet plugin is evaluated under a DINO-based detector in detrex and compared with both traditional ISTD methods and Transformer-based detectors.

![Quantitative comparison on IR-SatDense](fig/table1.png)

- `DINO` denotes the original DINO with a standard ResNet-50 backbone.  
- `DINO +` (ours) denotes DINO with the proposed SDG-ResNet backbone.  
- PD and FA are reported for different AMID ranges to reflect different density levels.

You can also summarize results in text form, for example:

```text
On the IR-SatDense dataset, SDG-ResNet improves PD at similar or lower FA
compared to the DINO ResNet-50 baseline. Please refer to the paper for
detailed quantitative results and ablation studies.
```

### 4.2 Qualitative Results

Below we show several qualitative examples comparing **DINO** and **DINO + SDG-ResNet**.

![Qualitative comparison between DINO and DINO+SDG-ResNet](fig/fig4.jpg)

- Green points / boxes: true detections.  
- Red points / boxes: false alarms.  
- SDG-ResNet effectively suppresses clutter and recovers more dense small targets.

---

## 5. Repository Contents

Current repository consists of two Python files:

### 5.1 `sdg_resnet_plugin.py`

Implements the core plugin:

- `SemanticDensityHead`  
- `SemanticGuidedRefineBlock`  
- `ResNetWithSemanticDensityGuidance`

Assumed backbone interface:

```python
feats = backbone(x)

assert "res3" in feats and "res4" in feats and "res5" in feats

# feats["res3"]: Tensor of shape [B, C3, H3, W3]
# feats["res4"]: Tensor of shape [B, C4, H4, W4]
# feats["res5"]: Tensor of shape [B, C5, H5, W5]
```

The wrapper returns:

```python
{
  "res3": refined_res3,
  "res4": refined_res4,
  "res5": original_res5,
}
```

So it can be directly used by any neck expecting `res3` / `res4` / `res5` (e.g., `ChannelMapper` in detrex).

### 5.2 `dino_sdg_resnet_example.py`

- A **LazyConfig** example showing how to integrate `ResNetWithSemanticDensityGuidance` into **DINO** in detrex.  
- Typical logic:
  - Build `ResNet` backbone (from detectron2).  
  - Wrap it by `ResNetWithSemanticDensityGuidance`.  
  - Connect to:
    - `ChannelMapper` neck,  
    - `DINOTransformerEncoder` / `DINOTransformerDecoder`,  
    - `DINOCriterion` + loss weight dict expansion (for encoder / decoder auxiliary losses).  
- This file can be used directly as a training config in detrex.

---

## 6. How to Use with detrex

### 6.1 Prepare detrex

```bash
git clone https://github.com/IDEA-Research/detrex.git
cd detrex
# install dependencies following detrex official docs
```

Ensure that **PyTorch**, **CUDA**, **detectron2**, and **detrex** are correctly installed.

### 6.2 Put this repo into detrex

**Option A: As a detrex project**

Place the two files under `projects/sdg_resnet/`:

```text
detrex/
  ├── projects/
  │   ├── dino/
  │   └── sdg_resnet/
  │       ├── sdg_resnet_plugin.py
  │       └── dino_sdg_resnet_example.py
  └── tools/
      └── train_net.py
```

**Option B: Separate repo + PYTHONPATH**

If you keep this repo separately:

```bash
export PYTHONPATH=/path/to/this_repo:$PYTHONPATH
```

and import it where needed:

```python
from sdg_resnet_plugin import ResNetWithSemanticDensityGuidance
```

---

## 7. Training & Evaluation Examples

Below examples assume:

- You are inside the `detrex` root directory.  
- The config file is at `projects/sdg_resnet/dino_sdg_resnet_example.py`.

### 7.1 Training

```bash
python tools/train_net.py   --num-gpus 4   --config-file projects/sdg_resnet/dino_sdg_resnet_example.py
```

Notes:

- Set `--num-gpus` according to your hardware.  
- Inside `dino_sdg_resnet_example.py`, set:
  - `num_classes` according to your dataset.  
  - Training schedule / output directory as you like.

### 7.2 Evaluation

Assuming your trained checkpoint is saved as `outputs/sdg_resnet/model_final.pth` (or similar):

```bash
python tools/train_net.py   --num-gpus 1   --config-file projects/sdg_resnet/dino_sdg_resnet_example.py   --eval-only   train.init_checkpoint=outputs/sdg_resnet/model_final.pth
```

Adjust the checkpoint path and output directory accordingly.

---

## 8. Citation

If you find this plugin or the corresponding paper useful in your research, please consider citing:

```bibtex
@article{zhang2026semantic,
  title   = {Semantic Density-Guided ResNet for Dense Infrared Small Target Detection},
  author  = {Zhang, Xin and An, Wei and Ying, Xinyi and Li, Ruojing and Chen, Nuo and Li, Boyang and Xiao, Chao and Li, Miao},
  journal = {Remote Sensing},
  volume  = {18},
  number  = {9},
  pages   = {1397},
  year    = {2026},
  doi     = {10.3390/rs18091397}
}
```
You may also need to cite **detrex** and **DINO** if you use them in your work.

---
