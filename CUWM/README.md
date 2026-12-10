<div align="center">

<h1>🌍 Computer-Using World Model (CUWM)</h1>

<p><strong>Two-Stage Multimodal World Modeling for Safe, Offline Test-Time Action Search in Desktop GUI Agents</strong></p>

<p>
  <a href="https://microsoft.github.io/DKI_LLM/cuwm/cuwm_index.html"><img src="https://img.shields.io/badge/Project-Page-0ea5e9?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://doi.org/10.1145/3862868.3871221"><img src="https://img.shields.io/badge/KDD_2027-Research_Track_V.1-1f6feb?style=for-the-badge&logo=acm&logoColor=white" alt="KDD 2027"></a>
  <a href="https://arxiv.org/abs/2602.17365"><img src="https://img.shields.io/badge/arXiv-2602.17365-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2602.17365"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Paper-2602.17365-ffd21e?style=for-the-badge&labelColor=555555" alt="HF Paper"></a>
  <!-- TODO: Replace #models-and-data with final Hugging Face model & dataset URLs -->
  <a href="#models-and-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Weights-TBD-ffd21e?style=for-the-badge&labelColor=555555" alt="Model Weights TBD"></a>
  <a href="#models-and-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Dataset-TBD-2da44e?style=for-the-badge&labelColor=555555" alt="Dataset TBD"></a>
  <a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge" alt="MIT License"></a>
</p>

<p>
  <b>Yiming Guan</b><sup>*</sup>, <b>Rui Yu</b><sup>*</sup>, <b>John Zhang</b>, <b>Lu Wang</b><sup>†</sup>, <b>Chaoyun Zhang</b>, <b>Liqun Li</b>, <b>Bo Qiao</b>, <b>Si Qin</b>, <b>He Huang</b>,<br/>
  <b>Fangkai Yang</b>, <b>Pu Zhao</b>, <b>Lukas Wutschitz</b>, <b>Samuel Kessler</b>, <b>Huseyin A. Inan</b>, <b>Robert Sim</b>, <b>Saravan Rajmohan</b>, <b>Qingwei Lin</b>, <b>Dongmei Zhang</b>
</p>
<p><sub>Microsoft Research &amp; Microsoft Corporation &nbsp;|&nbsp; <sup>*</sup>Equal contribution; work done during an internship at Microsoft &nbsp;·&nbsp; <sup>†</sup>Corresponding author</sub></p>

<p>
  <a href="#highlights">Highlights</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#results">Results</a> •
  <a href="#gallery">Gallery</a> •
  <a href="#models-and-data">Weights &amp; Data</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#prompts">Prompts</a> •
  <a href="#citation">Citation</a>
</p>

<br/>

<img src="assets/cuwm_architecture.png" alt="CUWM Two-Stage Architecture Overview" width="96%"/>
<p><sub><b>Overview of CUWM (Paper Fig. 2).</b> Given the current desktop UI screenshot and a candidate action, Stage 1 predicts a structured textual description of localized UI changes, and Stage 2 synthesizes the resulting next-state UI screenshot via a fine-tuned diffusion renderer.</sub></p>

</div>

---

## 🔥 News & Release Status

- **[KDD 2027]** **Computer-Using World Model (CUWM)** has been accepted to *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027)* ([arXiv:2602.17365](https://arxiv.org/abs/2602.17365) · [🤗 HF Paper](https://huggingface.co/papers/2602.17365) · [ACM DOI](https://doi.org/10.1145/3862868.3871221)).
- **Release Checklist**:
  - [x] Full Stage 1 (SFT + Structure-Aware GRPO), Stage 2 (DiT LoRA), offline test-time action search, evaluation suite, and verbatim paper prompt templates ([`prompts/`](prompts/)).
  - [ ] **Trained LoRA Adapters** (Stage 1 SFT, Stage 1 GRPO, Stage 2 Visual DiT LoRA) — see [Weights & Data](#models-and-data) *(link TBD)*.
  - [ ] **Curated CUWM Office Transition Dataset** (2,876 train / 98 val / 339 test) — see [Weights & Data](#models-and-data) *(link TBD)*.

---

<a id="highlights"></a>
## ✨ Highlights

- **Decoupled Two-Stage UI World Modeling**: Separates semantic transition reasoning (**Stage 1**: `Qwen2.5-VL-7B-Instruct`) from high-resolution pixel rendering (**Stage 2**: `Qwen-Image-Edit-2509` with DiT LoRA), avoiding the semantic drift of direct action-to-image editing.
- **High-Fidelity Desktop UI Synthesis**: Across Microsoft Word, Excel, and PowerPoint, CUWM improves perceptual and OCR-level fidelity dramatically over direct action-only editing — cutting **LPIPS from 0.48 → 0.21**, **FID from 136.14 → 20.48**, and lifting **Text Perception Score (TPS) from 0.307 → 0.716**.
- **Consistent Downstream Agent Gains Without Fine-Tuning the Agent**: Used as an offline lookahead simulator during test-time action search, CUWM improves step-level agent task performance (offline next-action matching accuracy, *Overall Match*) across **all four frozen VLM agent backbones** (`Qwen3-VL-8B`, `GPT-4.1-mini`, `GPT-4o`, and `Gemini-2.0-Flash`) by **+0.57 to +2.94 percentage points** over no world model — outperforming both text-only simulation and proprietary `GPT-Image-1.5` rendering.
- **Structure-Aware GRPO Refinement**: Combining an LLM-as-a-Judge semantic reward with a brevity/length reward further sharpens Stage 1 transitions (**Action Consistency +1.92 to +3.64 pp over SFT**) and downstream lookahead accuracy.

---

<a id="architecture"></a>
## 🧭 Architecture & Workflow

### 1. Decoupled Two-Stage Training & Inference Pipeline

```mermaid
flowchart LR
    subgraph IN["1. Input Context"]
        direction TB
        S0["Current UI Screenshot<br/>(prev.png)"]
        ACT["Candidate Action<br/>(click / type / drag / select)"]
    end

    subgraph ST1["2. Stage 1: Textual State Transition"]
        direction TB
        VLM["Qwen2.5-VL-7B-Instruct<br/>(LoRA SFT via ms-swift)"]
        GRPO["Optional RL Refinement<br/>(Structure-Aware GRPO via verl)<br/>Judge Reward + Length Reward"]
        TXT["Structured Transition Text<br/>(Localized UI Changes Only)"]
        VLM -.-> GRPO
        VLM --> TXT
        GRPO -.-> TXT
    end

    subgraph ST2["3. Stage 2: Visual State Realization"]
        direction TB
        DIT["Qwen-Image-Edit-2509<br/>(Freeze-VL DiT LoRA<br/>via DiffSynth-Studio)"]
        S1["Predicted Next Screenshot<br/>(Layout, Controls & Text)"]
        DIT --> S1
    end

    S0 --> VLM
    ACT --> VLM
    S0 --> DIT
    TXT --> DIT

    style IN fill:#f0f7ff,stroke:#2563eb,stroke-width:1.5px,color:#1f2328
    style ST1 fill:#eefbf3,stroke:#16a34a,stroke-width:1.5px,color:#1f2328
    style ST2 fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#1f2328
    style S0 fill:#ffffff,stroke:#93c5fd,color:#1f2328
    style ACT fill:#ffffff,stroke:#93c5fd,color:#1f2328
    style VLM fill:#ffffff,stroke:#86efac,color:#1f2328
    style GRPO fill:#f0fdf4,stroke:#4ade80,stroke-dasharray: 4 3,color:#1f2328
    style TXT fill:#dcfce7,stroke:#16a34a,color:#1f2328
    style DIT fill:#ffffff,stroke:#fdba74,color:#1f2328
    style S1 fill:#ffedd5,stroke:#ea580c,color:#1f2328
```

### 2. Offline Test-Time Action Search with Frozen VLM Agents

Instead of executing irreversible clicks directly on live user documents, a frozen VLM agent proposes candidate actions, uses CUWM to simulate each candidate's resulting UI state, and selects the action whose predicted state best advances the user's goal.

```mermaid
flowchart LR
    OBS["Task Instruction +<br/>Current UI Screenshot"] --> PROP["Frozen VLM Agent<br/>Propose Top-K Actions<br/>(K = 5)"]
    PROP --> A1["Candidate a1"]
    PROP --> A2["Candidate a2"]
    PROP --> AK["Candidate aK"]

    subgraph SIM["CUWM Offline World Simulation (Zero Live Side-Effects)"]
        direction TB
        W1["Stage 1 (Text) → Stage 2 (Visual)<br/>Simulate next state ŝ₁"]
        W2["Stage 1 (Text) → Stage 2 (Visual)<br/>Simulate next state ŝ₂"]
        WK["Stage 1 (Text) → Stage 2 (Visual)<br/>Simulate next state ŝₖ"]
    end

    A1 --> W1
    A2 --> W2
    AK --> WK

    W1 --> SEL["Frozen VLM Agent<br/>Compare Simulated Outcomes<br/>& Select Best Action a*"]
    W2 --> SEL
    WK --> SEL
    OBS -.-> SEL
    SEL --> EVAL["Execute / Evaluate<br/>(Overall Match: Function, Status, Args)"]

    style SIM fill:#f5f3ff,stroke:#7c3aed,stroke-width:1.5px,color:#1f2328
    style OBS fill:#f0f7ff,stroke:#2563eb,color:#1f2328
    style PROP fill:#ffffff,stroke:#2563eb,color:#1f2328
    style SEL fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#1f2328
    style EVAL fill:#fef3c7,stroke:#d97706,color:#1f2328
    style A1 fill:#ffffff,stroke:#cbd5e1,color:#1f2328
    style A2 fill:#ffffff,stroke:#cbd5e1,color:#1f2328
    style AK fill:#ffffff,stroke:#cbd5e1,color:#1f2328
    style W1 fill:#ffffff,stroke:#c4b5fd,color:#1f2328
    style W2 fill:#ffffff,stroke:#c4b5fd,color:#1f2328
    style WK fill:#ffffff,stroke:#c4b5fd,color:#1f2328
```

<div align="center">
  <img src="assets/agent_action_selection.png" alt="World-Model-Guided Action Selection Example" width="94%"/>
  <p><sub><b>World-model-guided action selection in Excel (Paper Fig. 6).</b> Given the task <i>"Add password protection to the Excel..."</i>, CUWM simulates the next UI state for each candidate action, allowing the agent to visually verify that clicking <b>Protect Workbook</b> opens the encryption menu.</sub></p>
</div>

---

<a id="results"></a>
## 📊 Main Results

### 1. Downstream Agent Task Performance (Paper Table 6)

Step-level agent task performance (offline next-action matching accuracy, **Overall Match** ↑) across four frozen VLM agent backbones on the 339-sample Office test set:

| Agent Backbone | None | Text | Qwen-Edit (Img) | Qwen-Edit (Img+Txt) | GPT-Image-1.5 (Img) | GPT-Image-1.5 (Img+Txt) | **CUWM (Img)** | CUWM (Img+Txt) | **Δ vs. None** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-VL-8B** | 0.3895 | 0.4102 | 0.4051 | 0.4120 | 0.4137 | 0.4080 | **0.4189** | 0.4137 | **+2.94 pp** |
| **GPT-4.1-mini** | 0.4361 | 0.4279 | 0.4196 | 0.4286 | 0.4189 | 0.4127 | **0.4418** | 0.4089 | **+0.57 pp** |
| **GPT-4o** | 0.4558 | 0.4625 | 0.4506 | 0.4668 | 0.4514 | 0.4587 | **0.4720** | 0.4624 | **+1.62 pp** |
| **Gemini-2.0-Flash** | 0.3923 | 0.4008 | 0.4053 | 0.3728 | 0.4004 | 0.3821 | **0.4073** | 0.3649 | **+1.50 pp** |

<details>
<summary><b>📈 View Reference-Covered Subset Results (Appendix Table 9) &amp; Stage 1 GRPO Ablation (Table 7)</b></summary>

<br/>

**Reference-Covered Subset (removing samples where the reference action was absent from the frozen VLM's proposals):**

| Agent Backbone | No-GT Count | None | Text | Qwen-Edit (Img) | GPT-Image-1.5 (Img) | **CUWM (Img)** | **Δ vs. None** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-VL-8B** | 159 | 0.7336 | 0.7725 | 0.7629 | 0.7791 | **0.7889** | **+5.53 pp** |
| **GPT-4.1-mini** | 115 | 0.6600 | 0.6476 | 0.6350 | 0.6340 | **0.6686** | **+0.86 pp** |
| **GPT-4o** | 127 | 0.7288 | 0.7396 | 0.7205 | 0.7218 | **0.7548** | **+2.60 pp** |
| **Gemini-2.0-Flash** | 135 | 0.6519 | 0.6660 | 0.6735 | 0.6654 | **0.6768** | **+2.49 pp** |

**Stage 1 SFT vs. GRPO Downstream Comparison (100 random test samples, 6 independent repetitions, mean ± std):**

| Agent Backbone | Stage 1 Variant | Text | Base Image | **CUWM Image** |
| :--- | :--- | :---: | :---: | :---: |
| **GPT-4.1-mini** | SFT | 0.4483 ± 0.0121 | 0.4250 ± 0.0126 | 0.4283 ± 0.0069 |
| **GPT-4.1-mini** | **SFT + GRPO** | 0.4467 ± 0.0075 | 0.4167 ± 0.0149 | **0.4317 ± 0.0107** |
| **Gemini-2.0-Flash** | SFT | 0.4410 ± 0.0068 | 0.4452 ± 0.0085 | 0.4561 ± 0.0094 |
| **Gemini-2.0-Flash** | **SFT + GRPO** | 0.4433 ± 0.0047 | 0.4584 ± 0.0075 | **0.4700 ± 0.0100** |

</details>

### 2. Visual State Realization & Textual Transition Quality (Paper Tables 2–5)

| Visual Realization Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | TPS (Word) ↑ | TPS (Excel) ↑ | TPS (PPT) ↑ | **TPS (Overall) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Action-Only + Qwen-Edit | 11.09 | 0.49 | 0.48 | 136.14 | 0.314 | 0.269 | 0.339 | 0.307 |
| Base-Text + Qwen-Edit | 12.45 | 0.53 | 0.39 | 32.21 | 0.621 | 0.614 | 0.542 | 0.597 |
| SFT-Text + Qwen-Edit | 12.86 | 0.54 | 0.39 | 34.59 | 0.591 | 0.655 | 0.455 | 0.574 |
| **CUWM (SFT-Text + Finetuned-Visual)** | **14.91** | **0.67** | **0.21** | **20.48** | **0.742** | **0.707** | **0.689** | **0.716** |

| Stage 1 Textual Model | LLM-as-a-Judge ↑ | Action Consistency (GPT-4.1-mini) ↑ | Action Consistency (Gemini-2.0-Flash) ↑ |
| :--- | :---: | :---: | :---: |
| Base (`Qwen2.5-VL-7B-Instruct`) | 0.6027 | 0.4990 | 0.3860 |
| Stage 1 SFT | 0.6834 | 0.5450 | 0.4368 |
| **Stage 1 SFT + GRPO** | **0.6883** | **0.5642** | **0.4732** |

### 3. Stage 2 Visual Adaptation Dynamics (Paper Figs. 3 & 4)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/text_perception_curve.png" alt="Text Perception Score over Epochs" width="100%"/>
      <br/><sub><b>(a) Text Perception Score (TPS ↑, Paper Fig. 3)</b> across Word, Excel, PowerPoint, and Overall over 24 epochs.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/lpips_fid_curve.png" alt="LPIPS and FID over Epochs" width="100%"/>
      <br/><sub><b>(b) Perceptual &amp; Distributional Fidelity (LPIPS ↓, FID ↓, Paper Fig. 4)</b> improving consistently with DiT LoRA adaptation.</sub>
    </td>
  </tr>
</table>

---

<a id="gallery"></a>
## 🖼️ Qualitative Examples

<div align="center">
  <img src="assets/teaser_transitions.png" alt="UI State Transitions Generated by CUWM" width="88%"/>
  <p><sub><b>UI state transitions generated by CUWM across Excel, PowerPoint, and Word (Paper Fig. 1)</b> — including modal dialogs (<i>Encrypt with Password</i>), ribbon dropdown menus (<i>Images</i>), and document viewport changes (<i>Zoom In</i>).</sub></p>
</div>

<details>
<summary><b>🔍 Click to expand: Side-by-Side Comparison of CUWM Predictions vs. Ground Truth (Paper Fig. 5)</b></summary>

<br/>
<div align="center">
  <img src="assets/qualitative_comparison.png" alt="CUWM Predictions vs Ground Truth" width="92%"/>
  <p><sub><b>Qualitative comparison (Paper Fig. 5: Current State | CUWM Prediction | Ground Truth)</b> showing accurate localized text entry, dropdown rendering, and full backstage view transitions.</sub></p>
</div>

</details>

---

<a id="models-and-data"></a>
## 📦 Model Weights & Dataset

> **Release Links Placeholder (`TBD`)**: Links to the trained LoRA checkpoints and curated transition dataset will be filled in here upon public artifact hosting.

### Trained Model Weights (LoRA Adapters)

| Artifact | Base Backbone (Hugging Face) | Role | Download Link |
| :--- | :--- | :--- | :---: |
| **CUWM Stage 1 (SFT)** | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Textual state transition predictor (LoRA SFT) | <!-- TODO: replace link --> *TBD (Coming Soon)* |
| **CUWM Stage 1 (GRPO)** | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Structure-aware GRPO refined textual predictor | <!-- TODO: replace link --> *TBD (Coming Soon)* |
| **CUWM Stage 2 (Visual)** | [`Qwen/Qwen-Image-Edit-2509`](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) | Freeze-VL DiT LoRA visual renderer (`epoch-24`) | <!-- TODO: replace link --> *TBD (Coming Soon)* |

### Datasets

| Artifact | Description | Splits (Word / Excel / PPT) | Download Link |
| :--- | :--- | :---: | :---: |
| **CUWM Transition Dataset** | Curated & filtered Office UI transitions, disjoint by trajectory & document | 2,876 train / 98 val / 339 test | <!-- TODO: replace link --> *TBD (Coming Soon)* |
| **GUI-360 (Source Dataset)** | Upstream desktop interaction trajectories ([arXiv:2511.04307](https://arxiv.org/abs/2511.04307)) | Full Office trajectories | [🤗 `vyokky/GUI-360`](https://huggingface.co/datasets/vyokky/GUI-360) |

---

<a id="quick-start"></a>
## ⚡ Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/microsoft/DKI_LLM.git
cd DKI_LLM/CUWM

# Option A: editable pip install (Python 3.10+)
pip install -e .

# Option B: Conda environment (use -n cuwm since environment.yml defaults to base; use diffsynth.yml for Stage 2)
conda env create -n cuwm -f environment.yml
conda activate cuwm
```

Configure API keys and checkpoint directories:

```bash
cp .env.example .env
# Populate OPENAI_API_KEY (and optional OPENAI_BASE_URL), QWEN_API_KEY / DASHSCOPE_API_KEY, GEMINI_API_KEY, WANDB_API_KEY
```

Download base checkpoints ([`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [`Qwen/Qwen-Image-Edit-2509`](https://huggingface.co/Qwen/Qwen-Image-Edit-2509), and optionally [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) for the open-source agent backbone) along with our trained LoRA adapters (see [Weights & Data](#models-and-data)), then configure path environment variables:
- `MODEL_BASE` (default: `models/Qwen`): base checkpoint directory used by `config/configs.py` and `textual/vl_sft.sh`
- `LORA_DIR` (default: `models/lora`): Stage 2 LoRA checkpoint directory (e.g., `epoch-24.safetensors`) used by `eval/agent_wm_gen.py`
- `DATA_ROOT` (default: `data`): dataset & experiment output root (`SOURCE_DATA_ROOT` overrides the ground-truth source root in eval scripts)

For training, install the upstream framework for the stage you plan to run (details in [train/README.md](train/README.md)):
- **Stage 1 SFT**: [ms-swift](https://github.com/modelscope/ms-swift)
- **Stage 2 Visual SFT**: [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
- **Stage 1 GRPO**: [verl](https://github.com/volcengine/verl)

### 2. Dataset Preparation ([GUI-360](https://huggingface.co/datasets/vyokky/GUI-360))

Transitions are extracted from Microsoft Word, Excel, and PowerPoint trajectories, filtered to valid observable UI changes, and partitioned disjointly by trajectory and document:

| Split | Word | Excel | PowerPoint | **Total** |
| :--- | :---: | :---: | :---: | :---: |
| **Training** | 797 | 997 | 1,082 | **2,876** |
| **Validation** | 40 | 31 | 27 | **98** |
| **Test** | 119 | 96 | 124 | **339** |
| **Total** | 956 | 1,124 | 1,233 | **3,313** |

<details>
<summary><b>📁 Sample Directory Layout &amp; Extraction Scripts</b></summary>

```text
pair_XX/
├── prev.png              # Current UI screenshot
├── next.png              # Ground-truth next UI screenshot
├── prev_annotated.png    # Screenshot with numbered accessibility markers
├── action.json           # Ground-truth structured action
├── action_raw.json       # Raw action record with bounding-box metadata
├── a11y.json             # Accessibility tree metadata
├── request.txt           # User task instruction
└── control_info.json     # UI control labels
```

See [train/data_process/README.md](train/data_process/README.md) for extraction and filtering instructions.

</details>

### 3. Training

```bash
# Stage 1: Textual State Transition Model (LoRA SFT via ms-swift)
# Generates data/train_data_1231_<N>.json; ensure --dataset in textual/vl_sft.sh matches the generated filename
python -m textual.process_ms_swift_data
bash textual/vl_sft.sh

# Stage 2: Visual State Realization Model (Freeze-VL DiT LoRA via DiffSynth-Studio)
# Copy/link train/DiffSynth-Studio/* into a DiffSynth-Studio checkout, then run from that checkout:
export DATA_ROOT=/path/to/cuwm_data
bash examples/qwen_image/model_training/lora/Qwen-Image-Edit-2509-prompt-1226-freezevl.sh

# Stage 1 Optional RL Refinement: Structure-Aware GRPO (via verl)
# Copy train/verl/examples/ui_world_model/ into a verl checkout, update the Parquet/checkpoint paths inside the script, then run:
bash examples/ui_world_model/run_qwen2_5_vl-7b-officewm_judge_len.sh
```

<details>
<summary><b>⚙️ Training Hyperparameters (Paper Table 8)</b></summary>

| Setting | Stage 1 SFT | Stage 2 SFT | Stage 1 GRPO |
| :--- | :--- | :--- | :--- |
| **Base model** | `Qwen2.5-VL-7B-Instruct` | `Qwen-Image-Edit-2509` | `SFT-Qwen2.5-VL` |
| **Adaptation** | LoRA (all-linear) | LoRA (DiT proj / MLP / mod) | LoRA (all-linear, excl. visual) |
| **LoRA rank / alpha** | 32 / 32 | 32 / 32 | 64 / 32 |
| **Precision** | `bfloat16` | `16-mixed` | `bfloat16` |
| **Learning rate / Warmup** | `1e-4` / `0.05` | `1e-4` / `0` | `3e-6` / `0` |
| **Weight decay** | `0` | `0.01` | `0.01` |
| **Batch / Grad accum** | 4 / 4 | 1 / 1 (max 1,048,576 px) | 32 (mini 32, micro 8 / GPU) |
| **RL parameters** | — | — | `K = 5`, KL coef `0.01`, `β = 1` |

</details>

### 4. Evaluation

#### Offline Test-Time Action Search (Paper Table 6 & Appendix Table 9)

`eval/agent_wm_gen.py` resolves `--data_folder` relative to `DATA_ROOT` (default: `data`) and writes outputs under `${DATA_ROOT}/agent_eval_result/<exp_name>/<data_folder>`.
Supported modes (`--mode`): `none`, `text`, `image`, and `text+image`. Supported visual renderers (`--model_key`): `epoch-24` (CUWM finetuned DiT LoRA in `LORA_DIR`), `base` (off-the-shelf `Qwen-Image-Edit-2509`), and `gpt-image-1.5`. Configure the frozen agent backbone via `--action_option_llm_model` / `--action_selection_llm_model` (e.g., `gpt-4o-20240513`, `gpt-4.1-mini`, `gemini-2.0-flash`, `Qwen/Qwen3-VL-8B-Instruct`) and the Stage 1 textual model via `--action_synthesis_llm_model` (plus `--qwen_lora_path` if loading a LoRA adapter).

```bash
# Baseline (No world model)
python -m eval.agent_wm_gen --exp_name baseline --mode none --data_folder new_prompt/test

# Textual world model only (Stage 1)
python -m eval.agent_wm_gen --exp_name text_wm --mode text --data_folder new_prompt/test

# Full CUWM visual prediction (Stage 1 text -> Stage 2 finetuned renderer)
python -m eval.agent_wm_gen --exp_name cuwm_image --mode image --model_key epoch-24 --data_folder new_prompt/test

# Combined (Image + Text)
python -m eval.agent_wm_gen --exp_name cuwm_image_text --mode text+image --model_key epoch-24 --data_folder new_prompt/test
```

#### Metric Computation

```bash
# Step-level agent task performance (Overall Match & per-app Word/Excel/PowerPoint breakdown)
# Note: select the desired result JSONs in `filenames` inside each script's __main__ block
python -m eval.agent_wm_eval \
  --eval_dir "${DATA_ROOT:-data}/agent_eval_result/cuwm_image/new_prompt/test" \
  --source_data_root "${DATA_ROOT:-data}/new_prompt/test"

SOURCE_DATA_ROOT="${DATA_ROOT:-data}/new_prompt/test" \
python -m eval.agent_wm_eval_by_app \
  --eval_dir "${DATA_ROOT:-data}/agent_eval_result/cuwm_image/new_prompt/test"

# Reference-action coverage analysis (configured via DATA_ROOT / NEW_EXP_BASE / OLD_EXP_BASE / GT_FILE)
python -m eval.check_gt_coverage

# Visual fidelity metrics: PSNR, SSIM, LPIPS, FID (configured via DATA_ROOT and `target_methods` in __main__)
python -m eval.eval_image_metrics

# Stage 1 textual quality: GPT-5 LLM-as-a-Judge (reads `output/{model_key}.json` configured in `model_keys`)
python -m eval.textual_wm_eval
```

<details>
<summary><b>🗂️ Click to expand: Full Repository Structure</b></summary>

```text
CUWM/
├── assets/                         # Paper architecture, qualitative examples & metric plots
├── config/                         # Model checkpoint & path configuration
│   └── configs.py
├── eval/                           # World-model & agent-level evaluation pipeline
│   ├── agent_wm_gen.py             # Main test-time action search orchestrator
│   ├── agent_wm_eval.py            # Offline next-action matching accuracy (Overall Match)
│   ├── agent_wm_eval_by_app.py     # Per-application breakdown (Word / Excel / PowerPoint)
│   ├── action_evaluation.py        # Function, Status, Args (±25px / bbox), and Overall Match
│   ├── check_gt_coverage.py        # Reference-action coverage analysis (Appendix Table 9)
│   ├── check_duplicate_actions.py  # Candidate diversity diagnostics
│   ├── textual_wm_eval.py          # Stage 1 LLM-as-a-Judge & textual evaluation
│   ├── eval_image_metrics.py       # Image fidelity metrics (PSNR, SSIM, LPIPS, FID)
│   ├── eval_gen_img.py             # Generated screenshot evaluation utilities
│   ├── gui_wm_data_gen.py          # Transition annotation generation
│   ├── gui_wm_pred_data_gen.py     # Predicted transition generation
│   ├── image_gen.py                # Local Qwen-Image-Edit generation client
│   ├── image_gen-gpt-image.py      # GPT-Image-1.5 baseline generation client
│   └── prompts.py                  # Python prompt definitions for agent evaluation
├── prompts/                        # Verbatim KDD 2027 paper prompt templates (Appendix A.3)
│   ├── action_option_generation.txt
│   ├── action_selection.txt
│   ├── textual_state_transition.txt
│   ├── llm_as_a_judge.txt
│   ├── gui_descriptions.py
│   ├── textual_wm.py
│   └── textual_wm_eval.py
├── textual/                        # Stage 1 textual world model scripts (ms-swift)
│   ├── process_ms_swift_data.py
│   ├── vl_sft.sh
│   └── vl_infer.py
├── infer/                          # Stage 2 visual realization HTTP serving
│   ├── Qwen-Image-Edit-2509-api.py
│   └── start-Qwen-api.sh
├── train/                          # Data processing, DiffSynth-Studio & verl (GRPO) scripts
│   ├── README.md
│   ├── data_process/
│   ├── DiffSynth-Studio/
│   └── verl/examples/ui_world_model/
├── scripts/                        # Data preparation & batch inference helper scripts
├── utils/                          # OpenAI-compatible, Qwen, Gemini & local VLM wrappers
├── .env.example                    # Environment variable template
├── environment.yml                 # Conda environment specification
├── diffsynth.yml                   # DiffSynth-Studio environment specification
└── pyproject.toml                  # Python package configuration
```

</details>

---

<a id="prompts"></a>
## 📝 Prompt Templates (Paper Appendix A.3)

All four verbatim prompt templates from the KDD 2027 paper are released directly under [`prompts/`](prompts/):

| Prompt Template | Role in Pipeline | File |
| :--- | :--- | :--- |
| **Candidate Action Generation** | Frozen agent proposes top-`K` candidate actions | [`prompts/action_option_generation.txt`](prompts/action_option_generation.txt) |
| **World-Model-Guided Action Selection** | Frozen agent evaluates simulated next states and selects `a*` | [`prompts/action_selection.txt`](prompts/action_selection.txt) |
| **Textual State Transition Prediction** | Stage 1 predicts localized, decision-relevant UI changes | [`prompts/textual_state_transition.txt`](prompts/textual_state_transition.txt) |
| **LLM-as-a-Judge Evaluation** | Per-aspect semantic scoring of predicted UI transitions | [`prompts/llm_as_a_judge.txt`](prompts/llm_as_a_judge.txt) |

---

<a id="citation"></a>
## 📚 Citation

If you find CUWM useful in your research, please cite our KDD 2027 paper:

```bibtex
@inproceedings{guan2027cuwm,
  title     = {Computer-Using World Model},
  author    = {Guan, Yiming and Yu, Rui and Zhang, John and Wang, Lu and Zhang, Chaoyun and Li, Liqun and Qiao, Bo and Qin, Si and Huang, He and Yang, Fangkai and Zhao, Pu and Wutschitz, Lukas and Kessler, Samuel and Inan, Huseyin A. and Sim, Robert and Rajmohan, Saravan and Lin, Qingwei and Zhang, Dongmei},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.3871221}
}
```

## 🙏 Acknowledgements

We thank the open-source communities behind [GUI-360](https://arxiv.org/abs/2511.04307), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Qwen-Image](https://github.com/QwenLM/Qwen-Image), [ms-swift](https://github.com/modelscope/ms-swift), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), and [verl](https://github.com/volcengine/verl).

## 📄 License

This project is licensed under the [MIT License](../LICENSE).
