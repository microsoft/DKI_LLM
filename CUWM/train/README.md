# Training Frameworks and CUWM Custom Scripts

CUWM uses three upstream open-source frameworks for its staged training pipeline. Rather than vendoring full third-party codebases, this directory retains only the CUWM-specific data processing scripts, training configs, and GRPO reward functions.

## Upstream Dependencies

1. **Stage 1 SFT (Textual State Transition — Qwen2.5-VL-7B-Instruct)**:
   - Upstream: [modelscope/ms-swift](https://github.com/modelscope/ms-swift)
   - CUWM scripts: `../textual/process_ms_swift_data.py` and `../textual/vl_sft.sh`

2. **Stage 2 SFT (Visual State Realization — Qwen-Image-Edit-2509)**:
   - Upstream: [modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
   - CUWM scripts: `DiffSynth-Studio/process_data.py`, `DiffSynth-Studio/README_TRAIN.md`, and `DiffSynth-Studio/examples/qwen_image/model_training/lora/Qwen-Image-Edit-2509-prompt-1226-freezevl.sh`

3. **Stage 1 RL Refinement (Structure-Aware GRPO — Qwen2.5-VL-7B)**:
   - Upstream: [volcengine/verl](https://github.com/volcengine/verl)
   - CUWM scripts & rewards: `verl/examples/ui_world_model/` (see `run_qwen2_5_vl-7b-officewm_judge_len.sh` and `reward_ui_world_model_judge_len.py`)

4. **GUI-360 Data Processing**:
   - CUWM scripts: `data_process/action_extract.py`, `data_process/pair_data_sample.py`, and `data_process/README.md`
