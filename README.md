# MSSR: Minimal Sufficient Spatial Reasoner

Official implementation of **Pursuing Minimal Sufficiency in Spatial Reasoning**, ICLR 2026.

Yejie Guo, Yunzhong Hou, Wufei Ma, Meng Tang, Ming-Hsuan Yang

[Paper](https://arxiv.org/abs/2510.16688) · [Project Page](https://gyj155.github.io/mssr/) · [BibTeX](CITATION.bib)

MSSR is a zero-shot, training-free dual-agent framework for **multi-view 3D spatial reasoning**. It combines expert perception tools with iterative evidence pruning, helping a vision-language model answer spatial questions from a compact, sufficient set of 3D information.

## Model deprecation

The original models (`gpt-4o`, `gemini-2.5-pro`, and `gemini-2.5-flash`) are deprecated, so MSSR now uses `gpt-6-luna` by default. [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations/) · [Gemini deprecations](https://ai.google.dev/gemini-api/docs/deprecations)

## How MSSR works

Given multiple images of the same scene and a natural-language question, MSSR builds a **Minimal Sufficient Set (MSS)** of spatial evidence before answering.

1. **Perceive:** a Perception Agent writes Python to call expert vision modules, including VGGT for reconstruction, GroundingDINO and SAM2 for object localization, and geometric computation tools. The current perception prompt exposes tools as Python function signatures, following the [smolagents CodeAgent design](https://github.com/huggingface/smolagents/blob/main/src/smolagents/prompts/code_agent.yaml).
2. **Ground directions:** Situated Orientation Grounding (SOG) uses visual prompts and coarse-to-fine candidate selection to map language-conditioned directions to 3D vectors.
3. **Curate:** a Reasoning Agent removes evidence irrelevant to its question-specific plan and requests missing information from the Perception Agent.
4. **Answer:** the final reasoner receives only the question and the evidence retained by the Reasoning Agent.

![MSSR architecture: perception gathers spatial evidence and reasoning prunes it or requests missing information.](assets/overview.jpg)
![Worked MSSR example showing evidence selection and a targeted request before the final decision.](assets/method2.jpg)

## Results

### GPT-4o

Paper results from [Table 2](https://arxiv.org/html/2510.16688v2#S4.T2).

| Method | MMSI-Bench accuracy | MSR accuracy |
| --- | ---: | ---: |
| GPT-4o baseline | 30.3% | 30.8% |
| MSSR with GPT-4o | **49.5%** | **50.0%** |
| Absolute improvement | +19.2 points | +19.2 points |

### GPT-6 Luna

Evaluated on all 1,000 MMSI-Bench questions, including 198 multi-hop spatial reasoning (MSR) questions. Both configurations used the API default for reasoning effort ([documented as `medium`](https://developers.openai.com/api/docs/models/gpt-6-luna)).

| Method | MMSI-Bench accuracy | MSR accuracy |
| --- | ---: | ---: |
| GPT-6 Luna baseline | 42.5% | 44.9% |
| MSSR with GPT-6 Luna | **58.2%** | **56.1%** |
| Absolute improvement | +15.7 points | +11.1 points |

## Setup

### 1. Environment

```bash
conda create -n mssr python=3.10
conda activate mssr
pip install -r requirements.txt
```

### 2. Install Sub-modules

```bash
mkdir -p src/models
git clone https://github.com/IDEA-Research/GroundingDINO.git src/models/GroundingDINO
git clone https://github.com/facebookresearch/sam2.git src/models/sam2
pip install --no-build-isolation -e src/models/GroundingDINO
pip install -e src/models/sam2
```

### 3. Download Model Weights

```bash
bash scripts/download_weights.sh
```

### 4. API Key

We use LLM APIs for code generation and reasoning. Set one of the following environment variables based on your provider:

```bash
# OpenAI (default)
export OPENAI_API_KEY="your-openai-api-key"

# Google Gemini (when using a legacy Gemini model)
export GOOGLE_API_KEY="your-google-api-key"

# Option 3: Custom OpenAI-compatible endpoint
export API_BASE_URL="https://your-endpoint.com/v1"
export API_KEY="your-api-key"
```

### 5. Prepare Datasets

```bash
python scripts/prepare_datasets.py --dataset all
```

This downloads raw data from HuggingFace ([MMSI-Bench](https://huggingface.co/datasets/RunsenXu/MMSI-Bench), [ViewSpatial-Bench](https://huggingface.co/datasets/lidingm/ViewSpatial-Bench)), extracts images, and generates the annotation JSON files.

## Usage

All commands should be run from the **project root** directory.

The perception agent receives the scene images by default, including on follow-up rounds. Use `--prompt-mode text` for text-only perception prompts. The three model flags are independent. `--model-name` selects the agents and image inspection, `--sog-model` selects orientation grounding, and `--find-obj-model` (alias `--vqa-model`) selects object search and candidate verification.

### Interactive Mode

Process individual questions interactively:

```bash
python src/runner_2agents.py \
    --annotations-json dataset/MMSI-Bench/mmsi_bench.json \
    --image-pth dataset/MMSI-Bench
```

### Batch Evaluation

Evaluate on the full dataset:

```bash
# Quick test with 10% subset
CUDA_VISIBLE_DEVICES=0 python src/batch_2agent_runner.py \
    --subset-ratio 0.1

# Full MMSI-Bench evaluation with a three-round budget
CUDA_VISIBLE_DEVICES=0 python src/batch_2agent_runner.py \
    --prompt-mode with-image --max-iterations 3 \
    --model-name gpt-6-luna --sog-model gpt-6-luna --find-obj-model gpt-6-luna \
    --annotations-json dataset/MMSI-Bench/mmsi_bench.json \
    --image-pth dataset/MMSI-Bench

# ViewSpatial-Bench evaluation with up to eight views in capture order
python scripts/prepare_datasets.py --dataset vsbench --max-views 8
CUDA_VISIBLE_DEVICES=0 python src/batch_2agent_runner.py \
    --max-iterations 2 \
    --annotations-json dataset/ViewSpatial-Bench/ViewSpatial-Bench_processed_8views.json \
    --image-pth dataset/ViewSpatial-Bench
```

### Use multiple gpus (one process per gpu)

```bash
python src/distributed_batch_runner.py \
    --prompt-mode with-image --max-iterations 3 \
    --model-name gpt-6-luna --sog-model gpt-6-luna --find-obj-model gpt-6-luna \
    --gpu-ids "0,1,2,3" \
    --annotations-json dataset/MMSI-Bench/mmsi_bench.json \
    --image-pth dataset/MMSI-Bench
```

## Visualization

A Flask-based web tool is provided for inspecting results:

```bash
python dual_agent_viewer.py
```

Then open `http://localhost:5000` in your browser. You can also specify a custom results directory:

```bash
DUAL_AGENT_RESULTS_PATH=/path/to/results python dual_agent_viewer.py
```

The viewer allows browsing:
- PA-generated code and execution traces per iteration
- RA reasoning, information curation, and decision logs
- MSS evolution across iterations
- Per-question correctness and statistics

## Acknowledgements
We would like to thank the following works for their contributions to the community and our codebase:
* [VADAR](https://github.com/damianomarsili/VADAR)
* [VGGT](https://github.com/facebookresearch/vggt)
* [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
* [SAM2](https://github.com/facebookresearch/sam2)
* [smolagents](https://github.com/huggingface/smolagents)

## Citation

```bibtex
@inproceedings{guo2026pursuing,
 author = {Guo, Yejie and Hou, Yunzhong and Ma, Wufei and Tang, Meng and Yang, Ming-Hsuan},
 booktitle = {International Conference on Learning Representations},
 pages = {121192--121222},
 title = {Pursuing Minimal Sufficiency in Spatial Reasoning},
 url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/c4ff64d68ba491b9048f00d25690d363-Paper-Conference.pdf},
 volume = {2026},
 year = {2026}
}
```
