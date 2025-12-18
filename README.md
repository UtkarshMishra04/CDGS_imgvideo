# Compositional Diffusion with Guided search for Long-Horizon Planning

[[Project page]](https://cdgsearch.github.io/)
[[Paper]](https://cdgsearch.github.io/materials/CDGS_anonymous.pdf)
[[ArXiv]](https://cdgsearch.github.io/)


[Utkarsh A. Mishra](https://umishra.me/),
[David He](),
[Yongxin Chen](https://yongxin.ae.gatech.edu/),
[Danfei Xu](https://faculty.cc.gatech.edu/~danfei/)

Georgia Tech

This is the official implementation for "*Compositional Diffusion with Guided search for Long-Horizon Planning*" for **Image and Video Generation** related experiments.

**Compositional Diffusion with Guided search for Long-Horizon Planning**
We present a toy domain illustration here: [https://github.com/UtkarshMishra04/CDGS_toydomain](https://github.com/UtkarshMishra04/CDGS_toydomain)

---

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
  - [Image Generation](#image-generation)
  - [Video Generation](#video-generation)
- [Method Description](#method-description)
- [Citation](#citation)

---

## Overview

This repository contains the implementation of **CDGS (Compositional Diffusion with Guided Search)** for long-horizon panorama and video generation tasks. CDGS composes shorter plans using guided search to ensure coherent global plans via composition across multiple diffusion models.

The repository includes two main components:
- **Image Generation** (`imagegen/`): Generates wide panoramic images using Stable Diffusion
- **Video Generation** (`videogen/`): Generates long-duration videos using CogVideoX models

---

## Installation

### Environment Setup

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver.

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a new virtual environment with Python 3.10
uv venv --python 3.10
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### Installing Dependencies

```bash
# Using uv (recommended)
uv pip install -r requirements.txt
```

Required packages:
- `torch` - PyTorch deep learning framework
- `torchvision` - Vision utilities for PyTorch
- `diffusers` - Hugging Face diffusion models library
- `transformers` - Hugging Face transformers library
- `tqdm` - Progress bar utilities


**Note**: The image and video generation module requires the StableDiffusion and CogVideoX models from Hugging Face. Make sure you have sufficient disk space for model downloads.

---

## Project Structure

```
CDGS_code_release/
├── README.md                 # This file
├── imagegen/                 # Image generation module
│   ├── cdgs_imagegen.py     # Main script for panoramic image generation
│   └── commands.sh          # Example commands and prompts
|
└── videogen/                 # Video generation module
    ├── cdgs_videogen.py     # Main script for long-horizon video generation
    └── prompts.json         # Collection of example prompts
```

---

## Usage

### Image Generation

The image generation module (`cdgs_imagegen.py`) uses Stable Diffusion to generate wide panoramic images by composing multiple overlapping views.

#### Basic Usage
```bash
cd imagegen/

python cdgs_imagegen.py \
    --prompt "A beautiful landscape with mountains and a river" \
    --mode "pruning" \
    --num_resamples 10 \
    --Wr 9 \
    --seed 42
```

#### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--prompt` | str | "last supper with cute corgis" | Text prompt for image generation |
| `--negative` | str | "a jittery unclear photo..." | Negative prompt to avoid unwanted features |
| `--sd_version` | str | "2.0" | Stable Diffusion version (1.5 or 2.0) |
| `--H` | int | 512 | Image height in pixels |
| `--Wr` | int | 9 | Width ratio (multiplier for panorama width) |
| `--seed` | int | 0 | Random seed for reproducibility |
| `--steps` | int | 50 | Number of denoising steps |
| `--outfile` | str | "results_code_release" | Output directory for results |
| `--num_resamples` | int | 10 | Number of resampling steps for CDGS |
| `--mode` | str | "pruning" | Generation mode: `noise`, `resample`, or `pruning` |

#### Generation Modes

- **`noise`**: CDGS with noise-based composition
- **`resample`**: CDGS with resampling
- **`pruning`**: CDGS with guided pruning (recommended)

#### Batch Processing
The `commands.sh` file contains examples for batch processing multiple prompts:

```bash
cd imagegen/
bash commands.sh
```
---

### Video Generation

The video generation module (`cdgs_videogen.py`) uses CogVideoX models to generate extended videos by composing multiple temporal segments.

#### Basic Usage
```bash
cd videogen/

python cdgs_videogen.py \
    --prompt_id "panda" \
    --num_resampling_steps 10 \
    --num_models_to_combine 9 \
    --model_id "2b"
```

#### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--prompt_id` | str | "panda" | Prompt key from prompts.json |
| `--num_resampling_steps` | int | 10 | Number of CDGS resampling steps |
| `--min_resampling_steps` | int | 10 | Minimum resampling steps |
| `--overlap_percentage` | float | 0.5 | Overlap between video segments (0.0-1.0) |
| `--num_models_to_combine` | int | 9 | Number of temporal segments to combine |
| `--num_videos_per_prompt` | int | 10 | Number of videos to generate |
| `--num_inference_steps` | int | 53 | Denoising steps per segment |
| `--top_K` | float | 0.4 | Top-K selection threshold for guided search |
| `--model_id` | str | "2b" | CogVideoX model variant: `2b` or `5b` |

#### Available Prompts

The `prompts.json` file contains a curated set of example prompts. You can also specify custom prompts by editing the JSON file.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{mishra2025cdgs,
  title={Compositional Diffusion with Guided Search for Long-Horizon Planning},
  author={Mishra, Utkarsh A. and He, David and Chen, Yongxin and Xu, Danfei},
  journal={arXiv preprint},
  year={2025},
  institution={Georgia Institute of Technology}
}
```

---

## License

This project is released under the Apache 2.0 License (for video generation components based on CogVideoX). Please refer to individual file headers for specific licensing information.

---

## Acknowledgments

- This work builds upon [Stable Diffusion](https://github.com/Stability-AI/stablediffusion) and [CogVideoX](https://github.com/THUDM/CogVideo)
- Thanks to Hugging Face for the [Diffusers](https://github.com/huggingface/diffusers) library

---

## Contact

For questions or issues, please open an issue on GitHub or contact the authors through the project page.
