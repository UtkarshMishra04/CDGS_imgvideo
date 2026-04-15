"""Run CDGS pruning mode for all prompt categories, distributed across 8 GPUs."""

import os
import sys
import torch
import torch.multiprocessing as mp
import traceback

sys.path.insert(0, os.path.dirname(__file__))
from cdgs_imagegen import CDGS, seed_everything

PROMPTS = [
    "A beautiful landscape with mountains and a river",
    "A photo of the dolomites with red lava flowing through the valley",
    "A photo of a city skyline at night",
    "A photo of lush forest with a babbling brook",
    "A photo of a forest with a misty fog",
    "A photo of mountain range at twilight",
    "Cartoon panorama of spring summer beautiful nature",
    "A photo of a snowy mountain peak with skiers",
    "Natural landscape in anime style illustration",
    "An illustration of a beach in La La Land style",
    "Skyline of a futuristic city with flying cars",
    "A photo of a rock concert",
    "Silhouette wallpaper of a dreamy scene with shooting stars",
    "A beach with palm trees",
    "A photo of a grassland with animals",
    "A cinematic view of a castle in the sunset",
    "A film photo of a beachside street under the sunset",
    "A photo of a beautiful ocean with coral reef",
    "A photo of a lake under the northern lights",
    "last supper with cute corgis",
]

NEGATIVE = "a jittery unclear photo with random artifacts"
SEED = 42
HEIGHT = 512
WR = 9
STEPS = 50
NUM_RESAMPLES = 10
SD_VERSION = "2.0"
OUTDIR = "/data/cdgs_imagegen_results"
NUM_GPUS = 8


def worker(gpu_id, prompts_for_gpu):
    """Each worker loads the model on its assigned GPU and processes its prompts."""
    try:
        device = torch.device(f"cuda:{gpu_id}")
        print(f"[GPU {gpu_id}] Loading model (fp16)...")
        sd = CDGS(device, SD_VERSION, num_resampling_steps=NUM_RESAMPLES)
        sd = sd.half()
        inference_fn = sd.text2panorama_noise_resample_pruning

        for idx_p, prompt in enumerate(prompts_for_gpu):
            print(f"[GPU {gpu_id}] [{idx_p+1}/{len(prompts_for_gpu)}] Generating: {prompt}")
            seed_everything(SEED)

            imgs = inference_fn(prompt, NEGATIVE, HEIGHT, HEIGHT * WR, STEPS)

            outpath = (
                f"{OUTDIR}/{prompt}/pruning_True/noise_False/resample_False"
                f"/U-{NUM_RESAMPLES}/{SD_VERSION}/{HEIGHT}/{WR}/s{STEPS}/seed{SEED}"
            )
            os.makedirs(outpath, exist_ok=True)

            for i, img in enumerate(imgs):
                image_path = f"{outpath}/{i}.png"
                print(f"  [GPU {gpu_id}] saving to {image_path}")
                img.save(image_path)

        print(f"[GPU {gpu_id}] Done with all prompts.")
    except Exception:
        print(f"[GPU {gpu_id}] ERROR:")
        traceback.print_exc()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    # Distribute prompts round-robin across GPUs
    gpu_prompts = [[] for _ in range(NUM_GPUS)]
    for i, prompt in enumerate(PROMPTS):
        gpu_prompts[i % NUM_GPUS].append(prompt)

    print(f"Distributing {len(PROMPTS)} prompts across {NUM_GPUS} GPUs:")
    for g in range(NUM_GPUS):
        print(f"  GPU {g}: {len(gpu_prompts[g])} prompts — {gpu_prompts[g]}")

    processes = []
    for gpu_id in range(NUM_GPUS):
        if not gpu_prompts[gpu_id]:
            continue
        p = mp.Process(target=worker, args=(gpu_id, gpu_prompts[gpu_id]))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print(f"\n[DONE] All {len(PROMPTS)} prompts generated. Results in {OUTDIR}")
