from transformers import CLIPTextModel, CLIPTokenizer, logging
from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor

# suppress partial model loading warning
logging.set_verbosity_error()

import os
import torch
import torch.nn as nn
import torchvision.transforms as T
import argparse
from tqdm import tqdm

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def get_views_cdgs(panorama_height, panorama_width, image_height=64, image_width=64, overlap_width=None):
    panorama_height /= 8
    panorama_width /= 8

    if overlap_width is None:
        overlap_width = image_width // 2

    assert panorama_height == image_height

    views = [(0, int(panorama_height), 0, int(image_width))]
    covered_width = image_width
    while covered_width < panorama_width:
        w_start = int(covered_width) - overlap_width
        w_end = int(w_start + image_width)
        views.append((0, int(panorama_height), w_start, w_end))
        covered_width += image_width - overlap_width

    negative_views = []
    for v1, v2 in zip(views[:-1], views[1:]):
        h_start1, h_end1, w_start1, w_end1 = v1
        h_start2, h_end2, w_start2, w_end2 = v2
        negative_views.append((0, int(panorama_height), w_start2, w_end1))

    return views, covered_width

class CDGS(nn.Module):
    def __init__(self, device, sd_version='2.1', hf_key=None, num_resampling_steps=1):
        super().__init__()

        self.device = device
        self.sd_version = sd_version
        self.num_resampling_steps = num_resampling_steps

        print(f'[INFO] loading stable diffusion...')
        if hf_key is not None:
            print(f'[INFO] using hugging face custom model key: {hf_key}')
            model_key = hf_key
        elif self.sd_version == '2.0':
            model_key = "Manojb/stable-diffusion-2-base"
        else:
            raise ValueError(f'Stable-diffusion version {self.sd_version} not supported.')

        # Create model
        self.vae = AutoencoderKL.from_pretrained(model_key, subfolder="vae").to(self.device)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_key, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_key, subfolder="text_encoder").to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(model_key, subfolder="unet").to(self.device)

        self.scheduler = DDIMScheduler.from_pretrained(model_key, subfolder="scheduler")

        print(f'[INFO] loaded stable diffusion!')

    @torch.no_grad()
    def get_text_embeds(self, prompt, negative_prompt):
        # prompt, negative_prompt: [str]

        # Tokenize text and get embeddings
        text_input = self.tokenizer(prompt, padding='max_length', max_length=self.tokenizer.model_max_length,
                                    truncation=True, return_tensors='pt')
        text_embeddings = self.text_encoder(text_input.input_ids.to(self.device))[0]

        # Do the same for unconditional embeddings
        uncond_input = self.tokenizer(negative_prompt, padding='max_length', max_length=self.tokenizer.model_max_length,
                                      return_tensors='pt')

        uncond_embeddings = self.text_encoder(uncond_input.input_ids.to(self.device))[0]

        # Cat for final embeddings
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])
        return text_embeddings
    
    def undo_step(self, latents, pred_x0, eps_t, timestep, generator=None):
        n = self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps

        for i in range(n):
            beta = self.scheduler.betas[timestep + i]
            if latents.device.type == "mps":
                # randn does not work reproducibly on mps
                noise = randn_tensor(latents.shape, dtype=latents.dtype, generator=generator)
                noise = noise.to(latents.device)
            else:
                noise = randn_tensor(latents.shape, generator=generator, device=latents.device, dtype=latents.dtype)

            # 10. Algorithm 1 Line 10 https://huggingface.co/papers/2201.09865
            latents = (1 - beta) ** 0.5 * latents + beta**0.5 * noise

        return latents

    @torch.no_grad()
    def decode_latents(self, latents):
        latents = 1 / 0.18215 * latents
        imgs = self.vae.decode(latents).sample
        imgs = (imgs / 2 + 0.5).clamp(0, 1)
        return imgs

    @torch.no_grad()
    def text2panorama(self, prompts, negative_prompts='', height=512, width=2048, num_inference_steps=50,
                      guidance_scale=7.5):

        if isinstance(prompts, str):
            prompts = [prompts]

        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts]

        # Prompts -> text embeds
        text_embeds = self.get_text_embeds(prompts, negative_prompts)  # [2, 77, 768]

        # Define panorama grid and get views
        views, covered_width = get_views_cdgs(height, width)
        latent = torch.randn((1, self.unet.in_channels, height // 8, covered_width), device=self.device)
        count = torch.zeros_like(latent)
        value = torch.zeros_like(latent)

        self.scheduler.set_timesteps(num_inference_steps)

        with torch.autocast('cuda'):
            for i, t in enumerate(tqdm(self.scheduler.timesteps)):
                count.zero_()
                value.zero_()

                for h_start, h_end, w_start, w_end in views:
                    # TODO we can support batches, and pass multiple views at once to the unet
                    latent_view = latent[:, :, h_start:h_end, w_start:w_end]

                    # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
                    latent_model_input = torch.cat([latent_view] * 2)

                    # predict the noise residual
                    noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeds)['sample']

                    # perform guidance
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                    # compute the denoising step with the reference model
                    latents_view_denoised = self.scheduler.step(noise_pred, t, latent_view)['prev_sample']
                    value[:, :, h_start:h_end, w_start:w_end] += latents_view_denoised
                    count[:, :, h_start:h_end, w_start:w_end] += 1

                latent = torch.where(count > 0, value / count, value)

        # Img latents -> imgs
        imgs = self.decode_latents(latent)  # [1, 3, 512, 512]
        img = [T.ToPILImage()(imgs[0].cpu())]
        return img
    
    @torch.no_grad()
    def text2panorama_noise(self, prompts, negative_prompts='', height=512, width=2048, num_inference_steps=50,
                      guidance_scale=7.5):

        if isinstance(prompts, str):
            prompts = [prompts]

        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts]

        # Prompts -> text embeds
        text_embeds = self.get_text_embeds(prompts, negative_prompts)  # [2, 77, 768]

        # Define panorama grid and get views
        views, covered_width = get_views_cdgs(height, width)
        latent = torch.randn((1, self.unet.in_channels, height // 8, covered_width), device=self.device)
        count = torch.zeros_like(latent)
        value = torch.zeros_like(latent)

        self.scheduler.set_timesteps(num_inference_steps)

        with torch.autocast('cuda'):
            for i, t in enumerate(tqdm(self.scheduler.timesteps)):
                count.zero_()
                value.zero_()

                for h_start, h_end, w_start, w_end in views:
                    # TODO we can support batches, and pass multiple views at once to the unet
                    latent_view = latent[:, :, h_start:h_end, w_start:w_end]

                    # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
                    latent_model_input = torch.cat([latent_view] * 2)

                    # predict the noise residual
                    noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeds)['sample']

                    # perform guidance
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                    # compute the denoising step with the reference model
                    value[:, :, h_start:h_end, w_start:w_end] += noise_pred
                    count[:, :, h_start:h_end, w_start:w_end] += 1

                noise_combined = torch.where(count > 0, value / count, value)
                latent = self.scheduler.step(noise_combined, t, latent)['prev_sample']

        # Img latents -> imgs
        imgs = self.decode_latents(latent)  # [1, 3, 512, 512]
        img = [T.ToPILImage()(imgs[0].cpu())]
        return img
    
    @torch.no_grad()
    def text2panorama_noise_resample(self, prompts, negative_prompts='', height=512, width=2048, num_inference_steps=50,
                      guidance_scale=7.5, num_samples_per_prompt=1):

        if isinstance(prompts, str):
            prompts = [prompts]

        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts]

        # Prompts -> text embeds
        text_embeds = self.get_text_embeds(prompts, negative_prompts)  # [2, 77, 768]

        # Define panorama grid and get views
        views, covered_width = get_views_cdgs(height, width)
        latent = torch.randn((num_samples_per_prompt, self.unet.in_channels, height // 8, covered_width), device=self.device)
        count = torch.zeros_like(latent)
        value = torch.zeros_like(latent)

        self.scheduler.set_timesteps(num_inference_steps)

        with torch.autocast('cuda'):
            for i, t in enumerate(tqdm(self.scheduler.timesteps)):
                U = int(min(max((float(i) / float(len(self.scheduler.timesteps))) * self.num_resampling_steps, 5), self.num_resampling_steps))
                for u in tqdm(range(U), leave=False):
                    count.zero_()
                    value.zero_()

                    for h_start, h_end, w_start, w_end in views:
                        # TODO we can support batches, and pass multiple views at once to the unet
                        latent_view = latent[:, :, h_start:h_end, w_start:w_end]

                        # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
                        latent_model_input = torch.cat([latent_view] * 2)

                        # predict the noise residual
                        noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeds)['sample']

                        # perform guidance
                        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                        # compute the denoising step with the reference model
                        value[:, :, h_start:h_end, w_start:w_end] += noise_pred
                        count[:, :, h_start:h_end, w_start:w_end] += 1

                    noise_combined = torch.where(count > 0, value / count, value)
                    latent = self.scheduler.step(noise_combined, t, latent)

                    if u < U-1 and i < len(self.scheduler.timesteps)-1 and i > 0:
                        pred_x0 = latent['pred_original_sample']
                        latent = latent['prev_sample']
                        latent = self.undo_step(latent, pred_x0, noise_combined, t)
                    else:
                        latent = latent['prev_sample']

        # Img latents -> imgs
        imgs = self.decode_latents(latent)  # [1, 3, 512, 512]
        img = [T.ToPILImage()(imgs[0].cpu())]
        return img

    @torch.no_grad()
    def text2panorama_noise_resample_pruning(self, prompts, negative_prompts='', height=512, width=2048, num_inference_steps=50,
                      guidance_scale=7.5, num_samples_per_prompt=10, top_K=0.2):

        if isinstance(prompts, str):
            prompts = [prompts]

        if isinstance(negative_prompts, str):
            negative_prompts = [negative_prompts]

        # Prompts -> text embeds
        text_embeds = self.get_text_embeds(prompts, negative_prompts)  # [2, 77, 768]

        # Define panorama grid and get views
        views, covered_width = get_views_cdgs(height, width)
        latent = torch.randn((num_samples_per_prompt, self.unet.in_channels, height // 8, covered_width), device=self.device)
        count = torch.zeros_like(latent)
        value = torch.zeros_like(latent)

        self.scheduler.set_timesteps(num_inference_steps)

        with torch.autocast('cuda'):
            num_timesteps = len(self.scheduler.timesteps)
            for i, t in enumerate(tqdm(self.scheduler.timesteps)):
                U = int(min(max((float(i) / float(len(self.scheduler.timesteps))) * self.num_resampling_steps, 5), self.num_resampling_steps))
                for u in tqdm(range(U), leave=False):
                    count.zero_()
                    value.zero_()

                    all_latents = []

                    for h_start, h_end, w_start, w_end in views:
                        # TODO we can support batches, and pass multiple views at once to the unet
                        latent_view = latent[:, :, h_start:h_end, w_start:w_end]
                        all_latents.append(latent_view)

                    latent_view = torch.stack(all_latents, dim=0) # [N, B, C, H, W]
                    N, B = latent_view.shape[0], latent_view.shape[1]
                    latent_view_batched = latent_view.view(-1, latent_view.shape[-3], latent_view.shape[-2], latent_view.shape[-1]) # [N*B, C, H, W]

                    positive_text_embeds, negative_text_embeds = text_embeds.chunk(2)
                    positive_text_embeds = positive_text_embeds.repeat(N*B, 1, 1)
                    negative_text_embeds = negative_text_embeds.repeat(N*B, 1, 1)
                    text_embeds_batched = torch.cat([positive_text_embeds, negative_text_embeds], dim=0) # [2*N*B, 77, 768]

                    # expand the latents if we are doing classifier-free guidance to avoid doing two forward passes.
                    latent_model_input = torch.cat([latent_view_batched] * 2, dim=0)

                    noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeds_batched)['sample']

                    # perform guidance
                    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                    noise_pred_batched = noise_pred.view(N, B, noise_pred.shape[-3], noise_pred.shape[-2], noise_pred.shape[-1]) # [N, B, C, H, W]

                    for idx, (h_start, h_end, w_start, w_end) in enumerate(views):
                        noise_pred_batched_view = noise_pred_batched[idx] # [B, C,
                        # compute the denoising step with the reference model
                        value[:, :, h_start:h_end, w_start:w_end] += noise_pred_batched_view
                        count[:, :, h_start:h_end, w_start:w_end] += 1

                    noise_combined = torch.where(count > 0, value / count, value)
                    latent = self.scheduler.step(noise_combined, t, latent)

                    if u < U-1 and i < len(self.scheduler.timesteps)-1 and i > 0:
                        pred_x0 = latent['pred_original_sample']
                        latent = latent['prev_sample']
                        latent = self.undo_step(latent, pred_x0, noise_combined, t)
                    elif u == U-1 and \
                        (i < 0.4*num_timesteps and i > 0.1*num_timesteps):
                        pred_x0 = latent['pred_original_sample']
                        latent = latent['prev_sample']
                        latent = self.inversion_pruning(
                            pred_x0,
                            latent,
                            text_embeds_batched,
                            views,
                            guidance_scale,
                            top_K
                        )
                    else:
                        latent = latent['prev_sample']

                    print(f'Latent shape: {latent.shape}')


        img = [T.ToPILImage()(
            self.decode_latents(latent[idx:idx+1])[0].cpu()
        ) for idx in range(int(num_samples_per_prompt))]
        return img

    def inversion_pruning(self, pred_x0, latents, text_embeds, views, guidance_scale, top_K):
        # Implement the inversion pruning logic here
        num_models = len(views)
        B = pred_x0.shape[0]
        all_timesteps = self.scheduler.timesteps.flip(dims=(0,))
        num_inference_steps = len(all_timesteps)

        batched_x0s = []
        for h_start, h_end, w_start, w_end in views:
            batched_x0s.append(pred_x0[:, :, h_start:h_end, w_start:w_end])

        batched_x0s = torch.stack(batched_x0s, dim=0)  # [num_models, N, C, H, W]
        batched_x0s = batched_x0s.view(num_models * B, -1, batched_x0s.shape[-2], batched_x0s.shape[-1])

        inversion_latents = batched_x0s.clone()
        all_noise_prediction = []

        for idx, i in tqdm(enumerate(all_timesteps[:-num_inference_steps//2+1]), leave=False, total=num_inference_steps-1):
            t = i
            t_next = all_timesteps[idx + 1]
            alpha_t = self.scheduler.alphas_cumprod[t]
            alpha_t_next = self.scheduler.alphas_cumprod[t_next]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_alpha_t_next = torch.sqrt(alpha_t_next)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            sqrt_one_minus_alpha_t_next = torch.sqrt(1 - alpha_t_next)

            with torch.no_grad():
                latent_model_input = torch.cat([inversion_latents] * 2)
                noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=text_embeds)['sample']
                noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
                noise_pred_combined = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

                x0_pred = (inversion_latents - sqrt_one_minus_alpha_t * noise_pred_combined) / sqrt_alpha_t
                x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
                noise_pred_combined = (inversion_latents - sqrt_alpha_t * x0_pred) / sqrt_one_minus_alpha_t
                inversion_latents = sqrt_alpha_t_next * x0_pred + sqrt_one_minus_alpha_t_next * noise_pred_combined
                all_noise_prediction.append(noise_pred_combined)

        all_intermediate_noise_preds = torch.stack(all_noise_prediction, dim=1) # [num_models*B, T, C, H, W]
        derivative = torch.diff(all_intermediate_noise_preds, dim=1)

        all_scores = torch.norm(derivative.reshape(num_models*B, -1), dim=1).reshape(num_models, B)
        final_scores = all_scores.mean(dim=0) # (B,)

        num_selected_samples = max(int(top_K * B), 1)
        topk_indices = torch.topk(final_scores, k = num_selected_samples, largest=False)[1]

        arranged_batch = latents.clone()
        arranged_batch = arranged_batch[topk_indices]

        while arranged_batch.shape[0] < B:
            arranged_batch = torch.cat([arranged_batch, arranged_batch], dim=0)

        arranged_batch = arranged_batch[:B]

        return arranged_batch

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', type=str, default='last supper with cute corgis')
    parser.add_argument('--negative', type=str, default='a jittery unclear photo with random artifacts')
    parser.add_argument('--sd_version', type=str, default='2.0', choices=['1.5', '2.0'],
                        help="stable diffusion version")
    parser.add_argument('--H', type=int, default=512)
    parser.add_argument('--Wr', type=int, default=9)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--outfile', type=str, default='results_code_release')
    parser.add_argument('--num_resamples', type=int, default=10)
    parser.add_argument('--mode', type=str, default='pruning', choices=['base', 'noise', 'resample', 'pruning'],
                        help='inference mode')
 
    opt = parser.parse_args()

    seed_everything(opt.seed)

    device = torch.device('cuda')

    sd = CDGS(device, opt.sd_version, num_resampling_steps=opt.num_resamples)

    inference_fn = sd.text2panorama
    if opt.mode == "noise":
        inference_fn = sd.text2panorama_noise
    elif opt.mode == "resample":
        inference_fn = sd.text2panorama_noise_resample
    elif opt.mode == "pruning":
        inference_fn = sd.text2panorama_noise_resample_pruning

    imgs = inference_fn(opt.prompt, opt.negative, opt.H, opt.H * opt.Wr, opt.steps)

    opt.outfile += f'/{opt.prompt}/pruning_{opt.mode == "pruning"}/noise_{opt.mode == "noise"}/resample_{opt.mode == "resample"}/U-{opt.num_resamples}/{opt.sd_version}/{opt.H}/{opt.Wr}/s{opt.steps}/seed{opt.seed}'
    os.makedirs(opt.outfile, exist_ok=True)
    # save image
    for idx, img in enumerate(imgs):
        image_path = opt.outfile + f'/{idx}.png'
        print(f'saving to {image_path}')
        img.save(image_path)
