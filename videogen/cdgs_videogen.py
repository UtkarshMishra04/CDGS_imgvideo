# Copyright 2025 The CogVideoX team, Tsinghua University & ZhipuAI and The HuggingFace Team.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import os
import torch
from transformers import T5EncoderModel, T5Tokenizer

from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.loaders import CogVideoXLoraLoaderMixin
from diffusers.models import AutoencoderKLCogVideoX, CogVideoXTransformer3DModel
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers import CogVideoXDDIMScheduler, CogVideoXDPMScheduler
from diffusers.utils import is_torch_xla_available, logging, replace_example_docstring
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from diffusers.pipelines.cogvideo.pipeline_output import CogVideoXPipelineOutput
from diffusers.utils import export_to_video
from tqdm import tqdm


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


EXAMPLE_DOC_STRING = """
    Examples:
        ```python
        >>> import torch
        >>> from diffusers import CogVideoXPipeline
        >>> from diffusers.utils import export_to_video

        >>> # Models: "THUDM/CogVideoX-2b" or "THUDM/CogVideoX-5b"
        >>> pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-2b", torch_dtype=torch.float16).to("cuda")
        >>> prompt = (
        ...     "A panda, dressed in a small, red jacket and a tiny hat, sits on a wooden stool in a serene bamboo forest. "
        ...     "The panda's fluffy paws strum a miniature acoustic guitar, producing soft, melodic tunes. Nearby, a few other "
        ...     "pandas gather, watching curiously and some clapping in rhythm. Sunlight filters through the tall bamboo, "
        ...     "casting a gentle glow on the scene. The panda's face is expressive, showing concentration and joy as it plays. "
        ...     "The background includes a small, flowing stream and vibrant green foliage, enhancing the peaceful and magical "
        ...     "atmosphere of this unique musical performance."
        ... )
        >>> video = pipe(prompt=prompt, guidance_scale=6, num_inference_steps=50).frames[0]
        >>> export_to_video(video, "output.mp4", fps=8)
        ```
"""


# Similar to diffusers.pipelines.hunyuandit.pipeline_hunyuandit.get_resize_crop_region_for_grid
def get_resize_crop_region_for_grid(src, tgt_width, tgt_height):
    tw = tgt_width
    th = tgt_height
    h, w = src
    r = h / w
    if r > (th / tw):
        resize_height = th
        resize_width = int(round(th / h * w))
    else:
        resize_width = tw
        resize_height = int(round(tw / w * h))

    crop_top = int(round((th - resize_height) / 2.0))
    crop_left = int(round((tw - resize_width) / 2.0))

    return (crop_top, crop_left), (crop_top + resize_height, crop_left + resize_width)


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class CogVideoXPipeline(DiffusionPipeline, CogVideoXLoraLoaderMixin):
    r"""
    Pipeline for text-to-video generation using CogVideoX.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods the
    library implements for all the pipelines (such as downloading or saving, running on a particular device, etc.)

    Args:
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode videos to and from latent representations.
        text_encoder ([`T5EncoderModel`]):
            Frozen text-encoder. CogVideoX uses
            [T5](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5EncoderModel); specifically the
            [t5-v1_1-xxl](https://huggingface.co/PixArt-alpha/PixArt-alpha/tree/main/t5-v1_1-xxl) variant.
        tokenizer (`T5Tokenizer`):
            Tokenizer of class
            [T5Tokenizer](https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Tokenizer).
        transformer ([`CogVideoXTransformer3DModel`]):
            A text conditioned `CogVideoXTransformer3DModel` to denoise the encoded video latents.
        scheduler ([`SchedulerMixin`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded video latents.
    """

    _optional_components = []
    model_cpu_offload_seq = "text_encoder->transformer->vae"

    _callback_tensor_inputs = [
        "latents",
        "prompt_embeds",
        "negative_prompt_embeds",
    ]

    def __init__(
        self,
        tokenizer: T5Tokenizer,
        text_encoder: T5EncoderModel,
        vae: AutoencoderKLCogVideoX,
        transformer: CogVideoXTransformer3DModel,
        scheduler: Union[CogVideoXDDIMScheduler, CogVideoXDPMScheduler],
    ):
        super().__init__()

        self.register_modules(
            tokenizer=tokenizer, text_encoder=text_encoder, vae=vae, transformer=transformer, scheduler=scheduler
        )
        self.vae_scale_factor_spatial = (
            2 ** (len(self.vae.config.block_out_channels) - 1) if getattr(self, "vae", None) else 8
        )
        self.vae_scale_factor_temporal = (
            self.vae.config.temporal_compression_ratio if getattr(self, "vae", None) else 4
        )
        self.vae_scaling_factor_image = self.vae.config.scaling_factor if getattr(self, "vae", None) else 0.7

        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)

    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 226,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompt, padding="longest", return_tensors="pt").input_ids

        if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(untruncated_ids[:, max_sequence_length - 1 : -1])
            logger.warning(
                "The following part of your input was truncated because `max_sequence_length` is set to "
                f" {max_sequence_length} tokens: {removed_text}"
            )

        prompt_embeds = self.text_encoder(text_input_ids.to(device))[0]
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 226,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        r"""
        Encodes the prompt into text encoder hidden states.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            do_classifier_free_guidance (`bool`, *optional*, defaults to `True`):
                Whether to use classifier free guidance or not.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                Number of videos that should be generated per prompt. torch device to place the resulting embeddings on
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            device: (`torch.device`, *optional*):
                torch device
            dtype: (`torch.dtype`, *optional*):
                torch dtype
        """
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    def prepare_latents(
        self, batch_size, num_channels_latents, num_frames, height, width, dtype, device, generator, latents=None
    ):
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        shape = (
            batch_size,
            (num_frames - 1) // self.vae_scale_factor_temporal + 1,
            num_channels_latents,
            height // self.vae_scale_factor_spatial,
            width // self.vae_scale_factor_spatial,
        )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents = latents.permute(0, 2, 1, 3, 4)  # [batch_size, num_channels, num_frames, height, width]
        latents = 1 / self.vae_scaling_factor_image * latents

        # Offload transformer and text_encoder to CPU to free GPU memory for VAE decode
        if hasattr(self, 'transformer') and self.transformer is not None:
            self.transformer.to("cpu")
        if hasattr(self, 'text_encoder') and self.text_encoder is not None:
            self.text_encoder.to("cpu")
        torch.cuda.empty_cache()

        self.vae.enable_tiling()
        frames = self.vae.decode(latents).sample
        return frames

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_extra_step_kwargs
    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://huggingface.co/papers/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    # Copied from diffusers.pipelines.latte.pipeline_latte.LattePipeline.check_inputs
    def check_inputs(
        self,
        prompt,
        height,
        width,
        negative_prompt,
        callback_on_step_end_tensor_inputs,
        prompt_embeds=None,
        negative_prompt_embeds=None,
    ):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )
        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and negative_prompt_embeds is not None:
            if prompt_embeds.shape != negative_prompt_embeds.shape:
                raise ValueError(
                    "`prompt_embeds` and `negative_prompt_embeds` must have the same shape when passed directly, but"
                    f" got: `prompt_embeds` {prompt_embeds.shape} != `negative_prompt_embeds`"
                    f" {negative_prompt_embeds.shape}."
                )

    def fuse_qkv_projections(self) -> None:
        r"""Enables fused QKV projections."""
        self.fusing_transformer = True
        self.transformer.fuse_qkv_projections()

    def unfuse_qkv_projections(self) -> None:
        r"""Disable QKV projection fusion if enabled."""
        if not self.fusing_transformer:
            logger.warning("The Transformer was not initially fused for QKV projections. Doing nothing.")
        else:
            self.transformer.unfuse_qkv_projections()
            self.fusing_transformer = False

    def _prepare_rotary_positional_embeddings(
        self,
        height: int,
        width: int,
        num_frames: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grid_height = height // (self.vae_scale_factor_spatial * self.transformer.config.patch_size)
        grid_width = width // (self.vae_scale_factor_spatial * self.transformer.config.patch_size)

        p = self.transformer.config.patch_size
        p_t = self.transformer.config.patch_size_t

        base_size_width = self.transformer.config.sample_width // p
        base_size_height = self.transformer.config.sample_height // p

        if p_t is None:
            # CogVideoX 1.0
            grid_crops_coords = get_resize_crop_region_for_grid(
                (grid_height, grid_width), base_size_width, base_size_height
            )
            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=self.transformer.config.attention_head_dim,
                crops_coords=grid_crops_coords,
                grid_size=(grid_height, grid_width),
                temporal_size=num_frames,
                device=device,
            )
        else:
            # CogVideoX 1.5
            base_num_frames = (num_frames + p_t - 1) // p_t

            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=self.transformer.config.attention_head_dim,
                crops_coords=None,
                grid_size=(grid_height, grid_width),
                temporal_size=base_num_frames,
                grid_type="slice",
                max_size=(base_size_height, base_size_width),
                device=device,
            )

        return freqs_cos, freqs_sin

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    def undo_step(self, sample, pred_x0, timestep, eta=1.0, generator=None):
        current_t = timestep - self.scheduler.config.num_train_timesteps // self._num_timesteps
        next_t = timestep
        alpha_prod_t = self.scheduler.alphas_cumprod[current_t] if current_t >= 0 else torch.tensor(1.0)
        alpha_prod_t_next = self.scheduler.alphas_cumprod[next_t]
        one_minus_alpha_t = 1 - alpha_prod_t
        one_minus_alpha_next = 1 - alpha_prod_t_next

        # Recover eps from pred_x0
        eps_t = (sample - alpha_prod_t.sqrt() * pred_x0) / (1 - alpha_prod_t).sqrt()

        # Conditional resampling coefficients
        rho = torch.sqrt(alpha_prod_t_next * one_minus_alpha_t) / torch.sqrt(alpha_prod_t * one_minus_alpha_next)
        sigma = torch.sqrt(alpha_prod_t - alpha_prod_t_next) / torch.sqrt(alpha_prod_t * one_minus_alpha_next)

        # Fresh noise scaled by eta
        z = randn_tensor(sample.shape, generator=generator, device=sample.device, dtype=sample.dtype)

        # Resampled noise with eta-controlled fresh noise injection
        scaled_sigma = eta * sigma
        eps_next = (rho * eps_t + scaled_sigma * z) / torch.sqrt(rho**2 + scaled_sigma**2)

        # Construct x_{t+1}
        sample_next = alpha_prod_t_next.sqrt() * pred_x0 + (1 - alpha_prod_t_next).sqrt() * eps_next

        return sample_next

    def model_inference(
        self, 
        view_latents,
        do_classifier_free_guidance,
        t,
        prompt_embeds,
        guidance_scale,
        use_dynamic_cfg,
        num_inference_steps,
        attention_kwargs,
        image_rotary_emb,
        num_batches = 4
    ):

        latent_model_input = torch.cat([view_latents] * 2) if do_classifier_free_guidance else view_latents
        latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timestep = t.expand(latent_model_input.shape[0])

        noise_pred_batched = []
        # Due to memory constraints, we run the model in mini-batches
        batch_size = latent_model_input.shape[0]
        num_batches = max(num_batches, (batch_size + 5) // 6)  # max 6 per mini-batch
        mini_batch_size = batch_size // num_batches
        for i in range(num_batches):
            # predict noise model_output
            with self.transformer.cache_context("cond_uncond"):
                noise_pred = self.transformer(
                    hidden_states=latent_model_input[i * mini_batch_size : (i + 1) * mini_batch_size],
                    encoder_hidden_states=prompt_embeds[i * mini_batch_size : (i + 1) * mini_batch_size],
                    timestep=timestep[i * mini_batch_size : (i + 1) * mini_batch_size],
                    image_rotary_emb=image_rotary_emb,
                    attention_kwargs=attention_kwargs,
                    return_dict=False,
                )[0]
            noise_pred = noise_pred.float()
            noise_pred_batched.append(noise_pred)

        noise_pred = torch.cat(noise_pred_batched, dim=0)

        # perform guidance
        if use_dynamic_cfg:
            self._guidance_scale = 1 + guidance_scale * (
                (1 - math.cos(math.pi * ((num_inference_steps - t.item()) / num_inference_steps) ** 5.0)) / 2
            )
        if do_classifier_free_guidance:
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (noise_pred_text - noise_pred_uncond)

        return noise_pred

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
        prompt: Optional[Union[str, List[str]]] = None,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: Optional[List[int]] = None,
        guidance_scale: float = 6,
        use_dynamic_cfg: bool = False,
        num_videos_per_prompt: int = 1,
        eta: float = 1.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        prompt_embeds: Optional[torch.FloatTensor] = None,
        negative_prompt_embeds: Optional[torch.FloatTensor] = None,
        output_type: str = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 226,
        cdgs_kwargs_dict: Optional[Dict] = None,
    ) -> Union[CogVideoXPipelineOutput, Tuple]:
        """
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            height (`int`, *optional*, defaults to self.transformer.config.sample_height * self.vae_scale_factor_spatial):
                The height in pixels of the generated image. This is set to 480 by default for the best results.
            width (`int`, *optional*, defaults to self.transformer.config.sample_height * self.vae_scale_factor_spatial):
                The width in pixels of the generated image. This is set to 720 by default for the best results.
            num_frames (`int`, defaults to `48`):
                Number of frames to generate. Must be divisible by self.vae_scale_factor_temporal. Generated video will
                contain 1 extra frame because CogVideoX is conditioned with (num_seconds * fps + 1) frames where
                num_seconds is 6 and fps is 8. However, since videos can be saved at any fps, the only condition that
                needs to be satisfied is that of divisibility mentioned above.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            timesteps (`List[int]`, *optional*):
                Custom timesteps to use for the denoising process with schedulers which support a `timesteps` argument
                in their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is
                passed will be used. Must be in descending order.
            guidance_scale (`float`, *optional*, defaults to 7.0):
                Guidance scale as defined in [Classifier-Free Diffusion
                Guidance](https://huggingface.co/papers/2207.12598). `guidance_scale` is defined as `w` of equation 2.
                of [Imagen Paper](https://huggingface.co/papers/2205.11487). Guidance scale is enabled by setting
                `guidance_scale > 1`. Higher guidance scale encourages to generate images that are closely linked to
                the text `prompt`, usually at the expense of lower image quality.
            num_videos_per_prompt (`int`, *optional*, defaults to 1):
                The number of videos to generate per prompt.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                One or a list of [torch generator(s)](https://pytorch.org/docs/stable/generated/torch.Generator.html)
                to make generation deterministic.
            latents (`torch.FloatTensor`, *optional*):
                Pre-generated noisy latents, sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor will be generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.FloatTensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generate image. Choose between
                [PIL](https://pillow.readthedocs.io/en/stable/): `PIL.Image.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion_xl.StableDiffusionXLPipelineOutput`] instead
                of a plain tuple.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, *optional*):
                A function that calls at the end of each denoising steps during the inference. The function is called
                with the following arguments: `callback_on_step_end(self: DiffusionPipeline, step: int, timestep: int,
                callback_kwargs: Dict)`. `callback_kwargs` will include a list of all tensors as specified by
                `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int`, defaults to `226`):
                Maximum sequence length in encoded prompt. Must be consistent with
                `self.transformer.config.max_text_seq_length` otherwise may lead to poor results.

        Examples:

        Returns:
            [`~pipelines.cogvideo.pipeline_cogvideox.CogVideoXPipelineOutput`] or `tuple`:
            [`~pipelines.cogvideo.pipeline_cogvideox.CogVideoXPipelineOutput`] if `return_dict` is True, otherwise a
            `tuple`. When returning a tuple, the first element is a list with the generated images.
        """

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        height = height or self.transformer.config.sample_height * self.vae_scale_factor_spatial
        width = width or self.transformer.config.sample_width * self.vae_scale_factor_spatial
        num_frames = num_frames or self.transformer.config.sample_frames

        num_videos_per_prompt = 1
        num_videos_per_prompt = cdgs_kwargs_dict.get("num_videos_per_prompt", 1) if cdgs_kwargs_dict is not None else 1

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt,
            callback_on_step_end_tensor_inputs,
            prompt_embeds,
            negative_prompt_embeds,
        )
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Default call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://huggingface.co/papers/2205.11487 . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        # 3. Encode input prompt
        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt,
            negative_prompt,
            do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )
        if do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)

        # 4. Prepare timesteps
        timesteps, num_inference_steps = retrieve_timesteps(self.scheduler, num_inference_steps, device, timesteps)
        self._num_timesteps = len(timesteps)

        # 5. Prepare latents
        latent_frames = (num_frames - 1) // self.vae_scale_factor_temporal + 1

        # For CogVideoX 1.5, the latent frames should be padded to make it divisible by patch_size_t
        patch_size_t = self.transformer.config.patch_size_t
        additional_frames = 0
        if patch_size_t is not None and latent_frames % patch_size_t != 0:
            additional_frames = patch_size_t - latent_frames % patch_size_t
            num_frames += additional_frames * self.vae_scale_factor_temporal

        latent_channels = self.transformer.config.in_channels
        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            latent_channels,
            num_frames,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )

        print(f"Initial latents.shape: {latents.shape}")

        overlap_percentage = cdgs_kwargs_dict.get("overlap_percentage", 0.25) if cdgs_kwargs_dict is not None else 0.25
        overlapping_frames = int(latents.shape[1] * overlap_percentage)
        latent_num_frames = latents.shape[1]
        latent_combined_num_frames = latents.shape[1]
        num_models_to_combine = cdgs_kwargs_dict.get("num_models_to_combine", 1) if cdgs_kwargs_dict is not None else 1
        views = [(0, latents.shape[1])]
        for _ in range(num_models_to_combine - 1):
            latent_combined_num_frames += latents.shape[1] - overlapping_frames
            views.append((latent_combined_num_frames - latents.shape[1], latent_combined_num_frames))

        combined_num_frames = (latent_combined_num_frames - 1) * self.vae_scale_factor_temporal + 1
        patch_size_t = self.transformer.config.patch_size_t
        additional_frames = 0
        if patch_size_t is not None and latent_combined_num_frames % patch_size_t != 0:
            additional_frames = patch_size_t - latent_combined_num_frames % patch_size_t
            combined_num_frames += additional_frames * self.vae_scale_factor_temporal

        latents = self.prepare_latents(
            batch_size * num_videos_per_prompt,
            latent_channels,
            combined_num_frames,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            None,
        )
        print(f"num_frames: {num_frames}, combined_num_frames: {combined_num_frames}, views: {views}, latents.shape: {latents.shape}")

        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        eta = 0.0 if num_videos_per_prompt == 1 else 1.0
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Create rotary embeds if required
        image_rotary_emb = (
            self._prepare_rotary_positional_embeddings(height, width, latent_num_frames, device)
            if self.transformer.config.use_rotary_positional_embeddings
            else None
        )

        top_K = cdgs_kwargs_dict.get("top_K", 0.3) if cdgs_kwargs_dict is not None else 0.3
        cv_threshold = cdgs_kwargs_dict.get("cv_threshold", 0.15) if cdgs_kwargs_dict is not None else 0.15
        pruning_start = cdgs_kwargs_dict.get("pruning_start", 0.5) if cdgs_kwargs_dict is not None else 0.5
        pruning_end = cdgs_kwargs_dict.get("pruning_end", 1.0) if cdgs_kwargs_dict is not None else 1.0
        max_resampling_steps = cdgs_kwargs_dict.get("num_resampling_steps", 1) if cdgs_kwargs_dict is not None else 1
        min_resampling_steps = cdgs_kwargs_dict.get("min_resampling_steps", 1) if cdgs_kwargs_dict is not None else 1
        undo_eta = cdgs_kwargs_dict.get("undo_eta", 1.0) if cdgs_kwargs_dict is not None else 1.0

        # Compute temporal overlap for gradient blending
        temporal_overlap = 0
        if len(views) >= 2:
            temporal_overlap = views[0][1] - views[1][0]

        # 8. Denoising loop
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            # for DPM-solver++
            old_pred_original_sample = None
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                # Linear ramp from min_U to max_U
                U = self._compute_U(i, len(timesteps), max_resampling_steps, min_resampling_steps)
                for u in tqdm(range(U), leave=False):

                    combined_noise_pred = torch.zeros_like(latents)
                    count = torch.zeros_like(latents)

                    modified_inputs = []
                    for view in views:
                        view_latents = latents.clone()[:, view[0]:view[1], :, :, :]
                        modified_inputs.append(view_latents)
                    modified_inputs = torch.stack(modified_inputs) # [num_views, batch_size, num_frames, C, H, W]
                    N, B = modified_inputs.shape[:2]
                    modified_inputs = modified_inputs.view(N * B, *modified_inputs.shape[2:])

                    positive_prompt_embeds, negative_prompt_embeds = prompt_embeds.chunk(2)
                    positive_prompt_embeds_expanded = positive_prompt_embeds.repeat_interleave(N, dim=0)
                    negative_prompt_embeds_expanded = negative_prompt_embeds.repeat_interleave(N, dim=0)
                    modified_prompt_embeds = torch.cat([positive_prompt_embeds_expanded, negative_prompt_embeds_expanded])

                    noise_pred = self.model_inference(
                        view_latents=modified_inputs,
                        do_classifier_free_guidance=do_classifier_free_guidance,
                        t=t,
                        prompt_embeds=modified_prompt_embeds,
                        guidance_scale=guidance_scale,
                        use_dynamic_cfg=use_dynamic_cfg,
                        num_inference_steps=num_inference_steps,
                        attention_kwargs=attention_kwargs,
                        image_rotary_emb=image_rotary_emb,
                        num_batches = 3
                    )

                    noise_pred = noise_pred.view(N, B, *noise_pred.shape[1:])

                    # Gradient blending along temporal dimension
                    for j in range(N):
                        t_start, t_end = views[j]
                        view_len = t_end - t_start
                        weight = torch.ones(1, view_len, 1, 1, 1, device=latents.device, dtype=latents.dtype)
                        if temporal_overlap > 0:
                            if j > 0:
                                weight[:, :temporal_overlap] = torch.linspace(
                                    0.01, 1.0, temporal_overlap, device=latents.device, dtype=latents.dtype
                                ).view(1, -1, 1, 1, 1)
                            if j < N - 1:
                                weight[:, -temporal_overlap:] = torch.linspace(
                                    1.0, 0.01, temporal_overlap, device=latents.device, dtype=latents.dtype
                                ).view(1, -1, 1, 1, 1)
                        combined_noise_pred[:, t_start:t_end, :, :, :] += noise_pred[j] * weight
                        count[:, t_start:t_end, :, :, :] += weight

                    noise_pred = torch.where(count > 0, combined_noise_pred / count, combined_noise_pred)

                    # compute the previous noisy sample x_t -> x_t-1
                    if not isinstance(self.scheduler, CogVideoXDPMScheduler):
                        scheduler_output = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=True)
                    else:
                        scheduler_output = self.scheduler.step(
                            noise_pred,
                            old_pred_original_sample,
                            t,
                            timesteps[i - 1] if i > 0 else None,
                            latents,
                            **extra_step_kwargs,
                            return_dict=True,
                        )

                    old_pred_original_sample = scheduler_output['pred_original_sample']
                    latents = scheduler_output['prev_sample']

                    # Configurable pruning window
                    in_pruning_window = pruning_start * len(timesteps) < i < pruning_end * len(timesteps)

                    if U > 1 and u < U - 1 and i < len(self.scheduler.timesteps) - 1 and i > 0:
                        # Pruning on second-to-last iteration
                        if u == U - 2 and in_pruning_window and num_videos_per_prompt > 1:
                            pred_x0 = old_pred_original_sample.to(prompt_embeds.dtype)
                            latents, [old_pred_original_sample] = self.inversion_pruning(
                                pred_x0,
                                latents,
                                do_classifier_free_guidance,
                                modified_prompt_embeds,
                                use_dynamic_cfg,
                                num_inference_steps,
                                attention_kwargs,
                                image_rotary_emb,
                                views,
                                guidance_scale,
                                top_K,
                                cv_threshold,
                                extra_rearrange=[old_pred_original_sample],
                            )

                        # Scale eta by denoising progress
                        progress = i / len(timesteps)
                        effective_eta = undo_eta * min(1.0, progress * 2.0)
                        latents = self.undo_step(latents, old_pred_original_sample, t, eta=effective_eta, generator=generator)
                    else:
                        pass  # latents/old_pred_original_sample already assigned above

                latents = latents.to(prompt_embeds.dtype)

                # call the callback, if provided
                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        if not output_type == "latent":
            # Discard any padding frames that were added for CogVideoX 1.5
            latents = latents[:, additional_frames:]
            videos = []
            batch_size = latents.shape[0]
            num_videos_export = batch_size
            for j in range(num_videos_export):
                print(f"Final latents[{j}].shape: {latents[j].shape}")
                video = self.decode_latents(latents[j:j+1])
                print(f"Final video.shape: {video.shape}")
                videos.append(self.video_processor.postprocess_video(video=video, output_type=output_type)[0])
        else:
            videos = latents

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (videos,)

        return CogVideoXPipelineOutput(frames=videos)

    @staticmethod
    def _compute_U(step_idx, total_steps, max_U, min_U=1):
        """Linear ramp from min_U to max_U across denoising steps."""
        if max_U <= min_U:
            return min_U
        frac = step_idx / max(total_steps - 1, 1)
        return int(min(max(frac * max_U, min_U), max_U))

    @staticmethod
    def _compute_adaptive_top_k(scores, base_top_k, cv_threshold=0.15):
        """CV-based adaptive pruning."""
        B = scores.shape[0]
        score_mean = scores.mean()
        score_std = scores.std()
        cv = (score_std / score_mean).item() if score_mean.abs().item() > 1e-8 else 0.0
        ratio = min(1.0, (cv / cv_threshold) ** 2) if cv_threshold > 0 else 1.0
        keep_frac = 1.0 - ratio * (1.0 - base_top_k)
        num_keep = max(1, int(keep_frac * B))
        return num_keep, cv, ratio, keep_frac

    def inversion_pruning(
        self,
        pred_x0,
        latents,
        do_classifier_free_guidance,
        prompt_embeds,
        use_dynamic_cfg,
        num_inference_steps,
        attention_kwargs,
        image_rotary_emb,
        views,
        guidance_scale,
        top_K,
        cv_threshold=0.15,
        extra_rearrange=None,
    ):
        num_models = len(views)
        B = pred_x0.shape[0]
        all_timesteps = self.scheduler.timesteps.flip(dims=(0,))
        num_timesteps = len(all_timesteps)
        num_inv_steps = max(3, num_timesteps // 20)

        batched_x0s = []
        for view in views:
            batched_x0s.append(pred_x0[:, view[0]:view[1], :, :, :])

        batched_x0s = torch.stack(batched_x0s, dim=0)  # [num_models, B, T, C, H, W]
        batched_x0s = batched_x0s.view(num_models * B, batched_x0s.shape[-4], batched_x0s.shape[-3], batched_x0s.shape[-2], batched_x0s.shape[-1])

        inversion_latents = batched_x0s.clone()
        all_noise_prediction = []

        for idx in tqdm(range(num_inv_steps), leave=False, desc="Inversion scoring"):
            t_val = all_timesteps[idx]
            t_next = all_timesteps[idx + 1]
            alpha_t = self.scheduler.alphas_cumprod[t_val]
            alpha_t_next = self.scheduler.alphas_cumprod[t_next]
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_alpha_t_next = torch.sqrt(alpha_t_next)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t)
            sqrt_one_minus_alpha_t_next = torch.sqrt(1 - alpha_t_next)

            with torch.no_grad():
                noise_pred = self.model_inference(
                    view_latents=inversion_latents,
                    do_classifier_free_guidance=do_classifier_free_guidance,
                    t=t_val,
                    prompt_embeds=prompt_embeds,
                    guidance_scale=guidance_scale,
                    use_dynamic_cfg=use_dynamic_cfg,
                    num_inference_steps=num_inference_steps,
                    attention_kwargs=attention_kwargs,
                    image_rotary_emb=image_rotary_emb,
                    num_batches = 3
                )
                x0_pred = (inversion_latents - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_t
                x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
                pred_epsilon = (inversion_latents - sqrt_alpha_t * x0_pred) / sqrt_one_minus_alpha_t
                inversion_latents = sqrt_alpha_t_next * x0_pred + sqrt_one_minus_alpha_t_next * pred_epsilon
                all_noise_prediction.append(pred_epsilon)
                inversion_latents = inversion_latents.to(prompt_embeds.dtype)

        all_intermediate_noise_preds = torch.stack(all_noise_prediction, dim=1)
        derivative = torch.diff(all_intermediate_noise_preds, dim=1)

        all_scores = torch.norm(derivative.reshape(num_models*B, -1), dim=1).reshape(num_models, B)
        final_scores = all_scores.mean(dim=0)

        # Adaptive pruning with CV
        num_keep, cv, ratio, keep_frac = self._compute_adaptive_top_k(
            final_scores, top_K, cv_threshold
        )
        tqdm.write(f"  [Pruning] CV={cv:.3f}, ratio={ratio:.3f}, keep={num_keep}/{B}")

        topk_indices = torch.topk(final_scores, k=num_keep, largest=False)[1]
        arranged_batch = latents[topk_indices].clone()
        while arranged_batch.shape[0] < B:
            arranged_batch = torch.cat([arranged_batch, arranged_batch], dim=0)
        arranged_batch = arranged_batch[:B]

        if extra_rearrange is not None:
            rearranged_extras = []
            for tensor in extra_rearrange:
                arr = tensor[topk_indices].clone()
                while arr.shape[0] < B:
                    arr = torch.cat([arr, arr], dim=0)
                rearranged_extras.append(arr[:B])
            return arranged_batch, rearranged_extras

        return arranged_batch


if __name__ == "__main__":
    import torch
    from diffusers.utils import export_to_video
    import argparse
    import json

    # load dict from prompts.json
    prompts_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")
    with open(prompts_path, "r") as f:
        prompts = json.load(f)

    # Filter out negative prompts for choices
    video_prompts = {k: v for k, v in prompts.items() if not k.startswith("negative")}

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_resampling_steps", type=int, default=10)
    parser.add_argument("--min_resampling_steps", type=int, default=5)
    parser.add_argument("--overlap_percentage", type=float, default=0.5)
    parser.add_argument("--num_models_to_combine", type=int, default=9)
    parser.add_argument("--num_videos_per_prompt", type=int, default=10)
    parser.add_argument("--num_inference_steps", type=int, default=53)
    parser.add_argument("--top_K", type=float, default=0.4)
    parser.add_argument("--cv_threshold", type=float, default=0.15)
    parser.add_argument("--pruning_start", type=float, default=0.5)
    parser.add_argument("--pruning_end", type=float, default=1.0)
    parser.add_argument("--model_id", type=str, default="5b", choices=["2b", "5b"])
    parser.add_argument("--prompt_id", type=str, default="panda")
    parser.add_argument("--outdir", type=str, default="results_video")
    args = parser.parse_args()

    # Models: "THUDM/CogVideoX-2b" or "THUDM/CogVideoX-5b"
    model = "THUDM/CogVideoX-5b" if args.model_id == "5b" else "THUDM/CogVideoX-2b"
    pipe = CogVideoXPipeline.from_pretrained(model, torch_dtype=torch.float16).to("cuda")
    prompt = video_prompts[args.prompt_id]
    negative_prompt = None

    cdgs_kwargs_dict = {
        "num_resampling_steps": args.num_resampling_steps,
        "min_resampling_steps": args.min_resampling_steps,
        "overlap_percentage": args.overlap_percentage,
        "num_models_to_combine": args.num_models_to_combine,
        "num_videos_per_prompt": args.num_videos_per_prompt,
        "top_K": args.top_K,
        "cv_threshold": args.cv_threshold,
        "pruning_start": args.pruning_start,
        "pruning_end": args.pruning_end,
    }

    print("Generation started with the following settings:")
    print(cdgs_kwargs_dict)

    pipe.transformer.forward = torch.compile(pipe.transformer.forward, mode="max-autotune", fullgraph=False)

    print(f"Generating for prompt id: {args.prompt_id}")
    videos = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=6,
        num_inference_steps=args.num_inference_steps,
        cdgs_kwargs_dict=cdgs_kwargs_dict
    ).frames

    output_dir = os.path.join(args.outdir, args.prompt_id)
    os.makedirs(output_dir, exist_ok=True)

    for i, video in enumerate(videos):
        out_path = os.path.join(output_dir, f"output{i}.mp4")
        print(f"Saving video {i} to {out_path}")
        export_to_video(video, out_path, fps=16)

    with open(os.path.join(output_dir, "prompt.txt"), "w") as f:
        f.write(prompt)
