"""
Minimal video inference for VITAL (VITAL-Assistant-8B / VITAL-Base-8B).

Mirrors the input pipeline used by `qbench_video.py` so the model sees the
exact prompt / token layout it was trained with:

    <|im_start|>system\n{system}
    <|im_start|>user\nFrame-1: <image>\nFrame-2: <image>\n...\nFrame-N: <image>\nMotion Feature: <image>\n{question}
    <|im_start|>assistant\n

The SlowFast backbone (`self.slowfast_model`) is auto-downloaded by
pytorchvideo when `InternVLChatModel` is instantiated — the released
checkpoint does not need to ship it.

Usage:
    python infer_video.py --model_path /path/to/VITAL-Assistant-8B \
                          --video /path/to/video.mp4
"""

import argparse
import os
import sys
from copy import deepcopy

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

# Make the `internvl` package importable when invoked directly.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_TEST_DIR = os.path.abspath(os.path.join(_THIS_DIR, '..', '..'))
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)

from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
from internvl.model.internvl_chat.modeling_internvl_chat import pack_pathway_output
from internvl.train.constants import (BOX_END_TOKEN, BOX_START_TOKEN,
                                      IMG_CONTEXT_TOKEN, IMG_END_TOKEN,
                                      IMG_START_TOKEN, QUAD_END_TOKEN,
                                      QUAD_START_TOKEN, REF_END_TOKEN,
                                      REF_START_TOKEN)
from internvl.train.dataset_qbench import (build_transform, dynamic_preprocess,
                                           preprocess_internvl2_5)
from transformers import AutoTokenizer


# ---- Training-config defaults (don't change unless training changed) -------
IMAGE_SIZE = 448
MAX_DYNAMIC_PATCH = 12
DOWN_SAMPLE_RATIO = 0.5
TEMPLATE = 'internvl2_5'
# Cap on total frames fed to SlowFast / ViT. Long videos are uniformly
# subsampled down to this many frames before any processing. Must be a
# multiple of 4 (SlowFast slow-pathway needs T // 4 >= 1).
MAX_TOTAL_FRAMES = 64
# Per-chunk batch size when running the ViT over sampled frames — controls
# the peak activation memory of `extract_feature`.
VIT_CHUNK = 4
DEFAULT_QUESTION = (
    'Please analyze these video frames and rate the overall quality of the '
    'video. Describe the main quality issues you observe.'
)


def load_video(video_path, input_size=IMAGE_SIZE,
               max_total_frames=MAX_TOTAL_FRAMES):
    """Returns (pil_per_frame_list, sampled_frame_indices).

    `pil_per_frame_list` is uniformly subsampled to at most
    `max_total_frames` PIL frames (multiple of 4). Those frames feed both
    SlowFast and ViT. `sampled_frame_indices` indexes into that subsampled
    list and marks the positions exposed to the ViT (~1 fps over the
    subsampled timeline).
    """
    cap = (max_total_frames // 4) * 4
    assert cap >= 4, 'max_total_frames must be >= 4'

    if video_path.lower().endswith('.gif'):
        with Image.open(video_path) as img:
            raw_frames = []
            for f in range(img.n_frames):
                img.seek(f)
                raw_frames.append(img.copy().convert('RGB'))
        src_fps = 10.0
    else:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        src_fps = float(vr.get_avg_fps())
        src_len = len(vr)
        raw_frames = None  # decoded lazily below to skip frames we don't need

    src_total = len(raw_frames) if raw_frames is not None else src_len
    src_total_aligned = (src_total // 4) * 4
    take = min(src_total_aligned, cap)

    # Uniformly sample `take` indices over the original video timeline.
    pick = np.linspace(0, src_total_aligned - 1, num=take).astype(int)

    if raw_frames is not None:
        frames = [raw_frames[i] for i in pick]
    else:
        batch = vr.get_batch(pick.tolist()).asnumpy()
        frames = [Image.fromarray(batch[i]).convert('RGB') for i in range(take)]

    # Effective fps of the (sub)sampled list, used to pick ~1 fps for ViT.
    eff_fps = src_fps * take / max(src_total_aligned, 1)
    num_segments = max(int(take // max(eff_fps, 1.0)), 1)
    frame_indices = np.clip(
        np.array([int(round(eff_fps * i)) for i in range(num_segments)]),
        0, take - 1,
    )

    pil_list = [dynamic_preprocess(im, image_size=input_size,
                                   use_thumbnail=True, max_num=1)[0]
                for im in frames]
    return pil_list, frame_indices


def build_inputs(video_path, question, tokenizer, num_image_token):
    pil_list, frame_indices = load_video(video_path)

    transform = build_transform(is_train=False, input_size=IMAGE_SIZE,
                                pad2square=False, normalize_type='imagenet')
    pixel_values = torch.stack([transform(im) for im in pil_list])  # [T,3,H,W]

    # Prompt: one <image> per sampled frame + one "Motion Feature" slot.
    special_tokens = '\n'.join(
        [f'Frame-{i + 1}: <image>' for i in range(len(frame_indices))]
    ) + '\nMotion Feature: <image>'
    user_msg = f'{special_tokens}\n{question}'

    conversations = [
        {'from': 'human', 'value': user_msg},
        {'from': 'gpt',   'value': ''},   # empty -> generation continues here
    ]

    num_patches = len(frame_indices) + 1
    num_image_tokens = [num_image_token] * num_patches
    num_image_tokens[-1] = pixel_values.size(0)   # motion slot = T frames

    ret = preprocess_internvl2_5(
        TEMPLATE, [deepcopy(conversations)], tokenizer,
        num_image_tokens,
        group_by_length=True, use_packed_ds=False,
        ds_name='infer', num_image=num_patches,
    )

    sampled = set(int(x) for x in frame_indices.tolist())
    image_flags = torch.tensor(
        [1 if i in sampled else 0 for i in range(pixel_values.size(0))],
        dtype=torch.long,
    )

    return dict(
        input_ids=ret['input_ids'],
        attention_mask=ret['attention_mask'],
        pixel_values=pixel_values,
        image_flags=image_flags,
    )


def load_model(model_path):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False)
    tokenizer.add_tokens(
        [IMG_START_TOKEN, IMG_END_TOKEN, IMG_CONTEXT_TOKEN,
         QUAD_START_TOKEN, QUAD_END_TOKEN, REF_START_TOKEN, REF_END_TOKEN,
         BOX_START_TOKEN, BOX_END_TOKEN],
        special_tokens=True,
    )
    tokenizer.model_max_length = 16384

    config = InternVLChatConfig.from_pretrained(model_path)
    config.template = TEMPLATE
    config.dynamic_image_size = True
    config.use_thumbnail = True
    config.ps_version = 'v2'
    config.min_dynamic_patch = 1
    config.max_dynamic_patch = MAX_DYNAMIC_PATCH
    if config.llm_config.model_type == 'internlm2':
        config.llm_config.attn_implementation = 'flash_attention_2'
    else:
        config.llm_config._attn_implementation = 'flash_attention_2'

    # `InternVLChatModel.__init__` instantiates `self.slowfast_model = slowfast()`
    # which internally calls `slowfast_r50(pretrained=True)` -> pytorchvideo
    # downloads the SlowFast weights into its cache. The released checkpoint
    # only needs to provide the ViT/LLM/MLP weights.
    model = InternVLChatModel.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, config=config)

    patch_size = model.config.vision_config.patch_size
    if model.config.vision_config.image_size != IMAGE_SIZE:
        model.vision_model.resize_pos_embeddings(
            old_size=model.config.vision_config.image_size,
            new_size=IMAGE_SIZE, patch_size=patch_size,
        )
        model.config.vision_config.image_size = IMAGE_SIZE
    model.config.force_image_size = IMAGE_SIZE
    model.num_image_token = int(
        (IMAGE_SIZE // patch_size) ** 2 * (DOWN_SAMPLE_RATIO ** 2)
    )
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)

    model.eval().cuda()
    return model, tokenizer


def _extract_vit_chunked(model, pixel_values, chunk=VIT_CHUNK):
    """Run `model.extract_feature` over `pixel_values` in small batches to
    cap peak activation memory. Returns a [T, num_image_token, C] tensor.
    """
    out = []
    for i in range(0, pixel_values.shape[0], chunk):
        out.append(model.extract_feature(pixel_values[i:i + chunk]))
    return torch.cat(out, dim=0)


@torch.inference_mode()
def infer(model, tokenizer, video_path, question, max_new_tokens=1024):
    inputs = build_inputs(video_path, question, tokenizer,
                          num_image_token=model.num_image_token)
    device = next(model.parameters()).device

    pixel_values = inputs['pixel_values'].to(device, dtype=torch.bfloat16)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    image_flags = inputs['image_flags'].to(device).squeeze(-1)

    # ---- ViT branch: only run on sampled frames (image_flags == 1) -------
    sampled_pixels = pixel_values[image_flags == 1]
    vit_embeds = _extract_vit_chunked(model, sampled_pixels)  # [N, K, C]

    # ---- SlowFast motion branch: needs ALL (subsampled) frames -----------
    frames = pixel_values.view(1, -1, 3, IMAGE_SIZE, IMAGE_SIZE)
    frames = frames.permute(0, 2, 1, 3, 4)             # [1, 3, T, H, W]
    slowfast_in = pack_pathway_output(frames, device)
    motion_feature = model.slowfast_model(slowfast_in)
    motion_feature = motion_feature.view(frames.shape[2], -1)  # [T, 256]
    motion_embeds = model.motion_mlp(motion_feature)            # [T, C]

    # ---- Stitch ViT + motion into the IMG_CONTEXT slots ------------------
    input_embeds = model.language_model.get_input_embeddings()(input_ids).clone()
    B, N, C = input_embeds.shape
    input_embeds = input_embeds.reshape(B * N, C)
    selected = (input_ids.reshape(B * N) == model.img_context_token_id)
    all_embeds = torch.cat((vit_embeds.reshape(-1, C), motion_embeds), dim=0)
    assert selected.sum().item() == all_embeds.shape[0], (
        f'IMG_CONTEXT count {selected.sum().item()} != '
        f'vit+motion embeds {all_embeds.shape[0]}'
    )
    input_embeds[selected] = input_embeds[selected] * 0.0 + all_embeds
    input_embeds = input_embeds.reshape(B, N, C)

    # ---- Generate --------------------------------------------------------
    eos_token_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    gen = model.language_model.generate(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=1.0,
        eos_token_id=eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(gen, skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--question', default=DEFAULT_QUESTION)
    ap.add_argument('--max_new_tokens', type=int, default=1024)
    ap.add_argument('--max_total_frames', type=int, default=MAX_TOTAL_FRAMES,
                    help='Cap on frames after uniform subsampling (multiple of 4).')
    ap.add_argument('--vit_chunk', type=int, default=VIT_CHUNK,
                    help='Per-chunk batch size for the ViT pass.')
    args = ap.parse_args()

    global MAX_TOTAL_FRAMES, VIT_CHUNK
    MAX_TOTAL_FRAMES = args.max_total_frames
    VIT_CHUNK = args.vit_chunk

    model, tokenizer = load_model(args.model_path)
    out = infer(model, tokenizer, args.video, args.question,
                max_new_tokens=args.max_new_tokens)
    print('=' * 60)
    print(out)


if __name__ == '__main__':
    main()
