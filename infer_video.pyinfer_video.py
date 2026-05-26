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
DEFAULT_QUESTION = (
    'Please analyze these video frames and rate the overall quality of the '
    'video. Describe the main quality issues you observe.'
)


def load_video(video_path, input_size=IMAGE_SIZE):
    """Returns (pil_per_frame_list, sampled_frame_indices).

    `pil_per_frame_list` covers EVERY decoded frame (consumed by the SlowFast
    motion branch); only `sampled_frame_indices` will be exposed to the ViT
    via image_flags.
    """
    if video_path.lower().endswith('.gif'):
        with Image.open(video_path) as img:
            frames = []
            for f in range(img.n_frames):
                img.seek(f)
                frames.append(img.copy().convert('RGB'))
        fps = 10.0
        num_segments = max(int(len(frames) // fps), 1)
        max_frame = len(frames) - 1
    else:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
        total = len(vr) // 4 * 4   # SlowFast wants T divisible by 4
        fps = float(vr.get_avg_fps())
        num_segments = max(int(total // fps), 1)
        max_frame = total - 1
        frames = [Image.fromarray(vr[i].asnumpy()).convert('RGB')
                  for i in range(total)]

    frame_indices = np.array(
        [int(round(fps * i)) for i in range(num_segments)]
    )
    frame_indices = np.clip(frame_indices, 0, max_frame)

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


@torch.inference_mode()
def infer(model, tokenizer, video_path, question, max_new_tokens=1024):
    inputs = build_inputs(video_path, question, tokenizer,
                          num_image_token=model.num_image_token)
    device = next(model.parameters()).device
    output = model.chat2(
        tokenizer=tokenizer,
        pixel_values=inputs['pixel_values'].to(device, dtype=torch.bfloat16),
        input_ids=inputs['input_ids'].to(device),
        attention_mask=inputs['attention_mask'].to(device),
        image_flags=inputs['image_flags'].to(device),
        generation_config=dict(max_new_tokens=max_new_tokens,
                               do_sample=False, temperature=1.0),
    )
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--question', default=DEFAULT_QUESTION)
    ap.add_argument('--max_new_tokens', type=int, default=1024)
    args = ap.parse_args()

    model, tokenizer = load_model(args.model_path)
    out = infer(model, tokenizer, args.video, args.question,
                max_new_tokens=args.max_new_tokens)
    print('=' * 60)
    print(out)


if __name__ == '__main__':
    main()
