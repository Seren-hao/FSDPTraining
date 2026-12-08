# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""MiniMax-H3 stage-1 data preprocessing (precompute text/video/audio condition caches).

Mirrors the `sft:data_process` task of DiffSynth-Studio
examples/minimax_h3/model_training/train.py (commit
0ad850953156c028c6334ea8c17c50032a1ef169), reusing the pinned
`diffsynth` PyPI package (==2.2.3; not a base dependency of this
repository -- install it separately as documented in
examples/minimax_h3/README.md), so that no separate DiffSynth-Studio
checkout is required.

Launch with torchrun; each rank processes a stride shard of the dataset
and writes one `<output_path>/<rank>/<i>.pth` cache file per sample.
"""

import argparse
import logging
import os

import torch
from tqdm import tqdm

from fsdp_training import envs
from fsdp_training.log import print_rank
from fsdp_training.models.minimax_h3.audio_compat import install_audio_fallback
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import (
    LoadAudioWithTorchaudio,
    ToAbsolutePath,
)
from diffsynth.core.device.npu_compatible_device import (
    get_device_type,
    parse_nccl_backend,
)
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
from diffsynth.utils.data.minimax_h3 import MiniMaxH3ReferenceLoader

install_audio_fallback()

logger = logging.getLogger(__name__)

MINIMAX_H3_FRAME_RATE = 24
MINIMAX_H3_TIME_DIVISION_FACTOR = 17
MINIMAX_H3_TIME_DIVISION_REMAINDER = 5


class MiniMaxH3DataProcessModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        processor_path=None,
        trainable_models=None,
        template_model_id_or_path=None,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        silent_on_missing_audio=False,
        training_cfg_scale=1.0,
        device="cpu",
        task="sft:data_process",
    ):
        super().__init__()
        if training_cfg_scale < 1.0:
            raise ValueError("training_cfg_scale must be at least 1.0")
        self.training_cfg_scale = training_cfg_scale
        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, device=device)
        pipe_kwargs = {}
        if processor_path is not None:
            pipe_kwargs["processor_config"] = self.parse_path_or_model_id(processor_path)
        self.pipe = MiniMaxH3Pipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, **pipe_kwargs
        )
        self.pipe = self.load_training_template_model(
            self.pipe, template_model_id_or_path, use_gradient_checkpointing, use_gradient_checkpointing_offload
        )
        self.pipe = self.split_pipeline_units(
            task,
            self.pipe,
            trainable_models,
            None,
            remove_unnecessary_params=True,
            force_remove_params_shared=("video_latents", "audio_latents"),
            force_remove_params_nega=("prompt_embeds", "text_token_tags", "packed") if training_cfg_scale == 1.0 else (),
        )
        self.switch_pipe_to_training_mode(self.pipe, trainable_models, task=task)
        self.pipe.scheduler_audio.set_timesteps(1000, training=True)
        # Store other configs
        self.silent_on_missing_audio = silent_on_missing_audio
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
        }

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        # First/last-frame conditioning is derived from the training video itself, following the
        # `input_image` / `end_image` convention used by the wanvideo series. The H3 pipeline takes
        # them as a `keyframes` list plus `keyframe_indices` in {0, -1}.
        keyframes, keyframe_indices = [], []
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                keyframes.append(data["video"][0])
                keyframe_indices.append(0)
            elif extra_input == "end_image":
                keyframes.append(data["video"][-1])
                keyframe_indices.append(-1)
            else:
                inputs_shared[extra_input] = data[extra_input]
        if keyframes:
            inputs_shared["keyframes"] = keyframes
            inputs_shared["keyframe_indices"] = keyframe_indices
        # If no audio tracks in the video file, we use a silence tensor for training.
        if self.silent_on_missing_audio:
            if "input_audio" in extra_inputs and "input_audio" in inputs_shared and inputs_shared["input_audio"] is None:
                inputs_shared["input_audio"] = (torch.zeros((2, 800 * round(len(data["video"]) / 24 * 40))), 32000)
        return inputs_shared

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": " "}
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "keyframes": None,
            "keyframe_indices": None,
            "references": None,
            "ref_image_short_edge": 2048,
            "ref_video_short_edge": 768,
            "ref_video_max_pixels": 768 * 1344,
            "imgvid_cond_noise_aug": self.pipe.imgvid_cond_noise_aug,
            "audio_cond_noise_aug": self.pipe.audio_cond_noise_aug,
            "tiled": True,
            "tile_size": 256,
            "tile_overlap": 64,
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            # Reuse the pipeline's CFG preprocessing path to build unconditional
            # embeddings when CFG-aware training is enabled.
            "cfg_scale": self.training_cfg_scale,
            "seed": 42,
            "rand_device": "cpu",
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def minimax_h3_data_process_parser():
    parser = argparse.ArgumentParser(description="MiniMax-H3 stage-1 data preprocessing (precompute condition caches).")
    # Dataset
    parser.add_argument("--dataset_base_path", type=str, default="", required=True, help="Base path of the dataset.")
    parser.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to the metadata file of the dataset.")
    parser.add_argument("--dataset_repeat", type=int, default=1, help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--dataset_num_workers", type=int, default=0, help="Number of workers for data loading.")
    parser.add_argument("--data_file_keys", type=str, default="image,video", help="Data file keys in the metadata. Comma-separated.")
    # Video size
    parser.add_argument("--height", type=int, default=None, help="Height of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--width", type=int, default=None, help="Width of images. Leave `height` and `width` empty to enable dynamic resolution.")
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024, help="Maximum number of pixels per frame, used for dynamic resolution.")
    parser.add_argument("--min_pixels", type=int, default=None, help="Minimum number of pixels per frame, used for dynamic resolution. Smaller images are upscaled with the aspect ratio preserved.")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames per video. Frames are sampled from the video prefix.")
    # Models
    parser.add_argument("--model_paths", type=str, default=None, help="Paths to load models. In JSON format.")
    parser.add_argument("--model_id_with_origin_paths", type=str, default=None, help="Model ID with origin paths, e.g., MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors. Comma-separated.")
    parser.add_argument("--processor_path", type=str, default=None, help="Path or `model_id:pattern` of the Qwen3-VL processor.")
    parser.add_argument("--trainable_models", type=str, default="dit", help="Models to train in stage 2. Determines the stage-1/stage-2 unit split; keep it consistent with stage 2.")
    parser.add_argument("--extra_inputs", default=None, type=str, help="Additional model inputs, comma-separated.")
    parser.add_argument("--template_model_id_or_path", type=str, default=None, help="Model ID or path of template models.")
    parser.add_argument("--silent_on_missing_audio", default=False, action="store_true", help="Whether to use silent audio as a fallback when no audio track is present in the video data.")
    parser.add_argument("--training_cfg_scale", type=float, default=1.0, help="Inverse-CFG scale for preserving MiniMax-H3 guidance distillation during fine-tuning. Values greater than 1 enable a no-grad unconditional branch; 1 keeps the standard flow-matching loss.")
    # Gradient checkpointing flags are stored into the cache; keep them identical to stage 2.
    parser.add_argument("--use_gradient_checkpointing", default=False, action="store_true", help="Whether to use gradient checkpointing.")
    parser.add_argument("--use_gradient_checkpointing_offload", default=False, action="store_true", help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    # Output
    parser.add_argument("--output_path", type=str, required=True, help="Directory to save the precomputed caches; each rank writes to `<output_path>/<rank>/<i>.pth`.")
    return parser


def parse_device(local_rank):
    if torch.accelerator.is_available():
        torch.accelerator.set_device_index(local_rank)
        # Must return an indexed device: safetensors' `safe_open` resolves an
        # indexless device string (e.g. "npu") to device 0 regardless of the
        # current device, so every rank would pile onto a single card.
        return torch.device(torch.accelerator.current_accelerator().type, local_rank)
    return torch.device("cpu")


def expand_model_paths(model_paths):
    # DiffSynth `--model_paths` entries must be weight files (or lists of
    # shard files). Expand directory entries to their sorted safetensors
    # shards so that users can pass model directories directly.
    if model_paths is None:
        return None
    import glob
    import json

    expanded = []
    for path in json.loads(model_paths):
        if os.path.isdir(path):
            shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
            if len(shards) == 0:
                raise ValueError(f"No safetensors files found in model directory: {path}")
            expanded.append(shards if len(shards) > 1 else shards[0])
        else:
            expanded.append(path)
    return json.dumps(expanded)


def main():
    args = minimax_h3_data_process_parser().parse_args()
    if args.num_frames % MINIMAX_H3_TIME_DIVISION_FACTOR != MINIMAX_H3_TIME_DIVISION_REMAINDER:
        raise ValueError(
            f"--num_frames must be {MINIMAX_H3_TIME_DIVISION_FACTOR}n+{MINIMAX_H3_TIME_DIVISION_REMAINDER} "
            f"(e.g. 39, 56, 124) so it lands on the video VAE's temporal grouping, got {args.num_frames}."
        )
    rank = envs.get("RANK")
    local_rank = envs.get("LOCAL_RANK")
    world_size = envs.get("WORLD_SIZE")
    device = parse_device(local_rank)
    if world_size > 1:
        torch.distributed.init_process_group(backend=parse_nccl_backend(get_device_type()), rank=rank, world_size=world_size)
    if args.initialize_model_on_cpu:
        device = torch.device("cpu")

    video_processor = UnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=32,
        width_division_factor=32,
        num_frames=args.num_frames,
        time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
        time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
        frame_rate=MINIMAX_H3_FRAME_RATE,
        fix_frame_rate=True,
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=video_processor,
        special_operator_map={
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudioWithTorchaudio(
                num_frames=args.num_frames,
                time_division_factor=MINIMAX_H3_TIME_DIVISION_FACTOR,
                time_division_remainder=MINIMAX_H3_TIME_DIVISION_REMAINDER,
                frame_rate=MINIMAX_H3_FRAME_RATE,
                fix_frame_rate=True,
            ),
            "references": MiniMaxH3ReferenceLoader(
                base_path=args.dataset_base_path,
                height=args.height,
                width=args.width,
                max_pixels=args.max_pixels,
                num_frames=args.num_frames,
                frame_rate=MINIMAX_H3_FRAME_RATE,
            ),
        }
    )
    if world_size > 1:
        dataset = torch.utils.data.Subset(dataset, list(range(rank, len(dataset), world_size)))

    model = MiniMaxH3DataProcessModule(
        model_paths=expand_model_paths(args.model_paths),
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        processor_path=args.processor_path,
        trainable_models=args.trainable_models,
        template_model_id_or_path=args.template_model_id_or_path,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        silent_on_missing_audio=args.silent_on_missing_audio,
        training_cfg_scale=args.training_cfg_scale,
        task="sft:data_process",
        device=device,
    )
    model.to(device=device)

    folder = os.path.join(args.output_path, str(rank))
    os.makedirs(folder, exist_ok=True)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=args.dataset_num_workers)
    num_saved = 0
    for data_id, data in enumerate(tqdm(dataloader)):
        with torch.no_grad():
            data = model(data)
            torch.save(data, os.path.join(folder, f"{data_id}.pth"))
            num_saved += 1
    print_rank(logger.info, f"Rank {rank}: saved {num_saved} cache files to {folder}")
    if world_size > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
