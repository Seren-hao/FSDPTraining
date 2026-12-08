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

"""In-process PyAV fallback for DiffSynth audio decoding.

torchaudio >= 2.10 routes ``torchaudio.load`` through torchcodec, which has
no usable build for some environments (for example aarch64 NPU containers).
DiffSynth's audio operators pick up ``torchaudio.load`` at construction
time, so wrapping it in-process keeps upstream code unmodified. Environments
where torchcodec works are unaffected, and environments without torchaudio
keep upstream's original ImportError.

The wrapper lives at module level so that operator instances holding it
stay picklable across DataLoader worker processes.
"""

import torch

_original_load = None
_installed = False


def _load_audio_with_pyav(data: str):
    import av
    import numpy as np

    with av.open(data) as container:
        stream = container.streams.audio[0]
        sample_rate = stream.rate
        num_channels = len(stream.layout.channels)
        resampler = av.AudioResampler(format="s16", layout=stream.layout, rate=sample_rate)
        chunks = []
        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if isinstance(resampled, av.AudioFrame):
                resampled = [resampled]
            for audio_frame in resampled:
                arr = audio_frame.to_ndarray()
                if arr.ndim == 1:
                    arr = arr[None, :]
                chunks.append(arr)
    if len(chunks) == 0:
        raise RuntimeError(f"No audio stream in {data}")
    arr = np.concatenate(chunks, axis=1)
    if arr.shape[0] == 1 and num_channels > 1:
        arr = arr.reshape(-1, num_channels).T
    waveform = torch.from_numpy(arr).float() / 32768.0
    return waveform, sample_rate


def _load_with_fallback(data: str):
    try:
        return _original_load(data)
    except Exception:
        return _load_audio_with_pyav(data)


def install_audio_fallback():
    """Wrap ``torchaudio.load`` with a PyAV fallback; no-op without torchaudio."""
    global _original_load, _installed
    if _installed:
        return
    try:
        import torchaudio
    except ImportError:
        return
    _original_load = torchaudio.load
    torchaudio.load = _load_with_fallback
    _installed = True
