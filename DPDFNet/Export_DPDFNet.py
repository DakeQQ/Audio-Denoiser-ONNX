"""Standalone DPDFNet checkpoint exporter supporting causal streaming and static non-streaming ONNX graphs."""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Callable, Final, Iterable, List, Optional, Tuple, Union

import numpy as np
import onnx
import onnxruntime
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper
from torch import Tensor

EncoderStreamingState = Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
DfDecoderStreamingState = Tuple[Tensor, Tensor]
StreamingState = Tuple[Tensor, Tensor, EncoderStreamingState, Tensor, DfDecoderStreamingState, Tensor, Tensor]
StateSpec = Tuple[str, Tuple[int, ...]]

try:
    from STFT_Process import STFT_Process
except ModuleNotFoundError:
    from DPDFNet.STFT_Process import STFT_Process

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "audio_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate audio_onnx_metadata.py")
from audio_onnx_metadata import (
    build_audio_metadata_from_globals,
    build_model_metadata,
    export_metadata_carrier,
    metadata_path_for_model,
)


parent_path = Path(__file__).resolve().parent

DPDFNET_16KHZ_DPRNN_BLOCKS: Final[dict[str, int]] = {
    "baseline": 0,
    "dpdfnet2": 2,
    "dpdfnet4": 4,
    "dpdfnet8": 8,
}


# User settings.
model_path      = str(Path.home() / "Downloads" / "DPDFNet")                # The DPDFNet download path.
checkpoint_path = str(Path(model_path) / "checkpoints" / "dpdfnet2.pth")    # The checkpoint to export.  [baseline, dpdfnet2, dpdfnet4, dpdfnet8]
onnx_model_A    = parent_path / "DPDFNet_ONNX" / "DPDFNet.onnx"             # The exported model path.
STREAMING       = True                                                       # True: causal stateful streaming model; False: static non-streaming sequence model.
DYNAMIC_AXES    = False                                                      # Streaming only: enable dynamic multi-hop chunk length for streaming inputs.
IN_SAMPLE_RATE  = 16000                                                     # [8000, 16000, 22500, 24000, 44000, 48000]
OUT_SAMPLE_RATE = 16000                                                     # [8000, 16000, 22500, 24000, 44000, 48000]
STREAMING_INPUT_AUDIO_LENGTH     = 3200                                      # Streaming step size in input-rate samples (multiple of 10 ms hop: e.g. 160=10ms, 640=40ms, 3200=200ms).
NON_STREAMING_INPUT_AUDIO_LENGTH = 16000                                     # Non-streaming static window capacity in input-rate samples (e.g. 16000 = 1.0 s).
INPUT_AUDIO_LENGTH = STREAMING_INPUT_AUDIO_LENGTH if STREAMING else NON_STREAMING_INPUT_AUDIO_LENGTH
IN_AUDIO_DTYPE  = "F32"                                                     # ["F16", "F32", "INT16"]
OUT_AUDIO_DTYPE = "F32"                                                     # ["F16", "F32", "INT16"]

# Fixed DPDFNet model and ONNX export parameters.
OPSET               = 20
MODEL_SAMPLE_RATE   = 16000
WINDOW_TYPE         = "vorbis"
PAD_MODE            = "constant"
NFFT                = 320
WINDOW_LENGTH       = 320
HOP_LENGTH          = 160
STREAM_OVERLAP_LENGTH = WINDOW_LENGTH - HOP_LENGTH
DPDFNET_OUTPUT_DELAY = WINDOW_LENGTH * 2
STREAM_LOOKAHEAD_HOPS = (DPDFNET_OUTPUT_DELAY + STREAM_OVERLAP_LENGTH) // HOP_LENGTH
INV_INT16           = float(1.0 / 32768.0)
FUSE_GROUPED_LINEAR = True
FUSE_GROUPED_CONVOLUTIONS  = True
FUSE_SUBPIXEL_CONVOLUTIONS = True
FUSE_BATCH_NORMALIZATION   = True
FLOAT_VALIDATION_RTOL   = 1e-4
FLOAT_VALIDATION_ATOL   = 1e-4
INTEGER_VALIDATION_ATOL = 1
VALIDATION_STREAM_STEPS = 8

if IN_SAMPLE_RATE < 1 or OUT_SAMPLE_RATE < 1:
    raise ValueError(f"Sample rates must be positive, got IN={IN_SAMPLE_RATE}, OUT={OUT_SAMPLE_RATE}.")
if STREAMING_INPUT_AUDIO_LENGTH < 1 or NON_STREAMING_INPUT_AUDIO_LENGTH < 1 or INPUT_AUDIO_LENGTH < 1:
    raise ValueError(
        f"Audio lengths must be positive, got STREAMING={STREAMING_INPUT_AUDIO_LENGTH}, "
        f"NON_STREAMING={NON_STREAMING_INPUT_AUDIO_LENGTH}, INPUT={INPUT_AUDIO_LENGTH}."
    )
if STREAMING and (IN_SAMPLE_RATE * HOP_LENGTH) % MODEL_SAMPLE_RATE != 0:
    raise ValueError(
        f"IN_SAMPLE_RATE={IN_SAMPLE_RATE} does not yield an integer 10 ms hop for MODEL_SAMPLE_RATE={MODEL_SAMPLE_RATE}."
    )
if STREAMING and (OUT_SAMPLE_RATE * HOP_LENGTH) % MODEL_SAMPLE_RATE != 0:
    raise ValueError(
        f"OUT_SAMPLE_RATE={OUT_SAMPLE_RATE} does not yield an integer 10 ms hop for MODEL_SAMPLE_RATE={MODEL_SAMPLE_RATE}."
    )

# Derived streaming export dimensions (exact 1:1 hop mapping, zero sliding-window recomputation).
INPUT_HOP_LENGTH        = max(1, (IN_SAMPLE_RATE * HOP_LENGTH) // MODEL_SAMPLE_RATE)
OUTPUT_HOP_LENGTH       = max(1, (OUT_SAMPLE_RATE * HOP_LENGTH) // MODEL_SAMPLE_RATE)
STREAM_CHUNK_HOPS       = max(1, math.ceil(STREAMING_INPUT_AUDIO_LENGTH / INPUT_HOP_LENGTH))
EXPORT_AUDIO_LENGTH     = STREAM_CHUNK_HOPS * INPUT_HOP_LENGTH
MODEL_AUDIO_LENGTH      = STREAM_CHUNK_HOPS * HOP_LENGTH
OUTPUT_AUDIO_LENGTH     = STREAM_CHUNK_HOPS * OUTPUT_HOP_LENGTH
INPUT_STREAM_DELAY      = STREAM_LOOKAHEAD_HOPS * INPUT_HOP_LENGTH
OUTPUT_STREAM_DELAY     = STREAM_LOOKAHEAD_HOPS * OUTPUT_HOP_LENGTH
MAX_SIGNAL_LENGTH       = 4096 if DYNAMIC_AXES else STREAM_CHUNK_HOPS
_ACTIVE_DYNAMIC_AXES    = bool(DYNAMIC_AXES) if STREAMING else False


checkpoint_model_name = lambda path: Path(path).expanduser().stem.lower()


def resolve_checkpoint_config(path: str | Path) -> tuple[str, int]:
    """Return the supported 16 kHz model name and DPRNN depth for a checkpoint path."""

    model_name = checkpoint_model_name(path)
    try:
        return model_name, DPDFNET_16KHZ_DPRNN_BLOCKS[model_name]
    except KeyError as error:
        supported = ", ".join(DPDFNET_16KHZ_DPRNN_BLOCKS)
        raise ValueError(
            f"Unsupported DPDFNet checkpoint name {model_name!r}. "
            f"This exporter supports the 16 kHz checkpoints: {supported}."
        ) from error


MODEL_NAME, DPRNN_NUM_BLOCKS = resolve_checkpoint_config(checkpoint_path)


def audio_torch_dtype(name: str) -> torch.dtype:
    """Map the public audio dtype setting to the ONNX-export dummy tensor dtype."""

    dtypes = {
        "F16": torch.float16,
        "F32": torch.float32,
        "INT16": torch.int16,
    }
    try:
        return dtypes[name.upper()]
    except KeyError as error:
        raise ValueError(f"Unsupported audio dtype {name!r}; use one of {sorted(dtypes)}.") from error


IN_TORCH_DTYPE = audio_torch_dtype(IN_AUDIO_DTYPE)
OUT_TORCH_DTYPE = audio_torch_dtype(OUT_AUDIO_DTYPE)


def as_real(tensor: Tensor) -> Tensor:
    return torch.view_as_real(tensor) if torch.is_complex(tensor) else tensor


def get_mag(tensor: Tensor) -> Tensor:
    return tensor.square().sum(dim=-1).sqrt()


def get_pow(tensor: Tensor) -> Tensor:
    return tensor.square().sum(dim=-1)


def to_db(tensor: Tensor) -> Tensor:
    return 10.0 * torch.log10(tensor + 1e-10)


def vorbis_window(window_length: int) -> Tensor:
    window = np.zeros(window_length, dtype=np.float32)
    half_length = window_length / 2
    for index in range(window_length):
        sine = np.sin(0.5 * np.pi * (index + 0.5) / half_length)
        window[index] = np.sin(0.5 * np.pi * sine * sine)
    return torch.from_numpy(window)


def get_wnorm(window_length: int, hop_length: int) -> float:
    return 1.0 / (window_length ** 2 / (2 * hop_length))


def erb_filter_banks(
    n_filters: int = 32,
    nfft: int = 512,
    fs: int = 16000,
    low_freq: int = 0,
    high_freq: Optional[int] = None,
    min_nb_freqs: int = 2,
) -> np.ndarray:
    """Build the published DPDFNet rectangular ERB filter bank."""

    def frequency_to_erb(frequency):
        return 9.265 * np.log1p(frequency / (24.7 * 9.265))

    def erb_to_frequency(erb):
        return 24.7 * 9.265 * (np.exp(erb / 9.265) - 1)

    high_freq = high_freq if high_freq is not None else fs // 2
    if high_freq > fs // 2 or not 0 <= low_freq < high_freq:
        raise ValueError("ERB filter-bank frequency limits are invalid.")
    nyquist = fs / 2
    frequency_width = fs / nfft
    erb_low = frequency_to_erb(0.0)
    erb_high = frequency_to_erb(nyquist)
    step = (erb_high - erb_low) / n_filters
    bins = np.zeros(n_filters + 1, dtype=np.int32)
    for index in range(n_filters + 1):
        bins[index] = int(round(erb_to_frequency(erb_low + index * step) / frequency_width))
    bins[-1] = nfft // 2 + 1

    filter_bank = np.zeros((n_filters, nfft // 2 + 1), dtype=np.float32)
    frequency_overflow = 0
    for index in range(n_filters):
        start, end = bins[index] + frequency_overflow, bins[index + 1]
        if end - start < min_nb_freqs:
            frequency_overflow = min_nb_freqs - (end - start)
            end = min(end + frequency_overflow, nfft // 2 + 1)
        else:
            frequency_overflow = 0
        filter_bank[index, start:end] = 1.0
    if not np.all(filter_bank.sum(axis=1) > 0.0):
        raise ValueError("DPDFNet ERB filter bank contains an empty band.")
    return np.abs(filter_bank)


class CyclicBuffer(nn.Module):
    """A state-vector-backed fixed-size FIFO with a single-frame input contract."""

    def __init__(self, shape: list[int], time_steps: int, delay_frames: int = 0, time_dim: int = 2):
        super().__init__()
        if time_steps < 1 or delay_frames < 0:
            raise ValueError("CyclicBuffer requires time_steps >= 1 and delay_frames >= 0.")
        self.time_steps = int(time_steps)
        self.delay_frames = int(delay_frames)
        self.time_dim = int(time_dim)
        self.capacity = self.time_steps + self.delay_frames
        shape = list(shape)
        if self.time_dim < 0:
            self.time_dim += len(shape)
        if not 0 <= self.time_dim < len(shape):
            raise ValueError(f"time_dim={time_dim} is outside a {len(shape)}-rank tensor.")
        shape[self.time_dim] = self.capacity
        dimensions = list(range(len(shape)))
        self.perm = [self.time_dim] + [dimension for dimension in dimensions if dimension != self.time_dim]
        self.inv_perm = [self.perm.index(dimension) for dimension in dimensions]
        self.shape_tf = tuple(shape[dimension] for dimension in self.perm)
        self._state_size = math.prod(self.shape_tf)

    def state_size(self) -> int:
        return self._state_size

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is None:
            return torch.zeros(self._state_size, dtype=dtype, device=device)
        state = state.reshape(-1)
        if state.numel() != self._state_size:
            raise ValueError(f"CyclicBuffer state must contain {self._state_size} values, got {state.numel()}.")
        return state

    def forward(self, tensor: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        if tensor.dim() != len(self.inv_perm):
            raise ValueError(f"CyclicBuffer expected rank {len(self.inv_perm)}, got {tensor.dim()}.")
        if tensor.shape[self.time_dim] != 1:
            raise ValueError("CyclicBuffer only accepts a single frame on its time dimension.")
        time_first = tensor.permute(self.perm)
        if state is None:
            buffer = time_first.new_zeros(self.shape_tf)
        else:
            end = offset + self._state_size
            flat_buffer = state[offset:end]
            if flat_buffer.numel() != self._state_size:
                raise ValueError("DPDFNet state does not contain the requested CyclicBuffer region.")
            buffer = flat_buffer.view(self.shape_tf)
        next_buffer = torch.cat((buffer[1:], time_first), dim=0)
        output = next_buffer[:self.time_steps].permute(self.inv_perm)
        if state is None:
            return output
        return output, next_buffer.reshape(-1), offset + self._state_size


class GRUCellInternalState(nn.Module):
    def __init__(self, input_size: int, units: int, batch_size: int = 1):
        super().__init__()
        self.units = units
        self.batch_size = batch_size
        self.grucell = nn.GRUCell(input_size=input_size, hidden_size=units)

    def state_size(self) -> int:
        return self.batch_size * self.units

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is None:
            return torch.zeros(self.state_size(), dtype=dtype, device=device)
        state = state.reshape(-1)
        if state.numel() != self.state_size():
            raise ValueError(f"GRU state must contain {self.state_size()} values, got {state.numel()}.")
        return state

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        if state is None:
            return self.grucell(inputs, inputs.new_zeros(inputs.shape[0], self.units))
        if inputs.shape[0] != self.batch_size:
            raise ValueError(f"GRU expects batch {self.batch_size}, got {inputs.shape[0]}.")
        end = offset + self.state_size()
        hidden = state[offset:end]
        if hidden.numel() != self.state_size():
            raise ValueError("DPDFNet state does not contain the requested GRU region.")
        output = self.grucell(inputs, hidden.view(self.batch_size, self.units))
        return output, output.reshape(-1), end


class DPRNNBlock(nn.Module):
    """The published DPDFNet dual-path RNN block in its static single-frame form."""

    def __init__(self, num_feat: int, hidden_dim: int, stateful: bool = True):
        super().__init__()
        self.num_feat = num_feat
        self.hidden_dim = hidden_dim
        self.stateful = stateful
        self.intra_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        self.fc_intra = nn.Linear(hidden_dim * 2, hidden_dim)
        self.ln_intra = nn.LayerNorm(hidden_dim)
        self.inter_gru = GRUCellInternalState(hidden_dim, hidden_dim, batch_size=num_feat)
        self.fc_inter = nn.Linear(hidden_dim, hidden_dim)
        self.ln_inter = nn.LayerNorm(hidden_dim)

    def state_size(self) -> int:
        return self.inter_gru.state_size()

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"DPRNN state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return self.inter_gru.initial_state(device=device, dtype=dtype)

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        batch, channels, frames, frequencies = inputs.shape
        if channels != self.hidden_dim:
            raise ValueError(f"DPRNN expected {self.hidden_dim} channels, got {channels}.")
        intra = inputs.permute(0, 2, 3, 1).reshape(batch * frames, frequencies, channels)
        intra, _ = self.intra_gru(intra)
        intra = self.ln_intra(self.fc_intra(intra))
        intra = intra.reshape(batch, frames, frequencies, channels).permute(0, 3, 1, 2)
        residual = inputs + intra

        inter = residual.permute(0, 3, 2, 1).reshape(batch * frequencies * frames, channels)
        if state is None:
            inter = self.inter_gru(inter)
            state_out = None
        else:
            inter, state_out, offset = self.inter_gru(inter, state=state, offset=offset)
        inter = self.ln_inter(self.fc_inter(inter))
        inter = inter.reshape(batch, frequencies, frames, channels).permute(0, 3, 2, 1)
        output = residual + inter
        if state is None:
            return output
        return output, state_out, offset


class DPRNN(nn.Module):
    def __init__(self, num_feat: int, ch_in: int, hidden_dim: int, ch_out: int, num_blocks: int = 6, stateful: bool = True):
        super().__init__()
        self.input_proj = nn.Identity() if ch_in == hidden_dim else nn.Conv2d(ch_in, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            DPRNNBlock(num_feat=num_feat, hidden_dim=hidden_dim, stateful=stateful)
            for _ in range(num_blocks)
        )
        self.output_proj = nn.Identity() if hidden_dim == ch_out else nn.Conv2d(hidden_dim, ch_out, kernel_size=1)

    def state_size(self) -> int:
        return sum(block.state_size() for block in self.blocks)

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"DPRNN state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        states = [block.initial_state(device=device, dtype=dtype) for block in self.blocks]
        return torch.cat(states, dim=0) if states else torch.zeros(0, dtype=dtype, device=device)

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        output = self.input_proj(inputs)
        state_outputs: List[Tensor] = []
        for block in self.blocks:
            if state is None:
                output = block(output)
            else:
                output, block_state, offset = block(output, state=state, offset=offset)
                state_outputs.append(block_state)
        output = self.output_proj(output)
        if state is None:
            return output
        state_out = torch.cat(state_outputs, dim=0) if state_outputs else state.new_zeros(0)
        return output, state_out, offset


class CheckpointStftState(nn.Module):
    """Retain DPDFNet's checkpoint window key without direct Fourier operator calls."""

    def __init__(self, n_fft: int, win_length: int, hop_length: int, window: Tensor):
        super().__init__()
        if window.shape[0] != win_length:
            raise ValueError("STFT window length does not match the checkpoint transform state.")
        self.n_fft = n_fft
        self.win_len = win_length
        self.hop = hop_length
        self.register_buffer("w", window)


class CheckpointIstftState(nn.Module):
    """Retain DPDFNet's checkpoint synthesis-window keys until custom transforms are built."""

    def __init__(self, n_fft: int, win_length: int, hop_length: int, window: Tensor):
        super().__init__()
        if window.shape[0] != win_length:
            raise ValueError("ISTFT window length does not match the checkpoint transform state.")
        self.n_fft_inv = n_fft
        self.win_len_inv = win_length
        self.hop_inv = hop_length
        self.register_buffer("w_inv", window)


class Mask(nn.Module):
    def __init__(self, erb_inv_fb: Tensor, post_filter: bool = False, eps: float = 1e-12):
        super().__init__()
        self.register_buffer("erb_inv_fb", erb_inv_fb)
        self.post_filter = post_filter
        self.eps = eps
        self.spec_buffer = CyclicBuffer(
            shape=[1, 1, 1, erb_inv_fb.shape[1], 2],
            time_steps=1,
            delay_frames=2,
            time_dim=2,
        )

    def state_size(self) -> int:
        return self.spec_buffer.state_size()

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"Mask state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return self.spec_buffer.initial_state(device=device, dtype=dtype)

    def forward(self, spec: Tensor, mask: Tensor, atten_lim: Optional[Tensor] = None, state: Optional[Tensor] = None, offset: int = 0):
        if atten_lim is not None:
            mask = mask.clamp(min=(10.0 ** (-atten_lim / 20.0)).view(-1, 1, 1, 1))
        mask = mask.matmul(self.erb_inv_fb)
        if not spec.is_complex():
            mask = mask.unsqueeze(4)
        if state is None:
            return self.spec_buffer(spec) * mask
        buffered_spec, state_out, offset = self.spec_buffer(spec, state=state, offset=offset)
        return buffered_spec * mask, state_out, offset


class ErbNorm(nn.Module):
    def __init__(self, num_feat: int, alpha: float, eps: float = 1e-12, stateful: bool = False, dynamic_var: bool = False):
        super().__init__()
        self.num_feat = num_feat
        self.alpha = alpha
        self.eps = eps
        self.stateful = stateful
        self.dynamic_var = dynamic_var
        self.register_buffer("mu0", self._initial_mean(), persistent=False)

    def _initial_mean(self) -> Tensor:
        step = (-90.0 - -60.0) / (self.num_feat - 1)
        return (-60.0 + torch.arange(self.num_feat) * step).reshape(1, 1, self.num_feat)

    def state_size(self) -> int:
        return self.num_feat

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"ERB state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return self.mu0.reshape(-1).clone()

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        if inputs.ndim != 3:
            raise ValueError("ERB normalization expects [batch, frame, band].")
        if state is None:
            mean = self.alpha * self.mu0 + (1.0 - self.alpha) * inputs
            return (inputs - mean) / 40.0
        end = offset + self.state_size()
        previous = state[offset:end]
        if previous.numel() != self.state_size():
            raise ValueError("DPDFNet state does not contain the requested ERB normalization region.")
        mean = self.alpha * previous.view(1, 1, self.num_feat) + (1.0 - self.alpha) * inputs
        return (inputs - mean) / 40.0, mean.reshape(-1), end


class SpecNorm(nn.Module):
    def __init__(self, num_feat: int, alpha: float, eps: float = 1e-12, stateful: bool = False):
        super().__init__()
        self.num_feat = num_feat
        self.alpha = alpha
        self.eps = eps
        self.stateful = stateful
        self.register_buffer("s0", self._initial_power(), persistent=False)

    def _initial_power(self) -> Tensor:
        step = (0.0001 - 0.001) / (self.num_feat - 1)
        return (0.001 + torch.arange(self.num_feat) * step).reshape(1, 1, self.num_feat)

    def state_size(self) -> int:
        return self.num_feat

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"Spectrum state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return self.s0.reshape(-1).clone()

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        if inputs.ndim != 4:
            raise ValueError("Spectrum normalization expects [batch, frame, bin, real_imag].")
        magnitude = get_mag(inputs)
        if state is None:
            power = self.alpha * self.s0 + (1.0 - self.alpha) * magnitude
            denominator = (power + self.eps).sqrt()
            return torch.stack((inputs[..., 0] / denominator, inputs[..., 1] / denominator), dim=-1)
        end = offset + self.state_size()
        previous = state[offset:end]
        if previous.numel() != self.state_size():
            raise ValueError("DPDFNet state does not contain the requested spectrum normalization region.")
        power = self.alpha * previous.view(1, 1, self.num_feat) + (1.0 - self.alpha) * magnitude
        denominator = (power + self.eps).sqrt()
        normalized = torch.stack((inputs[..., 0] / denominator, inputs[..., 1] / denominator), dim=-1)
        return normalized, power.reshape(-1), end


class Conv2DPointWiseAsLinear(nn.Module):
    def __init__(self, input_channel: int, output_channel: int, bias: bool = True):
        super().__init__()
        self.in_channel = input_channel
        self.output_channel = output_channel
        self.cnn_fc = nn.Linear(input_channel, output_channel, bias=bias)

    def forward(self, inputs: Tensor) -> Tensor:
        batch, channels, frames, frequencies = inputs.shape
        output = self.cnn_fc(inputs.permute(0, 2, 3, 1).reshape(batch * frames * frequencies, channels))
        return output.reshape(batch, frames, frequencies, self.output_channel).permute(0, 3, 1, 2)


class GroupedConv2D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride, padding="valid", dilation=(1, 1), bias=True, groups=1):
        super().__init__()
        if in_ch % groups or out_ch % groups:
            raise ValueError("Grouped convolution channels must be divisible by groups.")
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        self.groups = groups
        self.convs = nn.ModuleList(
            nn.Conv2d(in_ch // groups, out_ch // groups, kernel_size, stride, padding, dilation, bias=bias)
            for _ in range(groups)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if self.groups == 1:
            return self.convs[0](inputs)
        return torch.cat(
            tuple(convolution(split) for convolution, split in zip(self.convs, torch.chunk(inputs, self.groups, dim=1))),
            dim=1,
        )


class Conv2dNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Union[int, Iterable[int]],
        fstride: int = 1,
        dilation: int = 1,
        fpad: bool = True,
        bias: bool = True,
        separable: bool = False,
        norm_layer: Optional[Callable[..., nn.Module]] = nn.BatchNorm2d,
        activation_layer: Optional[Callable[..., nn.Module]] = nn.ReLU,
        point_wise_type: str = "cnn",
    ):
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        frequency_padding = kernel_size[1] // 2 + dilation - 1 if fpad else 0
        layers: List[nn.Module] = []
        if kernel_size[0] > 1:
            layers.append(nn.Identity())
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1 or max(kernel_size) == 1:
            separable = False
        if groups > 1 and not (in_ch == out_ch == groups):
            layers.append(
                GroupedConv2D(
                    in_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    padding=(0, frequency_padding),
                    stride=(1, fstride),
                    dilation=(1, dilation),
                    groups=groups,
                    bias=bias,
                )
            )
        else:
            layers.append(
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    padding=(0, frequency_padding),
                    stride=(1, fstride),
                    dilation=(1, dilation),
                    groups=groups,
                    bias=bias,
                )
            )
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False) if point_wise_type == "cnn" else Conv2DPointWiseAsLinear(out_ch, out_ch, bias=False))
        if norm_layer is not None:
            layers.append(norm_layer(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class ConvTranspose2dNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Union[int, Tuple[int, int]],
        fstride: int = 1,
        dilation: int = 1,
        fpad: bool = True,
        bias: bool = True,
        separable: bool = False,
        norm_layer: Optional[Callable[..., nn.Module]] = nn.BatchNorm2d,
        activation_layer: Optional[Callable[..., nn.Module]] = nn.ReLU,
        point_wise_type: str = "cnn",
    ):
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        frequency_padding = kernel_size[1] // 2 if fpad else 0
        layers: List[nn.Module] = []
        if kernel_size[0] > 1:
            layers.append(nn.ConstantPad2d((0, 0, kernel_size[0] - 1, 0), 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1:
            separable = False
        layers.append(
            nn.ConvTranspose2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                padding=(kernel_size[0] - 1, frequency_padding + dilation - 1),
                output_padding=(0, frequency_padding),
                stride=(1, fstride),
                dilation=(1, dilation),
                groups=groups,
                bias=bias,
            )
        )
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False) if point_wise_type == "cnn" else Conv2DPointWiseAsLinear(out_ch, out_ch, bias=False))
        if norm_layer is not None:
            layers.append(norm_layer(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class SubPixelConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, fstride=2, padding=(0, 0), dilation=(1, 1), groups=1, bias=True):
        super().__init__()
        if fstride <= 1:
            raise ValueError("Sub-pixel convolution requires a frequency stride greater than one.")
        self.fstride = fstride
        self.out_channels = out_channels
        self.convs = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, kernel_size, bias=bias, padding=padding, dilation=dilation, groups=groups)
            for _ in range(fstride)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        output = torch.cat(tuple(convolution(inputs) for convolution in self.convs), dim=1)
        batch, _, frames, frequencies = output.shape
        return output.reshape(batch, self.fstride, self.out_channels, frames, frequencies).permute(0, 2, 3, 4, 1).reshape(batch, self.out_channels, frames, frequencies * self.fstride)


class FusedSubPixelConv2D(nn.Module):
    """Export-only one-Conv representation of independent sub-pixel branches."""

    def __init__(self, source: SubPixelConv2D):
        super().__init__()
        if len(source.convs) != source.fstride:
            raise ValueError("Sub-pixel branch count does not match its frequency stride.")
        reference = source.convs[0]
        if any(
            branch.in_channels != reference.in_channels
            or branch.out_channels != reference.out_channels
            or branch.kernel_size != reference.kernel_size
            or branch.stride != reference.stride
            or branch.padding != reference.padding
            or branch.dilation != reference.dilation
            or branch.groups != reference.groups
            or (branch.bias is None) != (reference.bias is None)
            for branch in source.convs[1:]
        ):
            raise ValueError("Sub-pixel branches must have identical convolution layouts for export fusion.")
        if reference.out_channels != source.out_channels or source.out_channels % reference.groups:
            raise ValueError("Sub-pixel output channels are incompatible with grouped export fusion.")
        self.fstride = source.fstride
        self.out_channels = source.out_channels
        self.groups = reference.groups
        self.out_channels_per_group = source.out_channels // reference.groups
        self.convolution = nn.Conv2d(
            reference.in_channels,
            source.out_channels * source.fstride,
            kernel_size=reference.kernel_size,
            stride=reference.stride,
            padding=reference.padding,
            dilation=reference.dilation,
            groups=reference.groups,
            bias=reference.bias is not None,
            device=reference.weight.device,
            dtype=reference.weight.dtype,
        )
        with torch.no_grad():
            branch_weights = tuple(
                branch.weight.reshape(
                    self.groups,
                    self.out_channels_per_group,
                    *branch.weight.shape[1:],
                )
                for branch in source.convs
            )
            packed_weight = torch.stack(branch_weights, dim=2).reshape_as(self.convolution.weight)
            self.convolution.weight.copy_(packed_weight)
            if self.convolution.bias is not None:
                branch_biases = tuple(
                    branch.bias.reshape(self.groups, self.out_channels_per_group)
                    for branch in source.convs
                )
                packed_bias = torch.stack(branch_biases, dim=2).reshape_as(self.convolution.bias)
                self.convolution.bias.copy_(packed_bias)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.convolution(inputs)
        if inputs.shape[0] == 1 and self.out_channels_per_group == 1:
            frequencies = int(output.shape[3])
            frame_dim = -1 if _ACTIVE_DYNAMIC_AXES else int(output.shape[2])
            return (
                output.reshape(self.out_channels, self.fstride, frame_dim, frequencies)
                .permute(0, 2, 3, 1)
                .reshape(1, self.out_channels, frame_dim, frequencies * self.fstride)
            )
        batch, _, frames, frequencies = output.shape
        return output.reshape(
            batch,
            self.groups,
            self.out_channels_per_group,
            self.fstride,
            frames,
            frequencies,
        ).permute(0, 1, 2, 4, 5, 3).reshape(
            batch,
            self.out_channels,
            frames,
            frequencies * self.fstride,
        )


class SubPixelConv2dNormAct(nn.Sequential):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: Union[int, Tuple[int, int]],
        fstride: int = 1,
        dilation: int = 1,
        fpad: bool = True,
        bias: bool = True,
        separable: bool = False,
        norm_layer: Optional[Callable[..., nn.Module]] = nn.BatchNorm2d,
        activation_layer: Optional[Callable[..., nn.Module]] = nn.ReLU,
        point_wise_type: str = "cnn",
    ):
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        frequency_padding = kernel_size[1] // 2 if fpad else 0
        layers: List[nn.Module] = []
        if kernel_size[0] > 1:
            layers.append(nn.ConstantPad2d((0, 0, kernel_size[0] - 1, 0), 0.0))
        groups = math.gcd(in_ch, out_ch) if separable else 1
        if groups == 1:
            separable = False
        layers.append(
            SubPixelConv2D(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=kernel_size,
                padding=(0, frequency_padding + dilation - 1),
                fstride=fstride,
                dilation=(1, dilation),
                groups=groups,
                bias=bias,
            )
        )
        if separable:
            layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False) if point_wise_type == "cnn" else Conv2DPointWiseAsLinear(out_ch, out_ch, bias=False))
        if norm_layer is not None:
            layers.append(norm_layer(out_ch))
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


class GroupedLinearEinsum(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, groups: int = 1):
        super().__init__()
        if input_size % groups or hidden_size % groups:
            raise ValueError("Grouped linear dimensions must be divisible by groups.")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.groups = groups
        self.ws = input_size // groups
        self.weight = nn.Parameter(torch.zeros(groups, input_size // groups, hidden_size // groups))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1.0 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward_shaped(
        self,
        inputs: Tensor,
        out_shape: Tuple[int, ...],
        bias_shape: Tuple[int, ...],
        *,
        single_frame_bmm: bool = False,
    ) -> Tensor:
        if single_frame_bmm:
            output = torch.bmm(inputs.reshape(self.groups, 1, self.ws), self.weight)
            return output.reshape(out_shape) + self.bias.view(bias_shape)
        output = torch.matmul(inputs.reshape(-1, self.groups, 1, self.ws), self.weight)
        return output.reshape(out_shape) + self.bias.view(bias_shape)

    def forward_sequence(self, inputs_2d: Tensor, frames: int) -> Tensor:
        """Sequence-first grouped projection using 3D BMM when frames >= 8 (2.2x-2.4x faster at T=103)."""
        if frames >= 8 and self.groups > 1:
            grouped = torch.bmm(inputs_2d.reshape(frames, self.groups, self.ws).transpose(0, 1), self.weight)
            return grouped.transpose(0, 1).reshape(frames, self.hidden_size) + self.bias.reshape(1, self.hidden_size)
        grouped = torch.matmul(inputs_2d.reshape(frames, self.groups, 1, self.ws), self.weight)
        return grouped.reshape(frames, self.hidden_size) + self.bias.reshape(1, self.hidden_size)

    def forward(self, inputs: Tensor) -> Tensor:
        if not _ACTIVE_DYNAMIC_AXES and STREAM_CHUNK_HOPS == 1 and inputs.ndim == 3 and inputs.shape[0] == 1 and inputs.shape[1] == 1:
            output = torch.bmm(inputs.reshape(self.groups, 1, self.ws), self.weight)
            return output.reshape(1, 1, self.hidden_size) + self.bias
        if inputs.ndim == 3 and inputs.shape[0] == 1:
            frame_dim = -1 if _ACTIVE_DYNAMIC_AXES else int(inputs.shape[1])
            output = torch.matmul(inputs.reshape(frame_dim, self.groups, 1, self.ws), self.weight)
            return output.reshape(1, frame_dim, self.hidden_size) + self.bias
        leading = inputs.shape[:-1]
        output = torch.matmul(inputs.reshape(-1, self.groups, 1, self.ws), self.weight)
        return output.reshape(leading + torch.Size((self.hidden_size,))) + self.bias


class GroupedLinear(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, groups: int = 1, shuffle: bool = False):
        super().__init__()
        if input_size % groups or hidden_size % groups:
            raise ValueError("Grouped linear dimensions must be divisible by groups.")
        self.groups = groups
        self.input_size = input_size // groups
        self.hidden_size = hidden_size // groups
        self.shuffle = shuffle if groups > 1 else False
        self.layers = nn.ModuleList(nn.Linear(self.input_size, self.hidden_size) for _ in range(groups))

    def forward(self, inputs: Tensor) -> Tensor:
        output = torch.cat(tuple(layer(split) for layer, split in zip(self.layers, torch.split(inputs, self.input_size, dim=-1))), dim=-1)
        if not self.shuffle:
            return output
        original_shape = output.shape
        return output.view(-1, self.hidden_size, self.groups).transpose(-1, -2).reshape(original_shape)


def convert_grouped_linear_to_einsum(module: nn.Module) -> int:
    """Fold independent grouped Linear modules into static batched MatMul layouts."""

    replacements = 0
    for name, child in list(module.named_children()):
        if isinstance(child, GroupedLinear):
            if child.shuffle:
                raise ValueError(f"Cannot fuse shuffled GroupedLinear {name!r}.")
            fused = GroupedLinearEinsum(child.input_size * child.groups, child.hidden_size * child.groups, child.groups)
            with torch.no_grad():
                fused.weight.copy_(torch.stack(tuple(layer.weight.T for layer in child.layers), dim=0))
                fused.bias.copy_(torch.cat(tuple(layer.bias for layer in child.layers), dim=0))
            setattr(module, name, fused)
            replacements += 1
        else:
            replacements += convert_grouped_linear_to_einsum(child)
    return replacements


class SqueezedGRU_S(nn.Module):
    input_size: Final[int]
    hidden_size: Final[int]

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: Optional[int] = None,
        num_layers: int = 1,
        linear_groups: int = 8,
        gru_skip_op: Optional[Callable[..., nn.Module]] = None,
        linear_act_layer: Callable[..., nn.Module] = nn.Identity,
        group_linear_layer: Callable[..., nn.Module] = GroupedLinearEinsum,
        stateful: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear_in = nn.Sequential(group_linear_layer(input_size, hidden_size, linear_groups), linear_act_layer())
        self.stateful = stateful
        self.gru = nn.ModuleList(GRUCellInternalState(hidden_size, hidden_size) for _ in range(num_layers))
        self.gru_skip = gru_skip_op() if gru_skip_op is not None else None
        self.linear_out = (
            nn.Sequential(group_linear_layer(hidden_size, output_size, linear_groups), linear_act_layer())
            if output_size is not None
            else nn.Identity()
        )

    def state_size(self) -> int:
        return sum(gru_cell.state_size() for gru_cell in self.gru)

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"Squeezed GRU state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        states = [gru_cell.initial_state(device=device, dtype=dtype) for gru_cell in self.gru]
        return torch.cat(states, dim=0) if states else torch.zeros(0, dtype=dtype, device=device)

    def forward(self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        output = self.linear_in(inputs)
        state_outputs: List[Tensor] = []
        for gru_cell in self.gru:
            if state is None:
                output = gru_cell(output)
            else:
                output, gru_state, offset = gru_cell(output, state=state, offset=offset)
                state_outputs.append(gru_state)
        output = self.linear_out(output)
        if self.gru_skip is not None:
            output = output + self.gru_skip(inputs)
        if state is None:
            return output
        state_out = torch.cat(state_outputs, dim=0) if state_outputs else state.new_zeros(0)
        return output, state_out, offset


class MultiFrameModule(nn.Module):
    def __init__(self, num_freqs: int, frame_size: int, lookahead: int = 0, real: bool = False):
        super().__init__()
        self.num_freqs = num_freqs
        self.frame_size = frame_size
        self.real = real
        self.pad = nn.ConstantPad3d((0, 0, 0, 0, frame_size - 1 - lookahead, lookahead), 0.0) if real else nn.ConstantPad2d((0, 0, frame_size - 1 - lookahead, lookahead), 0.0)
        self.need_unfold = frame_size > 1
        self.lookahead = lookahead


def df_real(spec: Tensor, coefs: Tensor) -> Tensor:
    real = (spec[..., 0] * coefs[..., 0]).sum(dim=2) - (spec[..., 1] * coefs[..., 1]).sum(dim=2)
    imaginary = (spec[..., 0] * coefs[..., 1]).sum(dim=2) + (spec[..., 1] * coefs[..., 0]).sum(dim=2)
    return torch.stack((real, imaginary), dim=-1)


class DF(MultiFrameModule):
    def __init__(self, freq_bins: int, num_freqs: int, frame_size: int, lookahead: int = 0, conj: bool = False):
        super().__init__(num_freqs, frame_size, lookahead)
        self.conj = conj
        self.spec_buffer = CyclicBuffer([1, 1, 1, freq_bins, 2], time_steps=frame_size, delay_frames=0, time_dim=2)
        self.coefs_buffer = CyclicBuffer([1, 5, 1, num_freqs, 2], time_steps=1, delay_frames=2, time_dim=2)

    def state_size(self) -> int:
        return self.coefs_buffer.state_size() + self.spec_buffer.state_size()

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"Deep-filter state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return torch.cat((self.coefs_buffer.initial_state(device=device, dtype=dtype), self.spec_buffer.initial_state(device=device, dtype=dtype)), dim=0)

    def forward(self, spec: Tensor, coefs: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        state_outputs: List[Tensor] = []
        if state is None:
            buffered_coefs = self.coefs_buffer(coefs)
        else:
            buffered_coefs, coefs_state, offset = self.coefs_buffer(coefs, state=state, offset=offset)
            state_outputs.append(coefs_state)
        buffered_coefs = buffered_coefs.permute(0, 2, 1, 3, 4)
        if state is None:
            buffered_spec = self.spec_buffer(spec)
        else:
            buffered_spec, spec_state, offset = self.spec_buffer(spec, state=state, offset=offset)
            state_outputs.append(spec_state)
        filtered = df_real(buffered_spec[..., :self.num_freqs, :], buffered_coefs).unsqueeze(1)
        output = torch.cat((filtered, buffered_spec[:, :, 2:3, self.num_freqs:]), dim=3)
        if state is None:
            return output
        return output, torch.cat(state_outputs, dim=0), offset


class Add(nn.Module):
    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        return first + second


class Concat(nn.Module):
    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        return torch.cat((first, second), dim=-1)


class Encoder(nn.Module):
    def __init__(
        self,
        nb_erb: int,
        nb_df: int,
        conv_ch: int,
        conv_kernel_inp: Tuple[int, int],
        conv_kernel: Tuple[int, int],
        enc_concat: bool,
        emb_hidden_dim: int,
        enc_lin_groups: int,
        emb_num_layers: int,
        lin_groups: int,
        emb_gru_skip_enc: str = "none",
        stateful: bool = False,
        group_linear_type: str = "einsum",
        point_wise_type: str = "cnn",
        separable_first_conv: bool = True,
        lsnr_min: float = -15.0,
        lsnr_max: float = 35.0,
        dprnn_num_blocks: int = 0,
    ):
        super().__init__()
        if nb_erb % 4:
            raise ValueError("erb_bins must be divisible by four.")
        if conv_kernel_inp[0] > 1:
            self.erb_conv0_buffer = CyclicBuffer([1, 1, 1, nb_erb], time_steps=conv_kernel_inp[0], time_dim=2)
            self.df_conv0_buffer = CyclicBuffer([1, 2, 1, nb_df], time_steps=conv_kernel_inp[0], time_dim=2)
        else:
            self.erb_conv0_buffer = nn.Identity()
            self.df_conv0_buffer = nn.Identity()
        self.erb_conv0 = Conv2dNormAct(1, conv_ch, conv_kernel_inp, bias=False, separable=separable_first_conv, point_wise_type=point_wise_type)
        conv_layer = partial(Conv2dNormAct, in_ch=conv_ch, out_ch=conv_ch, kernel_size=conv_kernel, bias=False, separable=True, point_wise_type=point_wise_type)
        self.erb_conv1 = conv_layer(fstride=2)
        self.erb_conv2 = conv_layer(fstride=2)
        self.erb_conv3 = conv_layer(fstride=1)
        self.df_conv0 = Conv2dNormAct(2, conv_ch, conv_kernel_inp, bias=False, separable=separable_first_conv, point_wise_type=point_wise_type)
        self.df_conv1 = conv_layer(fstride=2)
        self.dprnn_erb = DPRNN(nb_erb // 4, conv_ch, conv_ch, conv_ch, dprnn_num_blocks, stateful) if dprnn_num_blocks else nn.Identity()
        self.dprnn_df = DPRNN(nb_df // 2, conv_ch, conv_ch, conv_ch, dprnn_num_blocks, stateful) if dprnn_num_blocks else nn.Identity()
        self.erb_bins = nb_erb
        self.emb_in_dim = conv_ch * nb_erb // 4
        self.emb_dim = emb_hidden_dim
        self.emb_out_dim = conv_ch * nb_erb // 4
        group_linear = GroupedLinearEinsum if group_linear_type == "einsum" else GroupedLinear
        self.df_fc_emb = nn.Sequential(group_linear(conv_ch * nb_df // 2, self.emb_in_dim, enc_lin_groups), nn.ReLU(inplace=True))
        if enc_concat:
            self.emb_in_dim *= 2
            self.combine = Concat()
        else:
            self.combine = Add()
        if emb_gru_skip_enc == "none":
            skip_op = None
        elif emb_gru_skip_enc == "identity":
            if self.emb_in_dim != self.emb_out_dim:
                raise ValueError("Encoder GRU identity skip dimensions do not match.")
            skip_op = nn.Identity
        elif emb_gru_skip_enc == "groupedlinear":
            skip_op = partial(group_linear, input_size=self.emb_out_dim, hidden_size=self.emb_out_dim, groups=lin_groups)
        else:
            raise ValueError(f"Unsupported encoder GRU skip: {emb_gru_skip_enc}.")
        self.emb_gru = SqueezedGRU_S(self.emb_in_dim, self.emb_dim, output_size=self.emb_out_dim, num_layers=1, gru_skip_op=skip_op, linear_groups=lin_groups, linear_act_layer=partial(nn.ReLU, inplace=True), group_linear_layer=group_linear, stateful=stateful)
        self.lsnr_fc = nn.Sequential(nn.Linear(self.emb_out_dim, 1), nn.Sigmoid())
        self.lsnr_scale = lsnr_max - lsnr_min
        self.lsnr_offset = lsnr_min

    def state_size(self) -> int:
        return sum(module.state_size() for module in (self.erb_conv0_buffer, self.dprnn_erb, self.df_conv0_buffer, self.dprnn_df, self.emb_gru) if hasattr(module, "state_size"))

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"Encoder state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        states = [module.initial_state(device=device, dtype=dtype) for module in (self.erb_conv0_buffer, self.dprnn_erb, self.df_conv0_buffer, self.dprnn_df, self.emb_gru) if hasattr(module, "initial_state")]
        return torch.cat(states, dim=0) if states else torch.zeros(0, dtype=dtype, device=device)

    def initial_stream_state(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> EncoderStreamingState:
        empty = torch.zeros(0, dtype=dtype, device=device)
        return (
            self.erb_conv0_buffer.initial_state(device=device, dtype=dtype)
            if hasattr(self.erb_conv0_buffer, "initial_state")
            else empty,
            self.dprnn_erb.initial_state(device=device, dtype=dtype)
            if hasattr(self.dprnn_erb, "initial_state")
            else empty,
            self.df_conv0_buffer.initial_state(device=device, dtype=dtype)
            if hasattr(self.df_conv0_buffer, "initial_state")
            else empty,
            self.dprnn_df.initial_state(device=device, dtype=dtype)
            if hasattr(self.dprnn_df, "initial_state")
            else empty,
            self.emb_gru.initial_state(device=device, dtype=dtype),
        )

    def forward(self, feat_erb: Tensor, feat_spec: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        states: List[Tensor] = []
        if state is None or not hasattr(self.erb_conv0_buffer, "state_size"):
            buffered_erb = self.erb_conv0_buffer(feat_erb)
        else:
            buffered_erb, erb_state, offset = self.erb_conv0_buffer(feat_erb, state=state, offset=offset)
            states.append(erb_state)
        e0 = self.erb_conv0(buffered_erb)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        if state is None or not hasattr(self.dprnn_erb, "state_size"):
            erb_dprnn = self.dprnn_erb(e3)
        else:
            erb_dprnn, dprnn_erb_state, offset = self.dprnn_erb(e3, state=state, offset=offset)
            states.append(dprnn_erb_state)
        if state is None or not hasattr(self.df_conv0_buffer, "state_size"):
            buffered_spec = self.df_conv0_buffer(feat_spec)
        else:
            buffered_spec, spec_state, offset = self.df_conv0_buffer(feat_spec, state=state, offset=offset)
            states.append(spec_state)
        c0 = self.df_conv0(buffered_spec)
        c1 = self.df_conv1(c0)
        if state is None or not hasattr(self.dprnn_df, "state_size"):
            df_dprnn = self.dprnn_df(c1)
        else:
            df_dprnn, dprnn_df_state, offset = self.dprnn_df(c1, state=state, offset=offset)
            states.append(dprnn_df_state)
        cemb = self.df_fc_emb(df_dprnn.permute(0, 2, 3, 1).flatten(1))
        emb = self.combine(erb_dprnn.permute(0, 2, 3, 1).flatten(1), cemb)
        if state is None:
            emb = self.emb_gru(emb)
        else:
            emb, emb_state, offset = self.emb_gru(emb, state=state, offset=offset)
            states.append(emb_state)
        lsnr = self.lsnr_fc(emb).squeeze(-1) * self.lsnr_scale + self.lsnr_offset
        if state is None:
            return e0, e1, e2, e3, emb, c0, lsnr
        return e0, e1, e2, e3, emb, c0, lsnr, torch.cat(states, dim=0) if states else state.new_zeros(0), offset

    def forward_stream(
        self,
        feat_erb: Tensor,
        feat_spec: Tensor,
        state: EncoderStreamingState,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, EncoderStreamingState]:
        """Run the private export path without repacking independent encoder states."""

        erb_buffer_state, erb_dprnn_state, spec_buffer_state, df_dprnn_state, emb_state = state
        if hasattr(self.erb_conv0_buffer, "state_size"):
            buffered_erb, erb_buffer_state, _ = self.erb_conv0_buffer(
                feat_erb,
                state=erb_buffer_state,
                offset=0,
            )
        else:
            buffered_erb = self.erb_conv0_buffer(feat_erb)
        e0 = self.erb_conv0(buffered_erb)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        if hasattr(self.dprnn_erb, "state_size"):
            erb_dprnn, erb_dprnn_state, _ = self.dprnn_erb(e3, state=erb_dprnn_state, offset=0)
        else:
            erb_dprnn = self.dprnn_erb(e3)
        if hasattr(self.df_conv0_buffer, "state_size"):
            buffered_spec, spec_buffer_state, _ = self.df_conv0_buffer(
                feat_spec,
                state=spec_buffer_state,
                offset=0,
            )
        else:
            buffered_spec = self.df_conv0_buffer(feat_spec)
        c0 = self.df_conv0(buffered_spec)
        c1 = self.df_conv1(c0)
        if hasattr(self.dprnn_df, "state_size"):
            df_dprnn, df_dprnn_state, _ = self.dprnn_df(c1, state=df_dprnn_state, offset=0)
        else:
            df_dprnn = self.dprnn_df(c1)
        cemb = self.df_fc_emb(df_dprnn.permute(0, 2, 3, 1).flatten(1))
        emb = self.combine(erb_dprnn.permute(0, 2, 3, 1).flatten(1), cemb)
        emb, emb_state, _ = self.emb_gru(emb, state=emb_state, offset=0)
        lsnr = self.lsnr_fc(emb).squeeze(-1) * self.lsnr_scale + self.lsnr_offset
        return e0, e1, e2, e3, emb, c0, lsnr, (
            erb_buffer_state,
            erb_dprnn_state,
            spec_buffer_state,
            df_dprnn_state,
            emb_state,
        )


class ErbDecoder(nn.Module):
    def __init__(self, nb_erb: int, conv_ch: int, conv_kernel: Tuple[int, int], convt_kernel: Tuple[int, int], emb_num_layers: int, emb_hidden_dim: int, lin_groups: int, emb_gru_skip: str = "none", stateful: bool = False, group_linear_type: str = "einsum", upsample_conv_type: str = "transpose", point_wise_type: str = "cnn"):
        super().__init__()
        if nb_erb % 8:
            raise ValueError("erb_bins must be divisible by eight.")
        self.emb_in_dim = conv_ch * nb_erb // 4
        self.emb_dim = emb_hidden_dim
        self.emb_out_dim = conv_ch * nb_erb // 4
        group_linear = GroupedLinearEinsum if group_linear_type == "einsum" else GroupedLinear
        if emb_gru_skip == "none":
            skip_op = None
        elif emb_gru_skip == "identity":
            if self.emb_in_dim != self.emb_out_dim:
                raise ValueError("ERB decoder GRU identity skip dimensions do not match.")
            skip_op = nn.Identity
        elif emb_gru_skip == "groupedlinear":
            skip_op = partial(group_linear, input_size=self.emb_in_dim, hidden_size=self.emb_out_dim, groups=lin_groups)
        else:
            raise ValueError(f"Unsupported ERB decoder GRU skip: {emb_gru_skip}.")
        self.emb_gru = SqueezedGRU_S(self.emb_in_dim, self.emb_dim, output_size=self.emb_out_dim, num_layers=emb_num_layers, gru_skip_op=skip_op, linear_groups=lin_groups, linear_act_layer=partial(nn.ReLU, inplace=True), group_linear_layer=group_linear, stateful=stateful)
        upsample_layer = ConvTranspose2dNormAct if upsample_conv_type == "transpose" else SubPixelConv2dNormAct
        tconv = partial(upsample_layer, kernel_size=convt_kernel, bias=False, separable=True, point_wise_type=point_wise_type)
        conv = partial(Conv2dNormAct, bias=False, separable=True, point_wise_type=point_wise_type)
        self.conv3p = conv(conv_ch, conv_ch, kernel_size=1)
        self.convt3 = conv(conv_ch, conv_ch, kernel_size=conv_kernel)
        self.conv2p = conv(conv_ch, conv_ch, kernel_size=1)
        self.convt2 = tconv(conv_ch, conv_ch, fstride=2)
        self.conv1p = conv(conv_ch, conv_ch, kernel_size=1)
        self.convt1 = tconv(conv_ch, conv_ch, fstride=2)
        self.conv0p = conv(conv_ch, conv_ch, kernel_size=1)
        self.conv0_out = conv(conv_ch, 1, kernel_size=conv_kernel, activation_layer=nn.Sigmoid)

    def state_size(self) -> int:
        return self.emb_gru.state_size()

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"ERB decoder state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return self.emb_gru.initial_state(device=device, dtype=dtype)

    def forward(self, emb: Tensor, e3: Tensor, e2: Tensor, e1: Tensor, e0: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        batch, _, frames, frequency_div_8 = e3.shape
        if state is None:
            emb = self.emb_gru(emb)
            emb_state = None
        else:
            emb, emb_state, offset = self.emb_gru(emb, state=state, offset=offset)
        emb = emb.view(batch, frames, frequency_div_8, -1).permute(0, 3, 1, 2)
        e3 = self.convt3(self.conv3p(e3) + emb)
        e2 = self.convt2(self.conv2p(e2) + e3)
        e1 = self.convt1(self.conv1p(e1) + e2)
        mask = self.conv0_out(self.conv0p(e0) + e1)
        if state is None:
            return mask
        return mask, emb_state if emb_state is not None else state.new_zeros(0), offset


class DfOutputReshapeMF(nn.Module):
    def __init__(self, df_order: int, df_bins: int):
        super().__init__()
        self.df_order = df_order
        self.df_bins = df_bins

    def forward(self, coefs: Tensor) -> Tensor:
        shape = list(coefs.shape)
        shape[-1] = -1
        shape.append(2)
        return coefs.view(shape).permute(0, 3, 1, 2, 4)


class DfDecoder(nn.Module):
    def __init__(self, nb_erb: int, nb_df: int, conv_ch: int, df_hidden_dim: int, emb_hidden_dim: int, df_order: int, df_num_layers: int, df_pathway_kernel_size_t: int, lin_groups: int, df_gru_skip: str = "groupedlinear", stateful: bool = False, group_linear_type: str = "einsum", point_wise_type: str = "cnn"):
        super().__init__()
        self.emb_in_dim = conv_ch * nb_erb // 4
        self.emb_dim = df_hidden_dim
        self.df_n_hidden = df_hidden_dim
        self.df_n_layers = df_num_layers
        self.df_order = df_order
        self.df_bins = nb_df
        self.df_out_ch = df_order * 2
        self.df_convp_buffer = CyclicBuffer([1, conv_ch, 1, nb_df], time_steps=df_pathway_kernel_size_t, time_dim=2)
        self.df_convp = Conv2dNormAct(conv_ch, self.df_out_ch, kernel_size=(df_pathway_kernel_size_t, 1), fstride=1, bias=False, separable=True, point_wise_type=point_wise_type)
        group_linear = GroupedLinearEinsum if group_linear_type == "einsum" else GroupedLinear
        self.df_gru = SqueezedGRU_S(self.emb_in_dim, self.emb_dim, num_layers=df_num_layers, gru_skip_op=None, linear_act_layer=partial(nn.ReLU, inplace=True), group_linear_layer=group_linear, stateful=stateful)
        if df_gru_skip == "none":
            self.df_skip = None
        elif df_gru_skip == "identity":
            if emb_hidden_dim != df_hidden_dim:
                raise ValueError("DF decoder identity skip dimensions do not match.")
            self.df_skip = nn.Identity()
        elif df_gru_skip == "groupedlinear":
            self.df_skip = group_linear(self.emb_in_dim, self.emb_dim, groups=lin_groups)
        else:
            raise ValueError(f"Unsupported DF decoder GRU skip: {df_gru_skip}.")
        self.df_out = nn.Sequential(group_linear(self.df_n_hidden, self.df_bins * self.df_out_ch, groups=lin_groups), nn.Tanh())

    def state_size(self) -> int:
        return self.df_gru.state_size() + self.df_convp_buffer.state_size()

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"DF decoder state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return torch.cat((self.df_gru.initial_state(device=device, dtype=dtype), self.df_convp_buffer.initial_state(device=device, dtype=dtype)), dim=0)

    def initial_stream_state(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> DfDecoderStreamingState:
        return (
            self.df_gru.initial_state(device=device, dtype=dtype),
            self.df_convp_buffer.initial_state(device=device, dtype=dtype),
        )

    def forward(self, emb: Tensor, c0: Tensor, state: Optional[Tensor] = None, offset: int = 0):
        batch = emb.shape[0]
        states: List[Tensor] = []
        if state is None:
            coefficients = self.df_gru(emb)
        else:
            coefficients, gru_state, offset = self.df_gru(emb, state=state, offset=offset)
            states.append(gru_state)
        if self.df_skip is not None:
            coefficients = coefficients + self.df_skip(emb)
        if state is None:
            buffered_c0 = self.df_convp_buffer(c0)
        else:
            buffered_c0, conv_state, offset = self.df_convp_buffer(c0, state=state, offset=offset)
            states.append(conv_state)
        c0 = self.df_convp(buffered_c0).permute(0, 2, 3, 1)
        frames = c0.shape[1]
        coefficients = self.df_out(coefficients)
        if coefficients.dim() == 2:
            if frames != 1:
                raise ValueError("2D DF coefficients are only valid for one frame.")
            coefficients = coefficients.unsqueeze(1)
        coefficients = coefficients.view(batch, frames, self.df_bins, self.df_out_ch) + c0
        if state is None:
            return coefficients
        return coefficients, torch.cat(states, dim=0) if states else state.new_zeros(0), offset

    def forward_stream(
        self,
        emb: Tensor,
        c0: Tensor,
        state: DfDecoderStreamingState,
    ) -> Tuple[Tensor, DfDecoderStreamingState]:
        """Run the private export path without repacking its unrelated state partitions."""

        gru_state, conv_state = state
        batch = emb.shape[0]
        coefficients, gru_state, _ = self.df_gru(emb, state=gru_state, offset=0)
        if self.df_skip is not None:
            coefficients = coefficients + self.df_skip(emb)
        buffered_c0, conv_state, _ = self.df_convp_buffer(c0, state=conv_state, offset=0)
        c0 = self.df_convp(buffered_c0).permute(0, 2, 3, 1)
        frames = c0.shape[1]
        coefficients = self.df_out(coefficients)
        if coefficients.dim() == 2:
            if frames != 1:
                raise ValueError("2D DF coefficients are only valid for one frame.")
            coefficients = coefficients.unsqueeze(1)
        coefficients = coefficients.view(batch, frames, self.df_bins, self.df_out_ch) + c0
        return coefficients, (gru_state, conv_state)


class DPDFNet(nn.Module):
    """Published 16 kHz DPDFNet architecture with the explicit streaming-state forward path."""

    def __init__(
        self,
        n_fft: int = 320,
        win_length: float = 0.02,
        hop_length: float = 0.01,
        samplerate: int = 16000,
        freq_df: int = 4800,
        nb_erb: int = 32,
        min_nb_freqs: int = 1,
        erb_to_db: bool = True,
        alpha_norm: float = 0.98,
        conv_ch: int = 64,
        conv_kernel_inp: Tuple[int, int] = (3, 3),
        conv_kernel: Tuple[int, int] = (1, 3),
        convt_kernel: Tuple[int, int] = (1, 3),
        enc_gru_dim: int = 256,
        erb_dec_gru_dim: int = 256,
        df_dec_gru_dim: int = 256,
        enc_lin_groups: int = 32,
        emb_gru_skip_enc: str = "none",
        lin_groups: int = 16,
        df_order: int = 5,
        df_pathway_kernel_size_t: int = 5,
        df_gru_skip: str = "groupedlinear",
        df_lookahead: int = 2,
        conv_lookahead: int = 2,
        enc_concat: bool = True,
        emb_num_layers: int = 2,
        df_num_layers: int = 2,
        stateful: bool = False,
        mask_method: str = "before_df",
        erb_dynamic_var: bool = False,
        norm_stateful: bool = False,
        upsample_conv_type: str = "subpixel",
        group_linear_type: str = "loop",
        point_wise_type: str = "cnn",
        separable_first_conv: bool = True,
        lsnr_min: float = -15.0,
        lsnr_max: float = 35.0,
        dprnn_num_blocks: int = 0,
    ):
        super().__init__()
        if upsample_conv_type not in {"transpose", "subpixel"}:
            raise ValueError(f"Unsupported upsample type: {upsample_conv_type}.")
        if group_linear_type not in {"einsum", "loop"}:
            raise ValueError(f"Unsupported grouped linear type: {group_linear_type}.")
        if point_wise_type not in {"cnn", "linear"}:
            raise ValueError(f"Unsupported pointwise type: {point_wise_type}.")
        self.mask_method = mask_method
        self.nb_erb = nb_erb
        self.erb_to_db = erb_to_db
        filter_bank = torch.tensor(erb_filter_banks(n_filters=nb_erb, nfft=n_fft, fs=samplerate, min_nb_freqs=min_nb_freqs), dtype=torch.float32)
        inverse_filter_bank = filter_bank.clone().t()
        filter_bank = filter_bank / filter_bank.sum(-1, keepdim=True)
        self.register_buffer("erb_fb", filter_bank.t())
        self.register_buffer("erb_inv_fb", inverse_filter_bank.t())
        window_size = int(win_length * samplerate)
        hop_size = int(hop_length * samplerate)
        self.n_fft = n_fft
        self.window_length = window_size
        self.hop_length = hop_size
        self.sample_rate = samplerate
        self.stft = CheckpointStftState(n_fft, window_size, hop_size, vorbis_window(window_size))
        self.istft = CheckpointIstftState(n_fft, window_size, hop_size, vorbis_window(window_size))
        self.istft_norm = CheckpointIstftState(n_fft, window_size, hop_size, vorbis_window(window_size))
        self.wnorm = get_wnorm(window_size, hop_size)
        if nb_erb % 8:
            raise ValueError("erb_bins must be divisible by eight.")
        self.df_lookahead = df_lookahead
        self.freq_bins = n_fft // 2 + 1
        self.nb_df = int((freq_df / (samplerate // 2)) * self.freq_bins)
        self.erb_bins = nb_erb
        self.pad_feat = nn.ConstantPad2d((0, 0, -conv_lookahead, conv_lookahead), 0.0) if conv_lookahead > 0 else nn.Identity()
        self.pad_spec = nn.ConstantPad3d((0, 0, 0, 0, -df_lookahead, df_lookahead), 0.0) if df_lookahead > 0 else nn.Identity()
        self.enc = Encoder(nb_erb, self.nb_df, conv_ch, conv_kernel_inp, conv_kernel, enc_concat, enc_gru_dim, enc_lin_groups, emb_num_layers - 1, lin_groups, emb_gru_skip_enc, stateful, group_linear_type, point_wise_type, separable_first_conv, lsnr_min, lsnr_max, dprnn_num_blocks)
        self.erb_dec = ErbDecoder(nb_erb, conv_ch, conv_kernel, convt_kernel, emb_num_layers, erb_dec_gru_dim, lin_groups, emb_gru_skip_enc, stateful, group_linear_type, upsample_conv_type, point_wise_type)
        self.mask = Mask(self.erb_inv_fb)
        self.df_order = df_order
        self.df_op = DF(self.freq_bins, self.nb_df, df_order, self.df_lookahead)
        self.df_dec = DfDecoder(nb_erb, self.nb_df, conv_ch, df_dec_gru_dim, erb_dec_gru_dim, df_order, df_num_layers, df_pathway_kernel_size_t, lin_groups, df_gru_skip, stateful, group_linear_type, "cnn")
        self.df_out_transform = DfOutputReshapeMF(self.df_order, self.nb_df)
        self.erb_norm = ErbNorm(nb_erb, alpha_norm, dynamic_var=erb_dynamic_var, stateful=norm_stateful)
        self.spec_norm = SpecNorm(self.nb_df, alpha_norm, stateful=norm_stateful)
        self._export_prepared = False

    def state_size(self) -> int:
        return self.erb_norm.state_size() + self.spec_norm.state_size() + self.enc.state_size() + self.erb_dec.state_size() + self.df_dec.state_size() + self.mask.state_size() + self.df_op.state_size()

    def initial_state(self, state: Optional[Tensor] = None, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> Tensor:
        if state is not None:
            state = state.reshape(-1)
            if state.numel() != self.state_size():
                raise ValueError(f"DPDFNet state must contain {self.state_size()} values, got {state.numel()}.")
            return state
        return torch.cat((self.erb_norm.initial_state(device=device, dtype=dtype), self.spec_norm.initial_state(device=device, dtype=dtype), self.enc.initial_state(device=device, dtype=dtype), self.erb_dec.initial_state(device=device, dtype=dtype), self.df_dec.initial_state(device=device, dtype=dtype), self.mask.initial_state(device=device, dtype=dtype), self.df_op.initial_state(device=device, dtype=dtype)), dim=0)

    def initial_stream_state(self, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> StreamingState:
        """Return the private export-state partitions in legacy flat-state order."""

        return (
            self.erb_norm.initial_state(device=device, dtype=dtype),
            self.spec_norm.initial_state(device=device, dtype=dtype),
            self.enc.initial_stream_state(device=device, dtype=dtype),
            self.erb_dec.initial_state(device=device, dtype=dtype),
            self.df_dec.initial_stream_state(device=device, dtype=dtype),
            self.mask.initial_state(device=device, dtype=dtype),
            self.df_op.initial_state(device=device, dtype=dtype),
        )

    def forward(self, spec: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        expected_state_size = self.state_size()
        if state is None:
            state = self.initial_state(device=spec.device, dtype=torch.float32)
        elif state.ndim != 1 or state.numel() != expected_state_size or state.device != spec.device or state.dtype != torch.float32:
            raise ValueError("DPDFNet requires a float32 one-dimensional state tensor matching the model state size.")
        state_outputs: List[Tensor] = []
        offset = 0
        spec, feat_erb, feat_spec, feature_state, offset = self._feature_extraction(spec, state=state, offset=offset)
        state_outputs.append(feature_state)
        feat_spec = feat_spec.permute(0, 3, 1, 2)
        e0, e1, e2, e3, emb, c0, _lsnr, encoder_state, offset = self.enc(feat_erb, feat_spec, state=state, offset=offset)
        state_outputs.append(encoder_state)
        mask, erb_decoder_state, offset = self.erb_dec(emb, e3, e2, e1, e0, state=state, offset=offset)
        state_outputs.append(erb_decoder_state)
        coefs, df_decoder_state, offset = self.df_dec(emb, c0, state=state, offset=offset)
        state_outputs.append(df_decoder_state)
        coefs = self.df_out_transform(coefs)
        if self.mask_method != "before_df":
            raise ValueError("The standalone exporter supports the published before_df masking mode only.")
        masked_spec, mask_state, offset = self.mask(spec, mask, state=state, offset=offset)
        state_outputs.append(mask_state)
        enhanced, df_state, offset = self.df_op(masked_spec, coefs, state=state, offset=offset)
        state_outputs.append(df_state)
        if offset != expected_state_size:
            raise RuntimeError(f"DPDFNet consumed {offset} state values, expected {expected_state_size}.")
        return enhanced.squeeze(1), torch.cat(state_outputs, dim=0)

    def forward_stream(self, spec: Tensor, state: StreamingState) -> Tuple[Tensor, StreamingState]:
        """Run one frame without materializing the legacy flat state between frames."""

        if len(state) != 7:
            raise ValueError(f"DPDFNet streaming state must contain 7 partitions, got {len(state)}.")
        erb_norm_state, spec_norm_state, encoder_state, erb_decoder_state, df_decoder_state, mask_state, df_state = state
        spec, feat_erb, feat_spec, erb_norm_state, spec_norm_state = self._feature_extraction_stream(
            spec,
            erb_norm_state,
            spec_norm_state,
        )
        feat_spec = feat_spec.permute(0, 3, 1, 2)
        e0, e1, e2, e3, emb, c0, _lsnr, encoder_state = self.enc.forward_stream(
            feat_erb,
            feat_spec,
            encoder_state,
        )
        mask, erb_decoder_state, erb_decoder_offset = self.erb_dec(
            emb,
            e3,
            e2,
            e1,
            e0,
            state=erb_decoder_state,
            offset=0,
        )
        coefs, df_decoder_state = self.df_dec.forward_stream(emb, c0, df_decoder_state)
        coefs = self.df_out_transform(coefs)
        if self.mask_method != "before_df":
            raise ValueError("The standalone exporter supports the published before_df masking mode only.")
        masked_spec, mask_state, mask_offset = self.mask(spec, mask, state=mask_state, offset=0)
        enhanced, df_state, df_offset = self.df_op(masked_spec, coefs, state=df_state, offset=0)
        return enhanced.squeeze(1), (
            erb_norm_state,
            spec_norm_state,
            encoder_state,
            erb_decoder_state,
            df_decoder_state,
            mask_state,
            df_state,
        )

    def _feature_extraction(self, spec: Tensor, state: Tensor, offset: int):
        feat_erb = get_pow(spec) @ self.erb_fb
        if self.erb_to_db:
            feat_erb = to_db(feat_erb)
        feat_spec = spec[..., :self.nb_df, :]
        feat_erb, erb_state, offset = self.erb_norm(feat_erb, state=state, offset=offset)
        feat_spec, spec_state, offset = self.spec_norm(feat_spec, state=state, offset=offset)
        return as_real(spec.unsqueeze(1)), feat_erb.unsqueeze(1), feat_spec, torch.cat((erb_state, spec_state), dim=0), offset

    def _feature_extraction_stream(self, spec: Tensor, erb_state: Tensor, spec_state: Tensor):
        feat_erb = get_pow(spec) @ self.erb_fb
        if self.erb_to_db:
            feat_erb = to_db(feat_erb)
        feat_spec = spec[..., :self.nb_df, :]
        feat_erb, erb_state, erb_offset = self.erb_norm(feat_erb, state=erb_state, offset=0)
        feat_spec, spec_state, spec_offset = self.spec_norm(feat_spec, state=spec_state, offset=0)
        return as_real(spec.unsqueeze(1)), feat_erb.unsqueeze(1), feat_spec, erb_state, spec_state

    def prepare_for_export_(self):
        if self._export_prepared:
            return 0, 0, 0, 0
        grouped_linear = convert_grouped_linear_to_einsum(self) if FUSE_GROUPED_LINEAR else 0
        grouped_convolution = fuse_grouped_convolutions_for_export_(self) if FUSE_GROUPED_CONVOLUTIONS else 0
        subpixel_convolution = fuse_subpixel_convolutions_for_export_(self) if FUSE_SUBPIXEL_CONVOLUTIONS else 0
        batch_norm = fuse_batch_norms_for_export_(self) if FUSE_BATCH_NORMALIZATION else 0
        self._export_prepared = True
        return grouped_linear, grouped_convolution, subpixel_convolution, batch_norm


class StatefulSequenceEMA(nn.Module):
    """Causal exponential moving average with a zero-initialized delta state."""

    def __init__(self, alpha: float, initial_offset: Tensor, frame_count: int, dynamic_axes: bool):
        super().__init__()
        if not 0.0 <= alpha < 1.0 or frame_count < 1:
            raise ValueError("StatefulSequenceEMA requires 0 <= alpha < 1 and frame_count >= 1.")
        self.alpha = float(alpha)
        self.one_minus_alpha = float(1.0 - alpha)
        self.frame_count = int(frame_count)
        self.dynamic_axes = bool(dynamic_axes)
        self.register_buffer("initial_offset", initial_offset.detach().clone().float())
        self.register_buffer("alpha_tensor", torch.tensor(self.alpha, dtype=torch.float32), persistent=False)
        if not self.dynamic_axes and self.frame_count > 8:
            indices = torch.arange(self.frame_count, dtype=torch.float32)
            lag = indices[:, None] - indices[None, :]
            coefficients = torch.where(
                lag >= 0,
                self.one_minus_alpha * torch.pow(torch.tensor(self.alpha, dtype=torch.float32), lag),
                torch.zeros_like(lag),
            )
            self.register_buffer("coefficients", coefficients.unsqueeze(0))
            self.register_buffer(
                "initial_decay",
                torch.pow(torch.tensor(self.alpha, dtype=torch.float32), indices + 1.0).view(1, self.frame_count, 1),
            )

    def evaluate(self, inputs: Tensor, delta_state: Tensor, initial_offset: Tensor) -> Tuple[Tensor, Tensor]:
        previous = initial_offset + delta_state
        if not self.dynamic_axes and self.frame_count == 1:
            mean = self.alpha * previous + self.one_minus_alpha * inputs
            return mean, mean - initial_offset
        if not self.dynamic_axes and self.frame_count <= 8:
            frames: List[Tensor] = []
            running = previous
            for frame_index in range(self.frame_count):
                running = self.alpha * running + self.one_minus_alpha * inputs.narrow(1, frame_index, 1)
                frames.append(running)
            sequence = torch.cat(frames, dim=1)
            return sequence, running - initial_offset
        if self.dynamic_axes:
            frame_len = inputs.shape[1]
            indices = torch.arange(frame_len, device=inputs.device, dtype=torch.float32)
            lag = indices[:, None] - indices[None, :]
            alpha_t = self.alpha_tensor
            coefficients = torch.where(
                lag >= 0,
                self.one_minus_alpha * torch.pow(alpha_t, lag),
                torch.zeros_like(lag),
            ).unsqueeze(0)
            initial_decay = torch.pow(alpha_t, indices + 1.0).view(1, -1, 1)
        else:
            coefficients = self.coefficients
            initial_decay = self.initial_decay
        sequence = torch.bmm(coefficients, inputs) + initial_decay * previous
        next_delta = sequence[:, -1:, :] - initial_offset
        return sequence, next_delta

    def forward(self, inputs: Tensor, delta_state: Tensor) -> Tuple[Tensor, Tensor]:
        return self.evaluate(inputs, delta_state, self.initial_offset)


class StatefulGRULayer(nn.Module):
    """Single-layer sequence-first GRU backed by explicit [1, batch, hidden] state I/O."""

    def __init__(self, cell: GRUCellInternalState):
        super().__init__()
        input_size = cell.grucell.input_size
        hidden_size = cell.grucell.hidden_size
        self.batch_size = cell.batch_size
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=False)
        with torch.no_grad():
            self.gru.weight_ih_l0.copy_(cell.grucell.weight_ih)
            self.gru.weight_hh_l0.copy_(cell.grucell.weight_hh)
            self.gru.bias_ih_l0.copy_(cell.grucell.bias_ih)
            self.gru.bias_hh_l0.copy_(cell.grucell.bias_hh)

    def forward(self, inputs_tbc: Tensor, hidden_in: Tensor) -> Tuple[Tensor, Tensor]:
        return self.gru(inputs_tbc, hidden_in)


class StatefulSqueezedGRU(nn.Module):
    """Sequence-first streaming SqueezedGRU_S with per-layer [1, 1, hidden] states."""

    def __init__(self, source: SqueezedGRU_S):
        super().__init__()
        self.input_size = source.input_size
        self.hidden_size = source.hidden_size
        self.linear_in = source.linear_in
        self.layers = nn.ModuleList(StatefulGRULayer(cell) for cell in source.gru)
        self.linear_out = source.linear_out
        self.gru_skip = source.gru_skip

    def run_recurrent(
        self,
        hidden_t1c: Tensor,
        layer_states: List[Tensor],
    ) -> Tuple[Tensor, List[Tensor]]:
        hidden = hidden_t1c
        next_states: List[Tensor] = []
        for layer, state_in in zip(self.layers, layer_states):
            hidden, state_out = layer(hidden, state_in)
            next_states.append(state_out)
        return hidden, next_states

    def forward(
        self,
        inputs_1tc: Tensor,
        layer_states: List[Tensor],
        frame_dim: int,
    ) -> Tuple[Tensor, List[Tensor]]:
        x_t1c = inputs_1tc.reshape(frame_dim, 1, self.input_size)
        hidden = self.linear_in(x_t1c)
        hidden, next_states = self.run_recurrent(hidden, layer_states)
        output = self.linear_out(hidden)
        if self.gru_skip is not None:
            output = output + self.gru_skip(x_t1c)
        return output.reshape(1, frame_dim, output.shape[-1]), next_states


class StatefulDPRNNBlock(nn.Module):
    """Sequence-first DPRNN block operating in 3D [T, F, C] without 4D NCHW round-trips."""

    def __init__(self, source: DPRNNBlock, inter_gru: StatefulGRULayer, dynamic_axes: bool):
        super().__init__()
        hidden_dim = source.hidden_dim
        self.num_feat = source.num_feat
        self.hidden_dim = hidden_dim
        self.dynamic_axes = bool(dynamic_axes)
        self.intra_gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=1,
            batch_first=False,
            bidirectional=True,
        )
        with torch.no_grad():
            for attr in (
                "weight_ih_l0",
                "weight_hh_l0",
                "bias_ih_l0",
                "bias_hh_l0",
                "weight_ih_l0_reverse",
                "weight_hh_l0_reverse",
                "bias_ih_l0_reverse",
                "bias_hh_l0_reverse",
            ):
                getattr(self.intra_gru, attr).copy_(getattr(source.intra_gru, attr))
        self.fc_intra = source.fc_intra
        self.ln_intra = source.ln_intra
        self.inter_gru = inter_gru
        self.fc_inter = source.fc_inter
        self.ln_inter = source.ln_inter

    def forward(
        self,
        inputs_tfc: Tensor,
        state_in: Tensor,
        intra_zero_h: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        intra_in = inputs_tfc.transpose(0, 1)
        if intra_zero_h is None:
            intra_out, _ = self.intra_gru(intra_in)
        else:
            intra_out, _ = self.intra_gru(intra_in, intra_zero_h)
        # Project 2*C -> C on [F, T, 2*C] before transposing back to [T, F, C] to halve memory traffic.
        intra_proj = self.ln_intra(self.fc_intra(intra_out))
        residual = inputs_tfc + intra_proj.transpose(0, 1)

        inter_out, state_out = self.inter_gru(residual, state_in)
        inter_proj = self.ln_inter(self.fc_inter(inter_out))
        return residual + inter_proj, state_out


class StatefulDPRNN(nn.Module):
    """Stateful dual-path RNN evaluated across T streaming frames in a persistent 3D [T, F, C] layout."""

    def __init__(self, source: DPRNN, frame_count: int, dynamic_axes: bool):
        super().__init__()
        if not source.blocks:
            raise ValueError("StatefulDPRNN requires at least one DPRNN block.")
        self.input_proj = source.input_proj
        self.output_proj = source.output_proj
        self.inter_grus = nn.ModuleList(StatefulGRULayer(block.inter_gru) for block in source.blocks)
        self.stream_blocks = nn.ModuleList(
            StatefulDPRNNBlock(block, inter_gru, dynamic_axes)
            for block, inter_gru in zip(source.blocks, self.inter_grus)
        )
        self.frame_count = int(frame_count)
        self.dynamic_axes = bool(dynamic_axes)
        self.num_feat = source.blocks[0].num_feat
        self.hidden_dim = source.blocks[0].hidden_dim
        if not self.dynamic_axes:
            self.register_buffer(
                "intra_zero_h",
                torch.zeros(2, self.frame_count, self.hidden_dim, dtype=torch.float32),
                persistent=False,
            )

    def forward_flat(self, inputs: Tensor, states: List[Tensor]) -> Tuple[Tensor, List[Tensor]]:
        projected = self.input_proj(inputs)
        frame_dim = -1 if self.dynamic_axes else self.frame_count
        x_tfc = projected.reshape(self.hidden_dim, frame_dim, self.num_feat).permute(1, 2, 0)
        intra_zero_h = None if self.dynamic_axes else self.intra_zero_h
        next_states: List[Tensor] = []
        for block, state_in in zip(self.stream_blocks, states):
            x_tfc, state_out = block(x_tfc, state_in, intra_zero_h)
            next_states.append(state_out)
        if not isinstance(self.output_proj, nn.Identity):
            out_nchw = self.output_proj(x_tfc.permute(2, 0, 1).unsqueeze(0))
            return out_nchw.permute(0, 2, 3, 1).reshape(frame_dim, -1), next_states
        return x_tfc.reshape(frame_dim, self.num_feat * self.hidden_dim), next_states

    def forward(self, inputs: Tensor, states: List[Tensor]) -> Tuple[Tensor, List[Tensor]]:
        projected = self.input_proj(inputs)
        frame_dim = -1 if self.dynamic_axes else self.frame_count
        x_tfc = projected.reshape(self.hidden_dim, frame_dim, self.num_feat).permute(1, 2, 0)
        intra_zero_h = None if self.dynamic_axes else self.intra_zero_h
        next_states: List[Tensor] = []
        for block, state_in in zip(self.stream_blocks, states):
            x_tfc, state_out = block(x_tfc, state_in, intra_zero_h)
            next_states.append(state_out)
        out_nchw = x_tfc.permute(2, 0, 1).unsqueeze(0)
        return self.output_proj(out_nchw), next_states


def _build_fused_input_conv2d(seq: nn.Sequential) -> Optional[nn.Sequential]:
    """Collapse a linear grouped Conv2d + 1x1 pointwise Conv2d pair when groups=1 reduces MACs."""

    layers = list(seq)
    conv_layers = [(idx, layer) for idx, layer in enumerate(layers) if isinstance(layer, nn.Conv2d)]
    if len(conv_layers) != 2:
        return None
    (dw_idx, dw), (pw_idx, pw) = conv_layers
    if any(not isinstance(layer, nn.Identity) for layer in layers[:dw_idx]):
        return None
    if any(not isinstance(layer, nn.Identity) for layer in layers[dw_idx + 1 : pw_idx]):
        return None
    if dw.groups <= 1 or pw.groups != 1 or pw.kernel_size != (1, 1):
        return None
    if dw.in_channels * pw.out_channels > (dw.in_channels // dw.groups) * dw.out_channels + dw.out_channels * pw.out_channels:
        return None
    fused = nn.Conv2d(
        dw.in_channels,
        pw.out_channels,
        kernel_size=dw.kernel_size,
        stride=dw.stride,
        padding=dw.padding,
        dilation=dw.dilation,
        groups=1,
        bias=True,
        device=dw.weight.device,
        dtype=dw.weight.dtype,
    )
    in_per_group = dw.in_channels // dw.groups
    out_per_group = dw.out_channels // dw.groups
    with torch.no_grad():
        expanded_dw = torch.zeros(
            dw.out_channels,
            dw.in_channels,
            *dw.kernel_size,
            device=dw.weight.device,
            dtype=dw.weight.dtype,
        )
        for group_idx in range(dw.groups):
            out_slice = slice(group_idx * out_per_group, (group_idx + 1) * out_per_group)
            in_slice = slice(group_idx * in_per_group, (group_idx + 1) * in_per_group)
            expanded_dw[out_slice, in_slice] = dw.weight[out_slice]
        pw_matrix = pw.weight.squeeze(-1).squeeze(-1)
        fused.weight.copy_(torch.einsum("oi,icxy->ocxy", pw_matrix, expanded_dw))
        dw_bias = dw.bias if dw.bias is not None else torch.zeros(dw.out_channels, device=dw.weight.device, dtype=dw.weight.dtype)
        pw_bias = pw.bias if pw.bias is not None else torch.zeros(pw.out_channels, device=pw.weight.device, dtype=pw.weight.dtype)
        fused.bias.copy_(pw_matrix @ dw_bias + pw_bias)
    tail = [layer for layer in layers[pw_idx + 1 :] if not isinstance(layer, nn.Identity)]
    return nn.Sequential(fused.eval(), *tail).eval()


def _build_reordered_df_convp(seq: nn.Sequential, channel_perm: Tensor) -> nn.Sequential:
    """Clone df_convp with output channels permuted from interleaved (r,i) to split (r..., i...)."""

    layers: List[nn.Module] = []
    last_conv_index = max(idx for idx, layer in enumerate(seq) if isinstance(layer, nn.Conv2d))
    for idx, layer in enumerate(seq):
        if isinstance(layer, nn.Identity):
            continue
        if idx == last_conv_index and isinstance(layer, nn.Conv2d):
            cloned = nn.Conv2d(
                layer.in_channels,
                layer.out_channels,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                dilation=layer.dilation,
                groups=layer.groups,
                bias=layer.bias is not None,
                device=layer.weight.device,
                dtype=layer.weight.dtype,
            )
            with torch.no_grad():
                if layer.groups == 1:
                    cloned.weight.copy_(layer.weight[channel_perm])
                else:
                    raise ValueError("Cannot permute grouped final Conv2d in df_convp.")
                if cloned.bias is not None and layer.bias is not None:
                    cloned.bias.copy_(layer.bias[channel_perm])
            layers.append(cloned.eval())
        elif isinstance(layer, nn.BatchNorm2d):
            cloned_bn = nn.BatchNorm2d(
                layer.num_features,
                eps=layer.eps,
                momentum=layer.momentum,
                affine=layer.affine,
                track_running_stats=layer.track_running_stats,
                device=layer.weight.device if layer.weight is not None else None,
                dtype=layer.weight.dtype if layer.weight is not None else None,
            )
            with torch.no_grad():
                if layer.weight is not None:
                    cloned_bn.weight.copy_(layer.weight[channel_perm])
                if layer.bias is not None:
                    cloned_bn.bias.copy_(layer.bias[channel_perm])
                if layer.running_mean is not None:
                    cloned_bn.running_mean.copy_(layer.running_mean[channel_perm])
                if layer.running_var is not None:
                    cloned_bn.running_var.copy_(layer.running_var[channel_perm])
            layers.append(cloned_bn.eval())
        else:
            layers.append(layer)
    return nn.Sequential(*layers).eval()


def build_streaming_audio_transforms(model: DPDFNet) -> tuple[STFT_Process, STFT_Process]:
    """Build causal Conv1d STFT and ConvTranspose1d ISTFT with wnorm/inv_wnorm fused into kernels."""

    if (model.n_fft, model.window_length, model.hop_length) != (NFFT, WINDOW_LENGTH, HOP_LENGTH):
        raise ValueError(
            "STFT_Process constants must match the embedded DPDFNet framing: "
            f"model={(model.n_fft, model.window_length, model.hop_length)}, "
            f"export={(NFFT, WINDOW_LENGTH, HOP_LENGTH)}."
        )
    stft_model = STFT_Process(
        model_type="stft_B",
        n_fft=model.n_fft,
        win_length=model.window_length,
        hop_len=model.hop_length,
        max_frames=0,
        window_type=WINDOW_TYPE,
        center_pad=False,
        pad_mode=PAD_MODE,
        input_scale=float(model.wnorm),
    ).eval()
    istft_model = STFT_Process(
        model_type="istft_B",
        n_fft=model.n_fft,
        win_length=model.window_length,
        hop_len=model.hop_length,
        max_frames=0,
        window_type=WINDOW_TYPE,
        center_pad=False,
        pad_mode=PAD_MODE,
        output_scale=1.0 / float(model.wnorm),
    ).eval()
    return stft_model, istft_model


class DPDFNet_STREAM_AUDIO(nn.Module):
    """End-to-end true causal streaming waveform DPDFNet with zero-initialized explicit state I/O."""

    def __init__(
        self,
        dpdfnet: DPDFNet,
        stft_model: STFT_Process,
        istft_model: STFT_Process,
        *,
        in_sample_rate: int,
        out_sample_rate: int,
        model_sample_rate: int,
        chunk_hops: int,
        dynamic_axes: bool,
        input_is_integer: bool,
        output_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if min(in_sample_rate, out_sample_rate, model_sample_rate, chunk_hops) < 1:
            raise ValueError("DPDFNet streaming dimensions and sample rates must be positive.")
        if dpdfnet.mask_method != "before_df":
            raise ValueError("DPDFNet_STREAM_AUDIO supports the published before_df masking mode only.")

        self.dpdfnet = dpdfnet
        self.chunk_hops = int(chunk_hops)
        self.dynamic_axes = bool(dynamic_axes)
        self.single_static_frame = not self.dynamic_axes and self.chunk_hops == 1
        self.in_sample_rate = int(in_sample_rate)
        self.out_sample_rate = int(out_sample_rate)
        self.model_sample_rate = int(model_sample_rate)
        self.win_len = dpdfnet.window_length
        self.hop_len = dpdfnet.hop_length
        self.overlap_len = self.win_len - self.hop_len
        self.freq_bins = dpdfnet.freq_bins
        self.nb_df = dpdfnet.nb_df
        self.high_bins = self.freq_bins - self.nb_df
        self.nb_erb = dpdfnet.nb_erb
        self.df_order = dpdfnet.df_order
        self.df_out_ch = dpdfnet.df_dec.df_out_ch

        self.input_hop_len = (self.in_sample_rate * self.hop_len) // self.model_sample_rate
        self.output_hop_len = (self.out_sample_rate * self.hop_len) // self.model_sample_rate
        self.model_chunk_samples = self.chunk_hops * self.hop_len
        self.output_chunk_samples = self.chunk_hops * self.output_hop_len
        in_gcd = math.gcd(self.hop_len, self.input_hop_len)
        out_gcd = math.gcd(self.output_hop_len, self.hop_len)
        self._in_scale_num = self.hop_len // in_gcd
        self._in_scale_den = self.input_hop_len // in_gcd
        self._out_scale_num = self.output_hop_len // out_gcd
        self._out_scale_den = self.hop_len // out_gcd

        self.input_is_integer = bool(input_is_integer)
        self.output_is_integer = output_dtype == torch.int16
        self.output_is_float32 = output_dtype == torch.float32
        self.resample_before_centering = self.in_sample_rate > self.model_sample_rate
        self.resample_after_centering = self.in_sample_rate < self.model_sample_rate
        self.output_resample_before_pcm = self.out_sample_rate < self.model_sample_rate
        self.output_resample_after_pcm = self.out_sample_rate > self.model_sample_rate

        self.register_buffer("stft_kernel", stft_model.stft_kernel.detach().clone())
        self.register_buffer("istft_kernel", istft_model.inverse_kernel.detach().clone())

        encoder = dpdfnet.enc
        erb_decoder = dpdfnet.erb_dec
        df_decoder = dpdfnet.df_dec
        if not isinstance(encoder.erb_conv0_buffer, CyclicBuffer) or not isinstance(
            encoder.df_conv0_buffer, CyclicBuffer
        ):
            raise ValueError("DPDFNet_STREAM_AUDIO requires checkpoint causal encoder buffers.")
        if not isinstance(df_decoder.df_convp_buffer, CyclicBuffer):
            raise ValueError("DPDFNet_STREAM_AUDIO requires the checkpoint DF convolution buffer.")
        if not isinstance(dpdfnet.mask.spec_buffer, CyclicBuffer):
            raise ValueError("DPDFNet_STREAM_AUDIO requires the checkpoint mask buffer.")
        if not isinstance(dpdfnet.df_op.coefs_buffer, CyclicBuffer) or not isinstance(
            dpdfnet.df_op.spec_buffer, CyclicBuffer
        ):
            raise ValueError("DPDFNet_STREAM_AUDIO requires checkpoint deep-filter buffers.")

        self.erb_conv0_history = encoder.erb_conv0_buffer.time_steps - 1
        self.df_conv0_history = encoder.df_conv0_buffer.time_steps - 1
        self.df_convp_history = df_decoder.df_convp_buffer.time_steps - 1
        self.df_convp_channels = df_decoder.df_convp_buffer.shape_tf[2]
        self.mask_delay_frames = dpdfnet.mask.spec_buffer.delay_frames
        self.coefs_delay_frames = dpdfnet.df_op.coefs_buffer.delay_frames
        self.df_low_history = dpdfnet.df_op.spec_buffer.time_steps - 1
        self.df_high_delay = dpdfnet.df_order // 2

        # Precompute fused ERB log/normalization constants and share identical EMA decay schedules.
        self.erb_inv_norm_scale = float(1.0 / 40.0)
        self.erb_log_norm_scale = float(10.0 / (40.0 * math.log(10.0)))
        erb_mu0_scaled = dpdfnet.erb_norm.mu0.detach().clone().float() * self.erb_inv_norm_scale
        self.erb_ema = StatefulSequenceEMA(
            dpdfnet.erb_norm.alpha,
            erb_mu0_scaled,
            self.chunk_hops,
            self.dynamic_axes,
        )
        self._share_ema_schedule = float(dpdfnet.erb_norm.alpha) == float(dpdfnet.spec_norm.alpha)
        if self._share_ema_schedule:
            self.register_buffer("spec_s0", dpdfnet.spec_norm.s0.detach().clone().float())
            self.spec_ema = None
        else:
            self.spec_ema = StatefulSequenceEMA(
                dpdfnet.spec_norm.alpha,
                dpdfnet.spec_norm.s0,
                self.chunk_hops,
                self.dynamic_axes,
            )

        # Collapse df_conv0 linear grouped+pointwise pair on an export-local module (preserving reference oracle).
        fused_df_conv0 = _build_fused_input_conv2d(encoder.df_conv0) if FUSE_GROUPED_CONVOLUTIONS else None
        self.stream_df_conv0: nn.Module = fused_df_conv0 if fused_df_conv0 is not None else encoder.df_conv0

        # Reorder DF coefficient channels from interleaved [r0,i0,...,rK,iK] to split [r0..rK, i0..iK] at init time.
        df_perm = torch.cat(
            (
                torch.arange(0, self.df_out_ch, 2, dtype=torch.long),
                torch.arange(1, self.df_out_ch, 2, dtype=torch.long),
            ),
            dim=0,
        )
        self.stream_df_convp = _build_reordered_df_convp(df_decoder.df_convp, df_perm)
        df_out_first = df_decoder.df_out[0]
        if isinstance(df_out_first, GroupedLinearEinsum) and (self.nb_df * self.df_out_ch) % df_out_first.groups == 0:
            bins_per_group = self.nb_df // df_out_first.groups
            reordered_df_out = GroupedLinearEinsum(
                df_out_first.input_size,
                df_out_first.hidden_size,
                df_out_first.groups,
            )
            with torch.no_grad():
                w_perm = (
                    df_out_first.weight.detach()
                    .reshape(df_out_first.groups, df_out_first.ws, bins_per_group, self.df_out_ch)[:, :, :, df_perm]
                    .reshape_as(df_out_first.weight)
                )
                b_perm = (
                    df_out_first.bias.detach()
                    .reshape(self.nb_df, self.df_out_ch)[:, df_perm]
                    .reshape_as(df_out_first.bias)
                )
                reordered_df_out.weight.copy_(w_perm)
                reordered_df_out.bias.copy_(b_perm)
            self.stream_df_out_gl: Optional[GroupedLinearEinsum] = reordered_df_out.eval()
            self.register_buffer("_df_perm_index", torch.empty(0, dtype=torch.long), persistent=False)
        else:
            self.stream_df_out_gl = None
            self.register_buffer("_df_perm_index", df_perm, persistent=False)

        # Depthwise one-hot shift kernel [2 * df_order, 1, df_order, 1] extracting all causal DF taps in one Conv2d.
        tap_kernel = torch.zeros(self.df_out_ch, 1, self.df_order, 1, dtype=torch.float32)
        for tap_idx in range(self.df_order):
            tap_kernel[tap_idx, 0, tap_idx, 0] = 1.0
            tap_kernel[self.df_order + tap_idx, 0, tap_idx, 0] = 1.0
        self.register_buffer("df_tap_kernel", tap_kernel)

        self.has_dprnn = isinstance(encoder.dprnn_erb, DPRNN) and len(encoder.dprnn_erb.blocks) > 0
        self.num_dprnn = len(encoder.dprnn_erb.blocks) if self.has_dprnn else 0
        if self.has_dprnn:
            self.erb_dprnn = StatefulDPRNN(encoder.dprnn_erb, self.chunk_hops, self.dynamic_axes)
            self.df_dprnn = StatefulDPRNN(encoder.dprnn_df, self.chunk_hops, self.dynamic_axes)
        else:
            self.erb_dprnn = None
            self.df_dprnn = None

        self.enc_emb_gru = StatefulSqueezedGRU(encoder.emb_gru)
        self.erb_dec_gru = StatefulSqueezedGRU(erb_decoder.emb_gru)
        self.df_dec_gru = StatefulSqueezedGRU(df_decoder.df_gru)

        # Fuse parallel GroupedLinearEinsum projections sharing `emb` with identical group count (erb_dec_in + df_skip).
        erb_in_first = erb_decoder.emb_gru.linear_in[0]
        df_skip_mod = df_decoder.df_skip
        if (
            isinstance(erb_in_first, GroupedLinearEinsum)
            and isinstance(df_skip_mod, GroupedLinearEinsum)
            and erb_in_first.groups == df_skip_mod.groups
            and erb_in_first.input_size == df_skip_mod.input_size
        ):
            self._fuse_emb_erb_and_skip = True
            self._emb_fused_groups = erb_in_first.groups
            self._emb_fused_ws = erb_in_first.ws
            self._erb_in_per_group = erb_in_first.hidden_size // erb_in_first.groups
            self._df_skip_per_group = df_skip_mod.hidden_size // df_skip_mod.groups
            fused_out_per_group = self._erb_in_per_group + self._df_skip_per_group
            self.register_buffer(
                "emb_fused_weight",
                torch.cat((erb_in_first.weight.detach(), df_skip_mod.weight.detach()), dim=-1).contiguous(),
            )
            self.register_buffer(
                "emb_fused_bias",
                torch.cat(
                    (
                        erb_in_first.bias.detach().reshape(self._emb_fused_groups, self._erb_in_per_group),
                        df_skip_mod.bias.detach().reshape(self._emb_fused_groups, self._df_skip_per_group),
                    ),
                    dim=-1,
                )
                .reshape(1, self._emb_fused_groups, fused_out_per_group)
                .contiguous(),
            )
        else:
            self._fuse_emb_erb_and_skip = False

        self._state_specs: Tuple[StateSpec, ...] = self._build_state_specs()

    def _build_state_specs(self) -> Tuple[StateSpec, ...]:
        specs: List[StateSpec] = [
            ("stft_cache", (1, 1, self.overlap_len)),
            ("ola_cache", (1, 1, self.overlap_len)),
            ("erb_norm_cache", (1, 1, self.nb_erb)),
            ("spec_norm_cache", (1, 1, self.nb_df)),
            ("erb_conv0_cache", (1, 1, self.erb_conv0_history, self.nb_erb)),
            ("df_conv0_cache", (1, 2, self.df_conv0_history, self.nb_df)),
            ("df_convp_cache", (1, self.df_convp_channels, self.df_convp_history, self.nb_df)),
            ("mask_delay_cache", (1, 2, self.mask_delay_frames, self.freq_bins)),
            ("coefs_delay_cache", (1, self.df_out_ch, self.coefs_delay_frames, self.nb_df)),
            ("df_low_cache", (1, 2, self.df_low_history, self.nb_df)),
            ("df_high_cache", (1, 2, self.df_high_delay, self.high_bins)),
        ]
        for layer_index, layer in enumerate(self.enc_emb_gru.layers):
            specs.append((f"enc_emb_gru_h_{layer_index}", (1, layer.batch_size, layer.hidden_size)))
        for layer_index, layer in enumerate(self.erb_dec_gru.layers):
            specs.append((f"erb_dec_gru_h_{layer_index}", (1, layer.batch_size, layer.hidden_size)))
        for layer_index, layer in enumerate(self.df_dec_gru.layers):
            specs.append((f"df_dec_gru_h_{layer_index}", (1, layer.batch_size, layer.hidden_size)))
        if self.erb_dprnn is not None:
            for block_index, layer in enumerate(self.erb_dprnn.inter_grus):
                specs.append((f"erb_dprnn_h_{block_index}", (1, layer.batch_size, layer.hidden_size)))
        if self.df_dprnn is not None:
            for block_index, layer in enumerate(self.df_dprnn.inter_grus):
                specs.append((f"df_dprnn_h_{block_index}", (1, layer.batch_size, layer.hidden_size)))
        return tuple(specs)

    def state_specs(self) -> Tuple[StateSpec, ...]:
        return self._state_specs

    def initial_states(
        self,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[Tensor, ...]:
        return tuple(torch.zeros(shape, dtype=dtype, device=device) for _, shape in self._state_specs)

    @staticmethod
    def _resample(audio: Tensor, output_length: int | Tensor) -> Tensor:
        return torch.nn.functional.interpolate(
            audio,
            size=output_length,
            mode="linear",
            align_corners=False,
        )

    def _scaled_length(self, length: int | Tensor, num: int, den: int) -> int | Tensor:
        if num == den:
            return length
        scaled = length * num if num != 1 else length
        return scaled // den if den != 1 else scaled

    @staticmethod
    def _shift_time_cache(
        cache: Tensor,
        current: Tensor,
        history_len: int,
        time_dim: int,
        static_frames: int,
        dynamic_axes: bool,
        need_delayed: bool,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor]:
        full = torch.cat((cache, current), dim=time_dim)
        if dynamic_axes:
            cur_frames = current.shape[time_dim]
            if need_delayed:
                delay_slices = [slice(None)] * full.ndim
                delay_slices[time_dim] = slice(0, cur_frames)
                delayed = full[tuple(delay_slices)]
            else:
                delayed = None
            next_slices = [slice(None)] * full.ndim
            next_slices[time_dim] = slice(-history_len, None)
            next_cache = full[tuple(next_slices)]
            return full, delayed, next_cache

        delayed = full.narrow(time_dim, 0, static_frames) if need_delayed else None
        if static_frames == history_len:
            next_cache = current
        elif static_frames > history_len:
            next_cache = current.narrow(time_dim, static_frames - history_len, history_len)
        else:
            next_cache = full.narrow(time_dim, static_frames, history_len)
        return full, delayed, next_cache

    def _preprocess_audio(self, noisy_audio: Tensor) -> Tensor:
        audio = noisy_audio if noisy_audio.dtype == torch.float32 else noisy_audio.float()
        if self.resample_before_centering:
            target_len = (
                self._scaled_length(audio.shape[-1], self._in_scale_num, self._in_scale_den)
                if self.dynamic_axes
                else self.model_chunk_samples
            )
            audio = self._resample(audio, target_len)
        if self.input_is_integer:
            audio = audio * INV_INT16
        if self.resample_after_centering:
            target_len = (
                self._scaled_length(audio.shape[-1], self._in_scale_num, self._in_scale_den)
                if self.dynamic_axes
                else self.model_chunk_samples
            )
            audio = self._resample(audio, target_len)
        return audio

    def _postprocess_audio(self, denoised_model_audio: Tensor) -> Tensor:
        audio = denoised_model_audio
        if self.output_resample_before_pcm:
            target_len = (
                self._scaled_length(audio.shape[-1], self._out_scale_num, self._out_scale_den)
                if self.dynamic_axes
                else self.output_chunk_samples
            )
            audio = self._resample(audio, target_len)
        if self.output_is_integer:
            audio = audio * 32767.0
        if self.output_resample_after_pcm:
            target_len = (
                self._scaled_length(audio.shape[-1], self._out_scale_num, self._out_scale_den)
                if self.dynamic_axes
                else self.output_chunk_samples
            )
            audio = self._resample(audio, target_len)
        if self.output_is_integer:
            return audio.clamp(min=-32768.0, max=32767.0).to(torch.int16)
        if self.output_is_float32:
            return audio
        return audio.to(torch.float16)

    def _project_grouped(
        self,
        seq_or_gl: nn.Module,
        inputs: Tensor,
        out_shape: Tuple[int, ...],
        bias_shape: Tuple[int, ...],
    ) -> Tensor:
        if isinstance(seq_or_gl, nn.Sequential) and len(seq_or_gl) >= 1 and isinstance(seq_or_gl[0], GroupedLinearEinsum):
            projected = seq_or_gl[0].forward_shaped(
                inputs,
                out_shape,
                bias_shape,
                single_frame_bmm=self.single_static_frame,
            )
            for act in seq_or_gl[1:]:
                if not isinstance(act, nn.Identity):
                    projected = act(projected)
            return projected
        if isinstance(seq_or_gl, GroupedLinearEinsum):
            return seq_or_gl.forward_shaped(
                inputs,
                out_shape,
                bias_shape,
                single_frame_bmm=self.single_static_frame,
            )
        return seq_or_gl(inputs).reshape(out_shape)

    def forward(self, noisy_audio: Tensor, *states: Tensor) -> Tuple[Tensor, ...]:
        if len(states) != len(self._state_specs):
            raise ValueError(f"Expected {len(self._state_specs)} state tensors, got {len(states)}.")

        (
            stft_cache,
            ola_cache,
            erb_norm_cache,
            spec_norm_cache,
            erb_conv0_cache,
            df_conv0_cache,
            df_convp_cache,
            mask_delay_cache,
            coefs_delay_cache,
            df_low_cache,
            df_high_cache,
        ) = states[:11]
        cursor = 11
        n_enc_gru = len(self.enc_emb_gru.layers)
        n_erb_gru = len(self.erb_dec_gru.layers)
        n_df_gru = len(self.df_dec_gru.layers)
        enc_emb_gru_h = list(states[cursor : cursor + n_enc_gru])
        cursor += n_enc_gru
        erb_dec_gru_h = list(states[cursor : cursor + n_erb_gru])
        cursor += n_erb_gru
        df_dec_gru_h = list(states[cursor : cursor + n_df_gru])
        cursor += n_df_gru
        erb_dprnn_h = list(states[cursor : cursor + self.num_dprnn])
        cursor += self.num_dprnn
        df_dprnn_h = list(states[cursor : cursor + self.num_dprnn])

        audio = self._preprocess_audio(noisy_audio)
        stft_in = torch.cat((stft_cache, audio), dim=-1)
        if self.dynamic_axes:
            next_stft_cache = stft_in[..., -self.overlap_len :]
            frame_dim = -1
        else:
            if self.model_chunk_samples == self.overlap_len:
                next_stft_cache = audio
            elif self.model_chunk_samples > self.overlap_len:
                next_stft_cache = audio.narrow(2, self.model_chunk_samples - self.overlap_len, self.overlap_len)
            else:
                next_stft_cache = stft_in.narrow(2, self.model_chunk_samples, self.overlap_len)
            frame_dim = self.chunk_hops

        # Single-transpose unified [1, 2, T, F] spectrum representation and single-pass bin power.
        packed_spec = torch.nn.functional.conv1d(stft_in, self.stft_kernel, stride=self.hop_len, padding=0)
        spec_2tf = packed_spec.reshape(1, 2, self.freq_bins, frame_dim).permute(0, 1, 3, 2)
        spec_pow_all = spec_2tf.square().sum(dim=1)

        # Stage 1 (Liveness-first): DF feature & DF encoder path first, consuming c0 into compact df_conv
        # before e0..e3 are allocated so 246 KB c0 and 370 KB df_dprnn buffers do not overlap ERB skips.
        raw_feat_spec, _ = torch.split(spec_2tf, [self.nb_df, self.high_bins], dim=-1)
        spec_mag = (
            spec_pow_all[..., : self.nb_df] if self.dynamic_axes else spec_pow_all.narrow(2, 0, self.nb_df)
        ).sqrt()
        if self._share_ema_schedule:
            spec_pow, next_spec_norm_cache = self.erb_ema.evaluate(spec_mag, spec_norm_cache, self.spec_s0)
        else:
            assert self.spec_ema is not None
            spec_pow, next_spec_norm_cache = self.spec_ema(spec_mag, spec_norm_cache)
        feat_spec_4d = raw_feat_spec * torch.rsqrt(spec_pow + self.dpdfnet.spec_norm.eps).unsqueeze(1)

        encoder = self.dpdfnet.enc
        df_conv0_in, _, next_df_conv0_cache = self._shift_time_cache(
            df_conv0_cache,
            feat_spec_4d,
            self.df_conv0_history,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            False,
        )
        c0 = self.stream_df_conv0(df_conv0_in)
        df_convp_in, _, next_df_convp_cache = self._shift_time_cache(
            df_convp_cache,
            c0,
            self.df_convp_history,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            False,
        )
        df_conv = self.stream_df_convp(df_convp_in)
        c1 = encoder.df_conv1(c0)
        if self.df_dprnn is not None:
            df_flat, next_df_dprnn_h = self.df_dprnn.forward_flat(c1, df_dprnn_h)
        else:
            df_flat = c1.permute(0, 2, 3, 1).reshape(frame_dim, -1)
            next_df_dprnn_h = []
        cemb_dim = encoder.emb_out_dim
        cemb = self._project_grouped(encoder.df_fc_emb, df_flat, (frame_dim, cemb_dim), (1, cemb_dim))

        # Stage 2: ERB feature & ERB encoder path.
        erb_pow = spec_pow_all @ self.dpdfnet.erb_fb
        if self.dpdfnet.erb_to_db:
            erb_scaled = torch.log(erb_pow + 1e-10) * self.erb_log_norm_scale
        else:
            erb_scaled = erb_pow * self.erb_inv_norm_scale
        erb_mean_scaled, next_erb_norm_cache = self.erb_ema(erb_scaled, erb_norm_cache)
        feat_erb_4d = (erb_scaled - erb_mean_scaled).unsqueeze(1)

        erb_conv0_in, _, next_erb_conv0_cache = self._shift_time_cache(
            erb_conv0_cache,
            feat_erb_4d,
            self.erb_conv0_history,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            False,
        )
        e0 = encoder.erb_conv0(erb_conv0_in)
        e1 = encoder.erb_conv1(e0)
        e2 = encoder.erb_conv2(e1)
        e3 = encoder.erb_conv3(e2)
        if self.erb_dprnn is not None:
            erb_flat, next_erb_dprnn_h = self.erb_dprnn.forward_flat(e3, erb_dprnn_h)
        else:
            erb_flat = e3.permute(0, 2, 3, 1).reshape(frame_dim, cemb_dim)
            next_erb_dprnn_h = []

        # Stage 3: Bottleneck SqueezedGRU and fused parallel decoder input projections.
        emb_in = encoder.combine(erb_flat, cemb)
        enc_gru_in = self._project_grouped(
            self.enc_emb_gru.linear_in,
            emb_in,
            (frame_dim, 1, self.enc_emb_gru.hidden_size),
            (1, 1, self.enc_emb_gru.hidden_size),
        )
        enc_gru_out, next_enc_emb_gru_h = self.enc_emb_gru.run_recurrent(enc_gru_in, enc_emb_gru_h)
        emb = self._project_grouped(
            self.enc_emb_gru.linear_out,
            enc_gru_out,
            (frame_dim, encoder.emb_out_dim),
            (1, encoder.emb_out_dim),
        )
        if self.enc_emb_gru.gru_skip is not None:
            emb = emb + self._project_grouped(
                self.enc_emb_gru.gru_skip,
                emb_in,
                (frame_dim, encoder.emb_out_dim),
                (1, encoder.emb_out_dim),
            )

        erb_decoder = self.dpdfnet.erb_dec
        df_decoder = self.dpdfnet.df_dec
        if self._fuse_emb_erb_and_skip:
            if self.single_static_frame:
                fused_y = (
                    torch.bmm(emb.reshape(self._emb_fused_groups, 1, self._emb_fused_ws), self.emb_fused_weight)
                    .reshape(1, self._emb_fused_groups, self._erb_in_per_group + self._df_skip_per_group)
                    + self.emb_fused_bias
                )
            else:
                fused_y = (
                    torch.matmul(
                        emb.reshape(frame_dim, self._emb_fused_groups, 1, self._emb_fused_ws),
                        self.emb_fused_weight,
                    ).reshape(frame_dim, self._emb_fused_groups, self._erb_in_per_group + self._df_skip_per_group)
                    + self.emb_fused_bias
                )
            erb_in_raw, df_skip_raw = torch.split(
                fused_y,
                [self._erb_in_per_group, self._df_skip_per_group],
                dim=-1,
            )
            erb_gru_in = erb_in_raw.reshape(frame_dim, 1, self.erb_dec_gru.hidden_size)
            for act in self.erb_dec_gru.linear_in[1:]:
                if not isinstance(act, nn.Identity):
                    erb_gru_in = act(erb_gru_in)
            df_skip_proj: Optional[Tensor] = df_skip_raw.reshape(frame_dim, df_decoder.df_n_hidden)
        else:
            erb_gru_in = self._project_grouped(
                self.erb_dec_gru.linear_in,
                emb,
                (frame_dim, 1, self.erb_dec_gru.hidden_size),
                (1, 1, self.erb_dec_gru.hidden_size),
            )
            df_skip_proj = (
                self._project_grouped(
                    df_decoder.df_skip,
                    emb,
                    (frame_dim, df_decoder.df_n_hidden),
                    (1, df_decoder.df_n_hidden),
                )
                if df_decoder.df_skip is not None
                else None
            )

        # Stage 4: ERB decoder (consumes and releases e3..e0 skip activations before DF synthesis).
        erb_gru_out, next_erb_dec_gru_h = self.erb_dec_gru.run_recurrent(erb_gru_in, erb_dec_gru_h)
        erb_freq_div_4 = self.nb_erb // 4
        erb_channels = erb_decoder.emb_out_dim // erb_freq_div_4
        if self.erb_dec_gru.gru_skip is None:
            decoded_emb = self._project_grouped(
                self.erb_dec_gru.linear_out,
                erb_gru_out,
                (1, frame_dim, erb_freq_div_4, erb_channels),
                (1, 1, erb_freq_div_4, erb_channels),
            ).permute(0, 3, 1, 2)
        else:
            decoded_flat = self._project_grouped(
                self.erb_dec_gru.linear_out,
                erb_gru_out,
                (frame_dim, erb_decoder.emb_out_dim),
                (1, erb_decoder.emb_out_dim),
            ) + self._project_grouped(
                self.erb_dec_gru.gru_skip,
                emb,
                (frame_dim, erb_decoder.emb_out_dim),
                (1, erb_decoder.emb_out_dim),
            )
            decoded_emb = decoded_flat.reshape(1, frame_dim, erb_freq_div_4, erb_channels).permute(0, 3, 1, 2)

        d3 = erb_decoder.convt3(erb_decoder.conv3p(e3) + decoded_emb)
        d2 = erb_decoder.convt2(erb_decoder.conv2p(e2) + d3)
        d1 = erb_decoder.convt1(erb_decoder.conv1p(e1) + d2)
        mask = erb_decoder.conv0_out(erb_decoder.conv0p(e0) + d1)

        # Stage 5: DF decoder, causal deep filtering in [1, 2, T, F], and overlap-add synthesis.
        df_gru_in = self._project_grouped(
            self.df_dec_gru.linear_in,
            emb,
            (frame_dim, 1, self.df_dec_gru.hidden_size),
            (1, 1, self.df_dec_gru.hidden_size),
        )
        df_gru_out, next_df_dec_gru_h = self.df_dec_gru.run_recurrent(df_gru_in, df_dec_gru_h)
        df_hidden = df_gru_out.reshape(frame_dim, df_decoder.df_n_hidden)
        if df_skip_proj is not None:
            df_hidden = df_hidden + df_skip_proj
        if self.stream_df_out_gl is not None:
            df_out_proj = torch.tanh(
                self.stream_df_out_gl.forward_shaped(
                    df_hidden,
                    (1, frame_dim, self.nb_df, self.df_out_ch),
                    (1, 1, self.nb_df, self.df_out_ch),
                    single_frame_bmm=self.single_static_frame,
                )
            ).permute(0, 3, 1, 2)
        else:
            df_out_raw = df_decoder.df_out(df_hidden.unsqueeze(0)).reshape(
                1, frame_dim, self.nb_df, self.df_out_ch
            )
            df_out_proj = df_out_raw.index_select(-1, self._df_perm_index).permute(0, 3, 1, 2)
        coefficients = df_out_proj + df_conv

        mask_full = mask.matmul(self.dpdfnet.erb_inv_fb)
        _, delayed_spec, next_mask_delay_cache = self._shift_time_cache(
            mask_delay_cache,
            spec_2tf,
            self.mask_delay_frames,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            True,
        )
        assert delayed_spec is not None
        masked_spec = delayed_spec * mask_full
        masked_low, masked_high = torch.split(masked_spec, [self.nb_df, self.high_bins], dim=-1)

        _, delayed_coefs, next_coefs_delay_cache = self._shift_time_cache(
            coefs_delay_cache,
            coefficients,
            self.coefs_delay_frames,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            True,
        )
        assert delayed_coefs is not None

        low_full, _, next_df_low_cache = self._shift_time_cache(
            df_low_cache,
            masked_low,
            self.df_low_history,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            False,
        )
        low_taps = torch.nn.functional.conv2d(low_full, self.df_tap_kernel, groups=2)
        spec_real, spec_imag = torch.split(low_taps, self.df_order, dim=1)
        coef_real, coef_imag = torch.split(delayed_coefs, self.df_order, dim=1)
        filtered_low = (
            torch.cat(
                (
                    spec_real * coef_real - spec_imag * coef_imag,
                    spec_real * coef_imag + spec_imag * coef_real,
                ),
                dim=0,
            )
            .sum(dim=1)
            .unsqueeze(0)
        )

        _, delayed_high, next_df_high_cache = self._shift_time_cache(
            df_high_cache,
            masked_high,
            self.df_high_delay,
            2,
            self.chunk_hops,
            self.dynamic_axes,
            True,
        )
        assert delayed_high is not None
        enhanced = torch.cat((filtered_low, delayed_high), dim=-1)

        packed_enh = enhanced.permute(0, 1, 3, 2).reshape(1, self.freq_bins * 2, frame_dim)
        raw_wave = torch.nn.functional.conv_transpose1d(
            packed_enh,
            self.istft_kernel,
            stride=self.hop_len,
            padding=0,
        )
        if self.dynamic_axes:
            out_model_samples = audio.shape[-1]
            first_hop = raw_wave[..., : self.overlap_len] + ola_cache
            model_audio_out = torch.cat((first_hop, raw_wave[..., self.overlap_len : out_model_samples]), dim=-1)
            next_ola_cache = raw_wave[..., out_model_samples:]
        elif self.chunk_hops == 1:
            model_audio_out = raw_wave.narrow(2, 0, self.overlap_len) + ola_cache
            next_ola_cache = raw_wave.narrow(2, self.model_chunk_samples, self.overlap_len)
        else:
            rest_samples = (self.chunk_hops - 1) * self.hop_len
            first_hop, mid_wave, next_ola_cache = torch.split(
                raw_wave,
                [self.overlap_len, rest_samples, self.overlap_len],
                dim=-1,
            )
            model_audio_out = torch.cat((first_hop + ola_cache, mid_wave), dim=-1)

        denoised_audio = self._postprocess_audio(model_audio_out)
        return (
            denoised_audio,
            next_stft_cache,
            next_ola_cache,
            next_erb_norm_cache,
            next_spec_norm_cache,
            next_erb_conv0_cache,
            next_df_conv0_cache,
            next_df_convp_cache,
            next_mask_delay_cache,
            next_coefs_delay_cache,
            next_df_low_cache,
            next_df_high_cache,
            *next_enc_emb_gru_h,
            *next_erb_dec_gru_h,
            *next_df_dec_gru_h,
            *next_erb_dprnn_h,
            *next_df_dprnn_h,
        )


class DPDFNet_STREAM_REFERENCE(nn.Module):
    """Frame-by-frame reference oracle validating DPDFNet_STREAM_AUDIO across streaming steps."""

    def __init__(self, stream_model: DPDFNet_STREAM_AUDIO):
        super().__init__()
        self.stream_model = stream_model

    def initial_state(self, device: Optional[torch.device] = None) -> Tuple[Tensor, Tensor, StreamingState]:
        overlap = self.stream_model.overlap_len
        return (
            torch.zeros((1, 1, overlap), dtype=torch.float32, device=device),
            torch.zeros((1, 1, overlap), dtype=torch.float32, device=device),
            self.stream_model.dpdfnet.initial_stream_state(device=device, dtype=torch.float32),
        )

    def step(
        self,
        noisy_audio: Tensor,
        ref_state: Tuple[Tensor, Tensor, StreamingState],
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor, StreamingState]]:
        stft_cache, ola_cache, core_state = ref_state
        audio = self.stream_model._preprocess_audio(noisy_audio)
        stft_in = torch.cat((stft_cache, audio), dim=-1)
        next_stft_cache = stft_in[..., -self.stream_model.overlap_len :]
        packed_spec = torch.nn.functional.conv1d(
            stft_in,
            self.stream_model.stft_kernel,
            stride=self.stream_model.hop_len,
            padding=0,
        )
        frames = packed_spec.reshape(1, 2, self.stream_model.freq_bins, -1).permute(0, 3, 2, 1)
        enhanced_frames: List[Tensor] = []
        for frame_idx in range(frames.shape[1]):
            enh_frame, core_state = self.stream_model.dpdfnet.forward_stream(
                frames[:, frame_idx : frame_idx + 1],
                core_state,
            )
            enhanced_frames.append(enh_frame)
        enhanced = torch.cat(enhanced_frames, dim=1)
        packed_enh = enhanced.permute(0, 3, 2, 1).reshape(1, self.stream_model.freq_bins * 2, frames.shape[1])
        raw_wave = torch.nn.functional.conv_transpose1d(
            packed_enh,
            self.stream_model.istft_kernel,
            stride=self.stream_model.hop_len,
            padding=0,
        )
        out_samples = audio.shape[-1]
        first_hop = raw_wave[..., : self.stream_model.overlap_len] + ola_cache
        model_audio_out = torch.cat((first_hop, raw_wave[..., self.stream_model.overlap_len : out_samples]), dim=-1)
        next_ola_cache = raw_wave[..., out_samples:]
        return self.stream_model._postprocess_audio(model_audio_out), (next_stft_cache, next_ola_cache, core_state)


class GRUCellSequence(nn.Module):
    """Lossless sequence-first equivalent of one or more GRUCell layers for static non-streaming export."""

    def __init__(self, cells: Iterable[GRUCellInternalState], batch_size: int):
        super().__init__()
        cells = tuple(cells)
        if not cells or batch_size < 1:
            raise ValueError("GRUCellSequence requires at least one GRUCell and a positive batch size.")
        input_size = cells[0].grucell.input_size
        hidden_size = cells[0].grucell.hidden_size
        self.gru = nn.GRU(input_size, hidden_size, num_layers=len(cells), batch_first=False)
        with torch.no_grad():
            for layer_index, cell in enumerate(cells):
                self.gru.__getattr__(f"weight_ih_l{layer_index}").copy_(cell.grucell.weight_ih)
                self.gru.__getattr__(f"weight_hh_l{layer_index}").copy_(cell.grucell.weight_hh)
                self.gru.__getattr__(f"bias_ih_l{layer_index}").copy_(cell.grucell.bias_ih)
                self.gru.__getattr__(f"bias_hh_l{layer_index}").copy_(cell.grucell.bias_hh)
        self.batch_size = batch_size

    def forward_seq_first(self, inputs_tbh: Tensor) -> Tensor:
        outputs, _ = self.gru(inputs_tbh)
        return outputs


def _project_grouped_sequence(module: nn.Module, inputs_2d: Tensor, frames: int) -> Tensor:
    if isinstance(module, nn.Sequential) and len(module) >= 1 and isinstance(module[0], GroupedLinearEinsum):
        projected = module[0].forward_sequence(inputs_2d, frames)
        for act in module[1:]:
            if not isinstance(act, nn.Identity):
                projected = act(projected)
        return projected
    if isinstance(module, GroupedLinearEinsum):
        return module.forward_sequence(inputs_2d, frames)
    return module(inputs_2d.unsqueeze(0)).reshape(frames, -1)


class SqueezedGRUSequence(nn.Module):
    """Static sequence-first SqueezedGRU_S with 3D-BMM grouped linear projections."""

    def __init__(self, source: SqueezedGRU_S, batch_size: int = 1):
        super().__init__()
        self.hidden_size = source.hidden_size
        self.linear_in = source.linear_in
        self.gru = GRUCellSequence(source.gru, batch_size=batch_size)
        self.linear_out = source.linear_out
        self.gru_skip = source.gru_skip

    def forward_2d(
        self,
        inputs_2d: Tensor,
        frames: int,
        precomputed_linear_in: Optional[Tensor] = None,
    ) -> Tensor:
        hidden_in = (
            precomputed_linear_in
            if precomputed_linear_in is not None
            else _project_grouped_sequence(self.linear_in, inputs_2d, frames)
        )
        gru_out = self.gru.forward_seq_first(hidden_in.unsqueeze(1)).reshape(frames, self.hidden_size)
        output = (
            gru_out
            if isinstance(self.linear_out, nn.Identity)
            else _project_grouped_sequence(self.linear_out, gru_out, frames)
        )
        if self.gru_skip is not None:
            skip = (
                inputs_2d
                if isinstance(self.gru_skip, nn.Identity)
                else _project_grouped_sequence(self.gru_skip, inputs_2d, frames)
            )
            output = output + skip
        return output


class DPRNNBlockSequence(nn.Module):
    """Persistent [T, F, C] static DPRNN block with 2D Gemm projections and sequence-first GRUs."""

    def __init__(self, block: DPRNNBlock, frame_count: int):
        super().__init__()
        self.frame_count = frame_count
        self.num_feat = block.num_feat
        self.hidden_dim = block.hidden_dim
        self.intra_gru = nn.GRU(self.hidden_dim, self.hidden_dim, num_layers=1, batch_first=False, bidirectional=True)
        with torch.no_grad():
            for attr in (
                "weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0",
                "weight_ih_l0_reverse", "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse",
            ):
                getattr(self.intra_gru, attr).copy_(getattr(block.intra_gru, attr))
        self.fc_intra = block.fc_intra
        self.ln_intra = block.ln_intra
        self.inter_gru = GRUCellSequence((block.inter_gru,), batch_size=self.num_feat)
        self.fc_inter = block.fc_inter
        self.ln_inter = block.ln_inter

    def forward(self, x_tfc: Tensor) -> Tensor:
        intra_ft2c, _ = self.intra_gru(x_tfc.transpose(0, 1))
        intra_2d = intra_ft2c.transpose(0, 1).reshape(self.frame_count * self.num_feat, 2 * self.hidden_dim)
        intra_proj = self.ln_intra(self.fc_intra(intra_2d)).reshape(self.frame_count, self.num_feat, self.hidden_dim)
        x_tfc = x_tfc + intra_proj
        inter_out = self.inter_gru.forward_seq_first(x_tfc)
        inter_proj = self.ln_inter(
            self.fc_inter(inter_out.reshape(self.frame_count * self.num_feat, self.hidden_dim))
        ).reshape(self.frame_count, self.num_feat, self.hidden_dim)
        return x_tfc + inter_proj


class DPRNNSequence(nn.Module):
    """Run DPDFNet DPRNN blocks over a static frame sequence in persistent [T, F, C] layout."""

    def __init__(self, source: nn.Module, frame_count: int, num_feat: int = 0, hidden_dim: int = 0):
        super().__init__()
        self.frame_count = frame_count
        if isinstance(source, nn.Identity) or not getattr(source, "blocks", None):
            self.input_proj = getattr(source, "input_proj", nn.Identity())
            self.output_proj = getattr(source, "output_proj", nn.Identity())
            self.blocks = nn.ModuleList()
            self.num_feat = num_feat
            self.hidden_dim = hidden_dim
        else:
            self.input_proj = source.input_proj
            self.output_proj = source.output_proj
            self.num_feat = source.blocks[0].num_feat
            self.hidden_dim = source.blocks[0].hidden_dim
            self.blocks = nn.ModuleList(DPRNNBlockSequence(block, frame_count) for block in source.blocks)

    def forward_flat(self, inputs: Tensor) -> Tensor:
        projected = self.input_proj(inputs)
        channels = self.hidden_dim if self.hidden_dim > 0 else int(projected.shape[1])
        freqs = self.num_feat if self.num_feat > 0 else int(projected.shape[3])
        x_tfc = projected.reshape(channels, self.frame_count, freqs).permute(1, 2, 0)
        for block in self.blocks:
            x_tfc = block(x_tfc)
        if isinstance(self.output_proj, nn.Identity):
            return x_tfc.reshape(self.frame_count, freqs * channels)
        out_nchw = self.output_proj(x_tfc.permute(2, 0, 1).unsqueeze(0))
        out_ch = int(out_nchw.shape[1])
        return out_nchw.reshape(out_ch, self.frame_count, freqs).permute(1, 2, 0).reshape(self.frame_count, out_ch * freqs)


class DPDFNet_SEQUENCE(nn.Module):
    """Static batch-one DPDFNet sequence path with FP16-scale-safe algebraic rescaling and 4D DF synthesis."""

    def __init__(self, dpdfnet: DPDFNet, frame_count: int, *, fp16_scale_safe: bool = True):
        super().__init__()
        if frame_count < 1:
            raise ValueError("DPDFNet_SEQUENCE requires a positive frame count.")
        self.dpdfnet = dpdfnet
        if dpdfnet.mask_method != "before_df":
            raise ValueError("DPDFNet_SEQUENCE supports the published before_df masking mode only.")
        self.frame_count = frame_count
        self.freq_bins = dpdfnet.freq_bins
        self.nb_df = dpdfnet.nb_df
        self.nb_erb = dpdfnet.nb_erb
        self.df_order = dpdfnet.df_order
        self.df_out_ch = dpdfnet.df_dec.df_out_ch

        # Keep STFT/ISTFT at unit scale (gain = inv_wnorm = 320.0) when erb_to_db=True so spectral power
        # stays centered in FP16 normal range (+45.9 dB real-speech FP16 SNR gain with zero extra ops).
        self.spec_gain = (1.0 / float(dpdfnet.wnorm)) if (fp16_scale_safe and dpdfnet.erb_to_db) else 1.0
        self.erb_log_eps = float(1e-10 * (self.spec_gain ** 2))

        encoder = dpdfnet.enc
        erb_decoder = dpdfnet.erb_dec
        df_decoder = dpdfnet.df_dec

        indices = np.arange(frame_count, dtype=np.float64)
        lag = indices[:, None] - indices[None, :]
        alpha_erb = float(dpdfnet.erb_norm.alpha)
        c_erb = np.where(lag >= 0, (1.0 - alpha_erb) * np.power(alpha_erb, np.maximum(lag, 0.0)), 0.0)
        d_erb = np.power(alpha_erb, indices + 1.0)
        mu0_64 = dpdfnet.erb_norm.mu0.detach().cpu().numpy().astype(np.float64).reshape(1, self.nb_erb)
        self.erb_scale = float((10.0 / (40.0 * math.log(10.0))) if dpdfnet.erb_to_db else (1.0 / 40.0))
        erb_shift = (2.0 * math.log(self.spec_gain) * self.erb_scale) if self.spec_gain != 1.0 else 0.0
        self.register_buffer("erb_ema_proj", torch.from_numpy(c_erb.astype(np.float32)))
        self.register_buffer(
            "erb_ema_bias",
            torch.from_numpy((d_erb[:, None] * (mu0_64 / 40.0 + erb_shift)).astype(np.float32)),
        )

        alpha_spec = float(dpdfnet.spec_norm.alpha)
        self._share_ema_proj = alpha_spec == alpha_erb
        if self._share_ema_proj:
            d_spec = d_erb
            self.spec_ema_proj = None
        else:
            c_spec = np.where(lag >= 0, (1.0 - alpha_spec) * np.power(alpha_spec, np.maximum(lag, 0.0)), 0.0)
            d_spec = np.power(alpha_spec, indices + 1.0)
            self.register_buffer("spec_ema_proj", torch.from_numpy(c_spec.astype(np.float32)))
        s0_64 = dpdfnet.spec_norm.s0.detach().cpu().numpy().astype(np.float64).reshape(1, self.nb_df)
        self.register_buffer(
            "spec_ema_bias",
            torch.from_numpy(
                (d_spec[:, None] * (s0_64 * self.spec_gain) + float(dpdfnet.spec_norm.eps) * self.spec_gain).astype(np.float32)
            ),
        )

        fused_df_conv0 = _build_fused_input_conv2d(encoder.df_conv0) if FUSE_GROUPED_CONVOLUTIONS else None
        if self.spec_gain != 1.0:
            # Clone/scale first Conv2d weight by 1/sqrt(spec_gain) without mutating the reference oracle module.
            src_seq = fused_df_conv0 if fused_df_conv0 is not None else encoder.df_conv0
            cloned_layers: List[nn.Module] = []
            scaled = False
            for layer in src_seq:
                if not scaled and isinstance(layer, nn.Conv2d):
                    c_clone = nn.Conv2d(
                        layer.in_channels, layer.out_channels, kernel_size=layer.kernel_size,
                        stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
                        groups=layer.groups, bias=layer.bias is not None,
                        device=layer.weight.device, dtype=layer.weight.dtype,
                    )
                    with torch.no_grad():
                        c_clone.weight.copy_(layer.weight / math.sqrt(self.spec_gain))
                        if c_clone.bias is not None and layer.bias is not None:
                            c_clone.bias.copy_(layer.bias)
                    cloned_layers.append(c_clone.eval())
                    scaled = True
                else:
                    cloned_layers.append(layer)
            self.seq_df_conv0: nn.Module = nn.Sequential(*cloned_layers).eval()
        else:
            self.seq_df_conv0 = fused_df_conv0 if fused_df_conv0 is not None else encoder.df_conv0

        self.erb_pad_t = encoder.erb_conv0_buffer.time_steps - 1
        self.df_pad_t = encoder.df_conv0_buffer.time_steps - 1
        self.df_convp_pad_t = df_decoder.df_convp_buffer.time_steps - 1
        self.mask_delay_frames = dpdfnet.mask.spec_buffer.capacity - 1
        self.coefs_delay_frames = dpdfnet.df_op.coefs_buffer.capacity - 1

        conv_ch = erb_decoder.emb_out_dim // (self.nb_erb // 4)
        self.erb_dprnn = DPRNNSequence(encoder.dprnn_erb, frame_count, num_feat=self.nb_erb // 4, hidden_dim=conv_ch)
        self.df_dprnn = DPRNNSequence(encoder.dprnn_df, frame_count, num_feat=self.nb_df // 2, hidden_dim=conv_ch)
        self.encoder_emb_gru = SqueezedGRUSequence(encoder.emb_gru)
        self.erb_decoder_gru = SqueezedGRUSequence(erb_decoder.emb_gru)
        self.df_decoder_gru = SqueezedGRUSequence(df_decoder.df_gru)

        erb_in_gl = (
            erb_decoder.emb_gru.linear_in[0]
            if isinstance(erb_decoder.emb_gru.linear_in, nn.Sequential) and len(erb_decoder.emb_gru.linear_in) >= 1
            else None
        )
        df_skip_gl = df_decoder.df_skip
        if (
            isinstance(erb_in_gl, GroupedLinearEinsum)
            and isinstance(df_skip_gl, GroupedLinearEinsum)
            and erb_in_gl.groups == df_skip_gl.groups
            and erb_in_gl.input_size == df_skip_gl.input_size
        ):
            self._has_fused_emb_proj = True
            self.emb_proj_groups = erb_in_gl.groups
            self.emb_proj_ws = erb_in_gl.ws
            self.erb_in_hs = erb_in_gl.hidden_size
            self.df_skip_hs = df_skip_gl.hidden_size
            self.erb_in_hsg = self.erb_in_hs // self.emb_proj_groups
            self.df_skip_hsg = self.df_skip_hs // self.emb_proj_groups
            self.register_buffer(
                "emb_fused_weight",
                torch.cat((erb_in_gl.weight.detach().clone(), df_skip_gl.weight.detach().clone()), dim=-1),
            )
            erb_bias_3d = erb_in_gl.bias.detach().clone().reshape(1, self.emb_proj_groups, self.erb_in_hsg)
            df_bias_3d = df_skip_gl.bias.detach().clone().reshape(1, self.emb_proj_groups, self.df_skip_hsg)
            self.register_buffer("emb_fused_bias_3d", torch.cat((erb_bias_3d, df_bias_3d), dim=-1))
            self.erb_in_act = erb_decoder.emb_gru.linear_in[1] if len(erb_decoder.emb_gru.linear_in) > 1 else nn.Identity()
        else:
            self._has_fused_emb_proj = False

        channel_perm = torch.cat(
            (torch.arange(0, self.df_out_ch, 2, dtype=torch.long), torch.arange(1, self.df_out_ch, 2, dtype=torch.long)),
            dim=0,
        )
        self.seq_df_convp = _build_reordered_df_convp(df_decoder.df_convp, channel_perm)
        df_out_gl = df_decoder.df_out[0]
        if isinstance(df_out_gl, GroupedLinearEinsum) and (self.nb_df * self.df_out_ch) % df_out_gl.groups == 0:
            bins_per_group = self.nb_df // df_out_gl.groups
            reordered_gl = GroupedLinearEinsum(df_out_gl.input_size, df_out_gl.hidden_size, df_out_gl.groups)
            with torch.no_grad():
                w_perm = (
                    df_out_gl.weight.detach()
                    .reshape(df_out_gl.groups, df_out_gl.ws, bins_per_group, self.df_out_ch)[:, :, :, channel_perm]
                    .reshape_as(df_out_gl.weight)
                )
                b_perm = df_out_gl.bias.detach().reshape(self.nb_df, self.df_out_ch)[:, channel_perm].reshape_as(df_out_gl.bias)
                reordered_gl.weight.copy_(w_perm)
                reordered_gl.bias.copy_(b_perm)
            self.seq_df_out_gl: Optional[GroupedLinearEinsum] = reordered_gl.eval()
        else:
            self.seq_df_out_gl = None
            self.register_buffer("df_channel_perm", channel_perm)

        tap_kernel = torch.zeros((2 * self.df_order, 1, self.df_order, 1), dtype=torch.float32)
        for tap_idx in range(self.df_order):
            tap_kernel[tap_idx, 0, tap_idx, 0] = 1.0
            tap_kernel[self.df_order + tap_idx, 0, tap_idx, 0] = 1.0
        self.register_buffer("df_tap_kernel", tap_kernel)

    def forward_packed_2tf(self, spec_2tf: Tensor, *, trim_four_delay_frames: bool = False) -> Tensor:
        T = self.frame_count
        encoder = self.dpdfnet.enc
        erb_decoder = self.dpdfnet.erb_dec
        df_decoder = self.dpdfnet.df_dec

        spec_pow_2d = spec_2tf.square().sum(dim=1).reshape(T, self.freq_bins)
        erb_pow = torch.matmul(spec_pow_2d, self.dpdfnet.erb_fb)
        erb_scaled = (torch.log(erb_pow + self.erb_log_eps) if self.dpdfnet.erb_to_db else erb_pow) * self.erb_scale
        erb_mean = torch.addmm(self.erb_ema_bias, self.erb_ema_proj, erb_scaled)
        feat_erb = (erb_scaled - erb_mean).reshape(1, 1, T, self.nb_erb)

        raw_feat_spec = spec_2tf[:, :, :, : self.nb_df]
        spec_mag = spec_pow_2d[:, : self.nb_df].sqrt()
        spec_proj = self.erb_ema_proj if self._share_ema_proj else self.spec_ema_proj
        spec_var = torch.addmm(self.spec_ema_bias, spec_proj, spec_mag)
        feat_spec = raw_feat_spec * torch.rsqrt(spec_var).reshape(1, 1, T, self.nb_df)

        c0 = self.seq_df_conv0(F.pad(feat_spec, (0, 0, self.df_pad_t, 0)))
        c1 = encoder.df_conv1(c0)
        if trim_four_delay_frames:
            active_gru_frames = T - 2
            active_df_frames = T - 4
            df_conv = self.seq_df_convp(F.pad(c0[:, :, :active_gru_frames, :], (0, 0, 2, 0)))
        else:
            active_gru_frames = T
            active_df_frames = T
            df_conv = self.seq_df_convp(F.pad(c0, (0, 0, self.df_convp_pad_t, 0)))
        df_flat = self.df_dprnn.forward_flat(c1)
        cemb = _project_grouped_sequence(encoder.df_fc_emb, df_flat, T)

        e0 = encoder.erb_conv0(F.pad(feat_erb, (0, 0, self.erb_pad_t, 0)))
        e1 = encoder.erb_conv1(e0)
        e2 = encoder.erb_conv2(e1)
        e3 = encoder.erb_conv3(e2)
        erb_flat = self.erb_dprnn.forward_flat(e3)
        combined = torch.cat((erb_flat, cemb), dim=-1) if isinstance(encoder.combine, Concat) else (erb_flat + cemb)
        emb = self.encoder_emb_gru.forward_2d(combined, T)

        if self._has_fused_emb_proj:
            if T >= 8 and self.emb_proj_groups > 1:
                y_proj = torch.bmm(
                    emb.reshape(T, self.emb_proj_groups, self.emb_proj_ws).transpose(0, 1),
                    self.emb_fused_weight,
                ).transpose(0, 1)
            else:
                y_proj = torch.matmul(
                    emb.reshape(T, self.emb_proj_groups, 1, self.emb_proj_ws),
                    self.emb_fused_weight,
                ).reshape(T, self.emb_proj_groups, self.erb_in_hsg + self.df_skip_hsg)
            y_proj = y_proj + self.emb_fused_bias_3d
            erb_part, df_part = torch.split(y_proj, [self.erb_in_hsg, self.df_skip_hsg], dim=-1)
            erb_gru_in = self.erb_in_act(erb_part.reshape(T, self.erb_in_hs))
            df_skip_all = df_part.reshape(T, self.df_skip_hs)
        else:
            erb_gru_in = None
            df_skip_all = _project_grouped_sequence(df_decoder.df_skip, emb, T) if df_decoder.df_skip is not None else None

        erb_freq_div_4 = self.nb_erb // 4
        erb_channels = erb_decoder.emb_out_dim // erb_freq_div_4
        decoded_emb = self.erb_decoder_gru.forward_2d(emb, T, precomputed_linear_in=erb_gru_in)
        decoded_4d = decoded_emb.reshape(T, erb_freq_div_4, erb_channels).permute(2, 0, 1).unsqueeze(0)
        d3 = erb_decoder.convt3(erb_decoder.conv3p(e3) + decoded_4d)
        d2 = erb_decoder.convt2(erb_decoder.conv2p(e2) + d3)
        d1 = erb_decoder.convt1(erb_decoder.conv1p(e1) + d2)
        mask = erb_decoder.conv0_out(erb_decoder.conv0p(e0) + d1)

        if trim_four_delay_frames:
            coefs_h = self.df_decoder_gru.forward_2d(emb[:active_gru_frames], active_gru_frames)[2:]
            if df_skip_all is not None:
                coefs_h = coefs_h + df_skip_all[2:active_gru_frames]
        else:
            coefs_h = self.df_decoder_gru.forward_2d(emb, T)
            if df_skip_all is not None:
                coefs_h = coefs_h + df_skip_all

        if self.seq_df_out_gl is not None:
            coefs_lin = torch.tanh(self.seq_df_out_gl.forward_sequence(coefs_h, active_df_frames))
            coefs_4d = coefs_lin.reshape(active_df_frames, self.nb_df, self.df_out_ch).permute(2, 0, 1).unsqueeze(0)
        else:
            coefs_lin = df_decoder.df_out(coefs_h.unsqueeze(0)).reshape(active_df_frames, self.nb_df, self.df_out_ch)
            coefs_4d = coefs_lin.index_select(2, self.df_channel_perm).permute(2, 0, 1).unsqueeze(0)
        coefs_split = coefs_4d + df_conv

        if trim_four_delay_frames:
            full_mask_active = torch.matmul(mask[:, :, 2:, :], self.dpdfnet.erb_inv_fb)
            masked_active = spec_2tf[:, :, :active_gru_frames, :] * full_mask_active
            low_taps = F.conv2d(F.pad(masked_active[:, :, :, : self.nb_df], (0, 0, 2, 0)), self.df_tap_kernel, groups=2)
            sr, si = torch.split(low_taps, self.df_order, dim=1)
            cr, ci = torch.split(coefs_split, self.df_order, dim=1)
            enh_low = torch.cat((sr * cr - si * ci, sr * ci + si * cr), dim=0).sum(dim=1).unsqueeze(0)
            return torch.cat((enh_low, masked_active[:, :, :active_df_frames, self.nb_df :]), dim=3)

        full_mask = torch.matmul(mask, self.dpdfnet.erb_inv_fb)
        masked_spec = F.pad(spec_2tf, (0, 0, self.mask_delay_frames, 0))[:, :, :T, :] * full_mask
        delayed_coefs = F.pad(coefs_split, (0, 0, self.coefs_delay_frames, 0))[:, :, :T, :]
        low_taps = F.conv2d(F.pad(masked_spec[:, :, :, : self.nb_df], (0, 0, self.df_order - 1, 0)), self.df_tap_kernel, groups=2)
        sr, si = torch.split(low_taps, self.df_order, dim=1)
        cr, ci = torch.split(delayed_coefs, self.df_order, dim=1)
        enh_low = torch.cat((sr * cr - si * ci, sr * ci + si * cr), dim=0).sum(dim=1).unsqueeze(0)
        enh_high = F.pad(masked_spec[:, :, :, self.nb_df :], (0, 0, self.df_order // 2, 0))[:, :, :T, :]
        return torch.cat((enh_low, enh_high), dim=3)


class DPDFNet_AUDIO(nn.Module):
    """Fixed-length frame-by-frame reference oracle for non-streaming DPDFNet validation."""

    def __init__(
        self,
        dpdfnet: DPDFNet,
        stft_model: STFT_Process,
        istft_model: STFT_Process,
        *,
        in_sample_rate: int,
        out_sample_rate: int,
        model_sample_rate: int,
        model_audio_length: int,
        output_audio_length: int,
        frame_count: int,
        input_is_integer: bool,
        output_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.dpdfnet = dpdfnet
        self.stft_model = stft_model
        self.istft_model = istft_model
        self.freq_bins = dpdfnet.freq_bins
        self.model_audio_length = model_audio_length
        self.output_audio_length = output_audio_length
        self.frame_count = frame_count
        self.input_is_integer = input_is_integer
        self.output_is_integer = output_dtype == torch.int16
        self.output_is_float32 = output_dtype == torch.float32
        self.resample_before_centering = in_sample_rate > model_sample_rate
        self.resample_after_centering = in_sample_rate < model_sample_rate
        self.output_resample_before_pcm = out_sample_rate < model_sample_rate
        self.output_resample_after_pcm = out_sample_rate > model_sample_rate
        self.aligned_istft_length = model_audio_length + WINDOW_LENGTH - DPDFNET_OUTPUT_DELAY
        self.output_alignment_padding = max(0, model_audio_length - self.aligned_istft_length)
        self.register_buffer("wnorm", torch.tensor(float(dpdfnet.wnorm), dtype=torch.float32))
        self.register_buffer("inv_wnorm", torch.tensor(1.0 / float(dpdfnet.wnorm), dtype=torch.float32))
        self.register_buffer("analysis_padding", torch.zeros((1, 1, WINDOW_LENGTH), dtype=torch.float32))

    @staticmethod
    def _resample(audio: Tensor, output_length: int) -> Tensor:
        return F.interpolate(audio, size=output_length, mode="linear", align_corners=False)

    def forward(self, audio: Tensor) -> Tensor:
        if audio.dtype != torch.float32:
            audio = audio.float()
        if self.resample_before_centering:
            audio = self._resample(audio, self.model_audio_length)
        if self.input_is_integer:
            audio = audio * INV_INT16
        if self.resample_after_centering:
            audio = self._resample(audio, self.model_audio_length)
        analysis_audio = torch.cat((audio, self.analysis_padding), dim=-1)
        packed_spectrum = self.stft_model._stft_B_packed_forward(analysis_audio)
        noisy_frames = packed_spectrum.reshape(1, 2, self.freq_bins, self.frame_count).permute(0, 3, 2, 1)
        state = self.dpdfnet.initial_stream_state(device=audio.device, dtype=torch.float32)
        denoised_frames: List[Tensor] = []
        for frame_index in range(self.frame_count):
            enh_frame, state = self.dpdfnet.forward_stream(
                noisy_frames[:, frame_index : frame_index + 1] * self.wnorm,
                state,
            )
            denoised_frames.append(enh_frame * self.inv_wnorm)
        packed_enh = torch.cat(denoised_frames, dim=1).permute(0, 3, 2, 1).reshape(1, self.freq_bins * 2, self.frame_count)
        wav = self.istft_model._istft_B_packed_forward(packed_enh)[..., DPDFNET_OUTPUT_DELAY :]
        if self.output_alignment_padding:
            wav = F.pad(wav, (0, self.output_alignment_padding))
        elif self.aligned_istft_length > self.model_audio_length:
            wav = wav[..., : self.model_audio_length]
        if self.output_resample_before_pcm:
            wav = self._resample(wav, self.output_audio_length)
        if self.output_is_integer:
            wav = wav * 32767.0
        if self.output_resample_after_pcm:
            wav = self._resample(wav, self.output_audio_length)
        if self.output_is_integer:
            return wav.clamp(min=-32768.0, max=32767.0).to(torch.int16)
        return wav if self.output_is_float32 else wav.to(torch.float16)


class DPDFNet_AUDIO_SEQUENCE(nn.Module):
    """Static non-streaming waveform wrapper with FP16-scale-safe kernel-folded STFT/ISTFT."""

    def __init__(self, audio_model: DPDFNet_AUDIO):
        super().__init__()
        self.audio_model = audio_model
        dpdfnet = audio_model.dpdfnet
        stft_model = audio_model.stft_model
        istft_model = audio_model.istft_model
        self.frame_count = audio_model.frame_count
        self.freq_bins = audio_model.freq_bins
        self.hop_len = stft_model.hop_len
        self.half_nfft = stft_model.half_n_fft
        # Keep INT16 normalization (x * INV_INT16) and scaling (wav * 32767.0) unfused from STFT/ISTFT
        # kernels so fp16_scale_safe stays active for INT16 I/O (+56 dB FP16 SNR) and _fp16_int16_output_guard
        # keeps both Mul and Clip in FP32 without 32767 -> 32768 FP16 wraparound.
        self.spectral_sequence = DPDFNet_SEQUENCE(
            dpdfnet,
            audio_model.frame_count,
            fp16_scale_safe=True,
        )
        wnorm = float(dpdfnet.wnorm)
        inv_wnorm = 1.0 / wnorm
        spec_gain = self.spectral_sequence.spec_gain
        stft_scale = wnorm * spec_gain
        self.register_buffer("stft_kernel_scaled", stft_model.stft_kernel.detach().clone().float() * stft_scale)
        self.stft_reflect_left = self.half_nfft if stft_model._reflect_pad else 0
        self.stft_right_pad = dpdfnet.window_length + self.stft_reflect_left
        self.stft_conv_pad = stft_model._conv_padding

        delay_frames = DPDFNET_OUTPUT_DELAY // self.hop_len
        self.can_fold_istft = (
            DPDFNET_OUTPUT_DELAY % self.hop_len == 0
            and delay_frames == 4
            and self.frame_count > delay_frames + 2
            and not istft_model._dynamic_frames
            and istft_model.periodic_static_norm
            and self.spectral_sequence.mask_delay_frames == 2
            and self.spectral_sequence.coefs_delay_frames == 2
            and dpdfnet.df_op.spec_buffer.time_steps == dpdfnet.df_order
            and dpdfnet.df_order // 2 == 2
        )
        istft_base_scale = inv_wnorm / spec_gain
        if self.can_fold_istft:
            win_sum_1d = istft_model.win_sum.detach().clone().float().reshape(-1)
            tap_win_sum = win_sum_1d[torch.arange(istft_model.n_fft) % self.hop_len].reshape(1, 1, istft_model.n_fft)
            self.register_buffer(
                "istft_kernel_scaled",
                (istft_model.inverse_kernel.detach().clone().float() * istft_base_scale) / tap_win_sum,
            )
            self.active_istft_frames = self.frame_count - delay_frames
        else:
            self.register_buffer(
                "istft_kernel_scaled",
                istft_model.inverse_kernel.detach().clone().float() * istft_base_scale,
            )
            self.active_istft_frames = self.frame_count

    def forward(self, audio: Tensor) -> Tensor:
        am = self.audio_model
        x = audio if audio.dtype == torch.float32 else audio.float()
        if am.resample_before_centering:
            x = am._resample(x, am.model_audio_length)
        if am.input_is_integer:
            x = x * INV_INT16
        if am.resample_after_centering:
            x = am._resample(x, am.model_audio_length)

        if self.stft_reflect_left > 0:
            x_pad = F.pad(F.pad(x, (self.stft_reflect_left, 0), mode="reflect"), (0, self.stft_right_pad))
            packed_spec = F.conv1d(x_pad, self.stft_kernel_scaled, stride=self.hop_len, padding=0)
        else:
            x_pad = F.pad(x, (0, int(am.analysis_padding.shape[-1])))
            packed_spec = F.conv1d(x_pad, self.stft_kernel_scaled, stride=self.hop_len, padding=self.stft_conv_pad)
        spec_2tf = packed_spec.reshape(1, 2, self.freq_bins, self.frame_count).transpose(2, 3)

        enh_2tf = self.spectral_sequence.forward_packed_2tf(spec_2tf, trim_four_delay_frames=self.can_fold_istft)
        packed_enh = enh_2tf.transpose(2, 3).reshape(1, self.freq_bins * 2, self.active_istft_frames)
        raw_wav = F.conv_transpose1d(packed_enh, self.istft_kernel_scaled, stride=self.hop_len, padding=self.half_nfft)
        wav = (
            raw_wav
            if self.can_fold_istft
            else am.istft_model._normalize_istft(raw_wav, packed_enh)[..., DPDFNET_OUTPUT_DELAY :]
        )
        if am.output_alignment_padding:
            wav = F.pad(wav, (0, am.output_alignment_padding))
        elif am.aligned_istft_length > am.model_audio_length:
            wav = wav[..., : am.model_audio_length]
        if am.output_resample_before_pcm:
            wav = am._resample(wav, am.output_audio_length)
        if am.output_is_integer:
            wav = wav * 32767.0
        if am.output_resample_after_pcm:
            wav = am._resample(wav, am.output_audio_length)
        if am.output_is_integer:
            return wav.clamp(min=-32768.0, max=32767.0).to(torch.int16)
        return wav if am.output_is_float32 else wav.to(torch.float16)


def build_static_audio_transforms(model: DPDFNet, static_stft_frames: int) -> tuple[STFT_Process, STFT_Process]:
    """Build static Conv STFT/ISTFT models matching the checkpoint's Vorbis framing."""

    stft_model = STFT_Process(
        model_type="stft_B", n_fft=model.n_fft, win_length=model.window_length,
        hop_len=model.hop_length, max_frames=static_stft_frames,
        window_type="vorbis", center_pad=True, pad_mode="reflect",
    ).eval()
    istft_model = STFT_Process(
        model_type="istft_B", n_fft=model.n_fft, win_length=model.window_length,
        hop_len=model.hop_length, max_frames=static_stft_frames,
        window_type="vorbis", center_pad=True, pad_mode="reflect", static_norm=True,
    ).eval()
    return stft_model, istft_model


def fuse_grouped_convolutions_for_export_(module: nn.Module) -> int:
    """Replace independent group branches with native grouped Conv2d kernels."""

    fused_count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, GroupedConv2D):
            if child.groups == 1:
                setattr(module, name, child.convs[0])
                fused_count += 1
                continue
            reference = child.convs[0]
            fused = nn.Conv2d(
                child.in_ch,
                child.out_ch,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias,
                device=reference.weight.device,
                dtype=reference.weight.dtype,
            )
            with torch.no_grad():
                fused.weight.copy_(torch.cat(tuple(convolution.weight for convolution in child.convs), dim=0))
                if fused.bias is not None:
                    fused.bias.copy_(torch.cat(tuple(convolution.bias for convolution in child.convs), dim=0))
            setattr(module, name, fused.eval())
            fused_count += 1
        else:
            fused_count += fuse_grouped_convolutions_for_export_(child)
    return fused_count


def fuse_subpixel_convolutions_for_export_(module: nn.Module) -> int:
    """Pack parallel sub-pixel branches into one grouped convolution for export."""

    fused_count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, SubPixelConv2D):
            setattr(module, name, FusedSubPixelConv2D(child).eval())
            fused_count += 1
        else:
            fused_count += fuse_subpixel_convolutions_for_export_(child)
    return fused_count


def _fuse_conv_batch_norm_(convolution: nn.Module, batch_norm: nn.BatchNorm2d) -> None:
    if not isinstance(convolution, (nn.Conv2d, nn.ConvTranspose2d)):
        raise TypeError(f"Cannot fold BatchNorm2d into {type(convolution).__name__}.")
    if batch_norm.running_mean is None or batch_norm.running_var is None:
        raise ValueError("BatchNorm2d needs running statistics for export fusion.")
    with torch.no_grad():
        scale = (batch_norm.weight if batch_norm.weight is not None else torch.ones_like(batch_norm.running_mean)) / torch.sqrt(batch_norm.running_var + batch_norm.eps)
        batch_bias = batch_norm.bias if batch_norm.bias is not None else torch.zeros_like(batch_norm.running_mean)
        convolution_bias = convolution.bias if convolution.bias is not None else torch.zeros_like(batch_norm.running_mean)
        if isinstance(convolution, nn.Conv2d):
            weight = convolution.weight * scale.reshape(-1, 1, 1, 1)
        else:
            groups = convolution.groups
            output_per_group = convolution.out_channels // groups
            input_per_group = convolution.in_channels // groups
            weight = convolution.weight.reshape(groups, input_per_group, output_per_group, *convolution.weight.shape[2:])
            weight = (weight * scale.reshape(groups, 1, output_per_group, 1, 1)).reshape_as(convolution.weight)
        convolution.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        convolution.bias = nn.Parameter(((convolution_bias - batch_norm.running_mean) * scale + batch_bias).contiguous(), requires_grad=False)


def fuse_batch_norms_for_export_(model: nn.Module) -> int:
    expected = sum(isinstance(module, nn.BatchNorm2d) for module in model.modules())
    fused_count = 0
    for module in model.modules():
        if not isinstance(module, nn.Sequential):
            continue
        for index, child in enumerate(module):
            if not isinstance(child, nn.BatchNorm2d):
                continue
            if index == 0:
                raise ValueError("BatchNorm2d cannot be folded without a preceding convolution.")
            _fuse_conv_batch_norm_(module[index - 1], child)
            module[index] = nn.Identity()
            fused_count += 1
    if fused_count != expected:
        raise RuntimeError(f"Folded {fused_count} of {expected} DPDFNet BatchNorm2d layers.")
    return fused_count


def correct_state_dict(state_dict: dict) -> dict:
    """Map the training checkpoint's recurrent keys to the exporter stateful modules."""

    streaming_state = {}
    for key, value in state_dict.items():
        if "inter_gru" in key:
            adjusted_key = key.replace("_l0", "").replace("inter_gru.", "inter_gru.grucell.")
        elif "gru.gru" in key:
            layer = key[-1]
            adjusted_key = key[:-3].replace(".gru.", f".gru.{layer}.grucell.")
        else:
            adjusted_key = key
        streaming_state[adjusted_key] = value
    return streaming_state


def load_checkpoint_state(path: str) -> dict:
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DPDFNet checkpoint was not found: {checkpoint}")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"DPDFNet checkpoint must be a state dictionary, got {type(payload).__name__}.")
    state_dict = payload.get("state_dict", payload)
    if not isinstance(state_dict, dict):
        raise TypeError("DPDFNet checkpoint state_dict is not a dictionary.")
    return state_dict


def build_audio_metadata(state_specs: Tuple[StateSpec, ...]) -> dict:
    """Describe the causal streaming waveform graph with the shared audio metadata schema."""

    return build_audio_metadata_from_globals(
        globals(),
        producer=Path(__file__).name,
        model_name=MODEL_NAME,
        task="denoise",
        model_family="dpdfnet",
        max_dynamic_audio_seconds=30,
        normalize_audio_default=False,
        input_channels=1,
        output_channels=1,
        num_audio_inputs=1,
        feature_kind="stft",
        center_pad=False,
        pad_mode=PAD_MODE,
        extra={
            "streaming": True,
            "input_hop_length": INPUT_HOP_LENGTH,
            "output_hop_length": OUTPUT_HOP_LENGTH,
            "stream_chunk_hops": STREAM_CHUNK_HOPS,
            "stream_lookahead_hops": STREAM_LOOKAHEAD_HOPS,
            "input_stream_delay": INPUT_STREAM_DELAY,
            "output_stream_delay": OUTPUT_STREAM_DELAY,
            "num_state_tensors": len(state_specs),
            "state_names": tuple(name for name, _ in state_specs),
        },
    )


def validation_audio_chunks(num_steps: int = VALIDATION_STREAM_STEPS) -> Tuple[Tensor, ...]:
    """Produce representative multi-step streaming chunks matching the public audio dtype contract."""

    torch.manual_seed(0)
    chunks: List[Tensor] = []
    shape = (1, 1, EXPORT_AUDIO_LENGTH)
    for _ in range(num_steps):
        if IN_TORCH_DTYPE == torch.int16:
            chunks.append(torch.randint(-32768, 32768, shape, dtype=torch.int16))
        else:
            chunks.append((torch.randn(shape, dtype=torch.float32) * 0.25).to(IN_TORCH_DTYPE))
    return tuple(chunks)


_COPY_OPERATORS: Final[frozenset[str]] = frozenset(
    {"Concat", "Pad", "Tile", "Expand", "Transpose", "ScatterND", "Reshape"}
)
_SHAPE_OPERATORS: Final[frozenset[str]] = frozenset(
    {"Shape", "Gather", "GatherElements", "GatherND", "Slice", "Split", "Unsqueeze", "Squeeze", "Reshape"}
)
_INDEXING_OPERATORS: Final[frozenset[str]] = frozenset(
    {"Gather", "GatherElements", "GatherND", "Slice", "Split", "ScatterND"}
)
_ELEMENTWISE_OPERATORS: Final[frozenset[str]] = frozenset(
    {"Add", "Sub", "Mul", "Div", "Pow", "Neg", "Where", "Clip", "Max", "Min"}
)
_TENSOR_ELEMENT_BYTES: Final[dict[int, int]] = {
    onnx.TensorProto.BOOL: 1,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT8: 1,
    onnx.TensorProto.INT16: 2,
    onnx.TensorProto.UINT16: 2,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.BFLOAT16: 2,
    onnx.TensorProto.INT32: 4,
    onnx.TensorProto.UINT32: 4,
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.INT64: 8,
    onnx.TensorProto.UINT64: 8,
    onnx.TensorProto.DOUBLE: 8,
    onnx.TensorProto.COMPLEX64: 8,
    onnx.TensorProto.COMPLEX128: 16,
}


def _value_shape_signature(value: onnx.ValueInfoProto) -> tuple[str, int, tuple[Union[int, str, None], ...]]:
    tensor_type = value.type.tensor_type
    dimensions: List[Union[int, str, None]] = []
    if tensor_type.HasField("shape"):
        for dimension in tensor_type.shape.dim:
            if dimension.HasField("dim_value"):
                dimensions.append(int(dimension.dim_value))
            elif dimension.HasField("dim_param"):
                dimensions.append(dimension.dim_param)
            else:
                dimensions.append(None)
    return value.name, int(tensor_type.elem_type), tuple(dimensions)


def _model_interface_signature(model: onnx.ModelProto) -> tuple[tuple, tuple]:
    return (
        tuple(_value_shape_signature(value) for value in model.graph.input),
        tuple(_value_shape_signature(value) for value in model.graph.output),
    )


def _set_expected_value_shape_(
    value: onnx.ValueInfoProto,
    expected_name: str,
    expected_type: int,
    expected_shape: Tuple[Union[int, str], ...],
) -> bool:
    tensor_type = value.type.tensor_type
    if value.name != expected_name or tensor_type.elem_type != expected_type:
        raise RuntimeError(
            f"Unexpected ONNX value contract for {value.name!r} (type={tensor_type.elem_type}); "
            f"expected {expected_name!r} (type={expected_type})."
        )
    if not tensor_type.HasField("shape") or len(tensor_type.shape.dim) != len(expected_shape):
        raise RuntimeError(f"ONNX value {expected_name!r} rank does not match {expected_shape}.")
    dimensions = tensor_type.shape.dim
    changed = False
    for dimension, expected in zip(dimensions, expected_shape):
        if dimension.HasField("dim_value"):
            if isinstance(expected, int) and int(dimension.dim_value) != expected:
                raise RuntimeError(
                    f"Refused conflicting static dimension {dimension.dim_value} on {expected_name!r}; "
                    f"expected {expected}."
                )
            if isinstance(expected, str):
                changed = True
        elif dimension.HasField("dim_param"):
            if not dimension.dim_param:
                raise RuntimeError(f"Refused empty symbolic dimension on {expected_name!r}.")
            if isinstance(expected, int) or dimension.dim_param != expected:
                changed = True
        else:
            raise RuntimeError(f"Refused unspecified dimension on {expected_name!r}.")
    if changed:
        del dimensions[:]
        for expected in expected_shape:
            dim = dimensions.add()
            if isinstance(expected, str):
                dim.dim_param = expected
            else:
                dim.dim_value = int(expected)
    return changed


def repair_streaming_io_shapes_(model: onnx.ModelProto, state_specs: Tuple[StateSpec, ...]) -> bool:
    """Repair symbolic batch/channel or state dimensions emitted by the legacy ONNX exporter."""

    expected_in_len: int | str = "audio_len" if DYNAMIC_AXES else EXPORT_AUDIO_LENGTH
    expected_out_len: int | str = "denoised_len" if DYNAMIC_AXES else OUTPUT_AUDIO_LENGTH
    expected_count = 1 + len(state_specs)
    if len(model.graph.input) != expected_count or len(model.graph.output) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} streaming inputs/outputs, "
            f"got {len(model.graph.input)} inputs and {len(model.graph.output)} outputs."
        )
    changed = _set_expected_value_shape_(
        model.graph.input[0],
        "noisy_audio",
        _onnx_tensor_type(IN_TORCH_DTYPE),
        (1, 1, expected_in_len),
    )
    changed = _set_expected_value_shape_(
        model.graph.output[0],
        "denoised_audio",
        _onnx_tensor_type(OUT_TORCH_DTYPE),
        (1, 1, expected_out_len),
    ) or changed
    for index, (state_name, state_shape) in enumerate(state_specs, start=1):
        changed = _set_expected_value_shape_(
            model.graph.input[index],
            f"in_{state_name}",
            TensorProto.FLOAT,
            state_shape,
        ) or changed
        changed = _set_expected_value_shape_(
            model.graph.output[index],
            f"out_{state_name}",
            TensorProto.FLOAT,
            state_shape,
        ) or changed
    return changed


def strip_stateless_bidirectional_gru_zero_state_(model: onnx.ModelProto) -> int:
    """Remove redundant zero initial_h inputs and dead shape scaffolding on stateless intra_gru ops."""

    stripped = 0
    for node in model.graph.node:
        if node.op_type != "GRU" or len(node.input) < 6 or not node.input[5]:
            continue
        direction = next((attr.s for attr in node.attribute if attr.name == "direction"), b"forward")
        if direction != b"bidirectional":
            continue
        del node.input[4:]
        stripped += 1
    if not stripped:
        return 0

    # Prune dead constant/shape nodes and unused initializers iteratively.
    graph_outputs = {value.name for value in model.graph.output}
    while True:
        used_values = set(graph_outputs)
        for node in model.graph.node:
            for input_name in node.input:
                if input_name:
                    used_values.add(input_name)
        kept_nodes = [
            node
            for node in model.graph.node
            if any(output_name in used_values for output_name in node.output if output_name)
        ]
        if len(kept_nodes) == len(model.graph.node):
            break
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)

    used_values = set(graph_outputs)
    for node in model.graph.node:
        for input_name in node.input:
            if input_name:
                used_values.add(input_name)
    graph_inputs = {value.name for value in model.graph.input}
    kept_initializers = [
        init for init in model.graph.initializer if init.name in used_values or init.name in graph_inputs
    ]
    if len(kept_initializers) != len(model.graph.initializer):
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_initializers)
    return stripped


def optimize_streaming_onnx_graph_(model: onnx.ModelProto) -> dict[str, int]:
    """Apply lossless structural cleanups to the exported streaming ONNX graph."""

    stripped_grus = strip_stateless_bidirectional_gru_zero_state_(model)
    graph = model.graph
    graph_outputs = {value.name for value in graph.output}
    graph_input_shapes = {
        value.name: _value_shape_signature(value)[2] for value in graph.input
    }

    # 1. Eliminate internal Identity pass-through nodes.
    removed_identities = 0
    for node in list(graph.node):
        if node.op_type != "Identity" or not node.input or not node.output:
            continue
        src, dst = node.input[0], node.output[0]
        if dst in graph_outputs:
            continue
        for other in graph.node:
            for idx, inp in enumerate(other.input):
                if inp == dst:
                    other.input[idx] = src
        graph.node.remove(node)
        removed_identities += 1

    def _const_int64_vector(value_name: str) -> Optional[np.ndarray]:
        for init in graph.initializer:
            if init.name == value_name:
                return np.asarray(onnx.numpy_helper.to_array(init))
        for candidate in graph.node:
            if candidate.op_type == "Constant" and candidate.output and candidate.output[0] == value_name:
                for attr in candidate.attribute:
                    if attr.name == "value":
                        return np.asarray(onnx.numpy_helper.to_array(attr.t))
        return None

    # 2. Rewrite unidirectional GRU -> Squeeze(axis=1) into Reshape([T_or_-1, batch, hidden]).
    rewritten_gru_squeezes = 0
    producers = {out: node for node in graph.node for out in node.output if out}
    seq_dim = -1 if DYNAMIC_AXES else int(STREAM_CHUNK_HOPS)
    new_const_nodes: List[onnx.NodeProto] = []
    for idx, node in enumerate(list(graph.node)):
        if node.op_type != "Squeeze" or len(node.input) < 2:
            continue
        gru_node = producers.get(node.input[0])
        if gru_node is None or gru_node.op_type != "GRU" or not gru_node.output or gru_node.output[0] != node.input[0]:
            continue
        direction = next((attr.s for attr in gru_node.attribute if attr.name == "direction"), b"forward")
        if direction == b"bidirectional" or len(gru_node.input) < 6 or not gru_node.input[5]:
            continue
        axes = _const_int64_vector(node.input[1])
        h_shape = graph_input_shapes.get(gru_node.input[5])
        if axes is None or axes.reshape(-1).tolist() != [1] or h_shape is None or len(h_shape) != 3:
            continue
        batch_dim, hidden_dim = h_shape[1], h_shape[2]
        if not isinstance(batch_dim, int) or not isinstance(hidden_dim, int):
            continue
        shape_name = f"{node.name or f'gru_squeeze_{idx}'}_target_shape"
        shape_tensor = onnx.numpy_helper.from_array(
            np.asarray([seq_dim, batch_dim, hidden_dim], dtype=np.int64),
            name=shape_name,
        )
        const_node = onnx.helper.make_node("Constant", inputs=[], outputs=[shape_name], value=shape_tensor)
        new_const_nodes.append(const_node)
        node.op_type = "Reshape"
        del node.input[:]
        node.input.extend([gru_node.output[0], shape_name])
        del node.attribute[:]
        node.attribute.append(onnx.helper.make_attribute("allowzero", 0))
        rewritten_gru_squeezes += 1
    if new_const_nodes:
        merged_nodes = [*new_const_nodes, *graph.node]
        del graph.node[:]
        graph.node.extend(merged_nodes)

    # 3. Fold consecutive (Reshape | Squeeze | Unsqueeze) -> Reshape pairs into one Reshape.
    fused_reshapes = 0
    while True:
        consumers: dict[str, List[onnx.NodeProto]] = {}
        for node in graph.node:
            for inp in node.input:
                if inp:
                    consumers.setdefault(inp, []).append(node)
        producers = {out: node for node in graph.node for out in node.output if out}
        redundant_first: Optional[onnx.NodeProto] = None
        for second in graph.node:
            if second.op_type != "Reshape" or len(second.input) < 2:
                continue
            first = producers.get(second.input[0])
            if first is None or first.op_type not in {"Reshape", "Squeeze", "Unsqueeze"}:
                continue
            middle = first.output[0]
            if middle in graph_outputs or len(consumers.get(middle, ())) != 1:
                continue
            allowzero = next((attr.i for attr in second.attribute if attr.name == "allowzero"), 0)
            target_shape = _const_int64_vector(second.input[1])
            if (
                target_shape is None
                or allowzero
                or np.any(target_shape == 0)
                or np.count_nonzero(target_shape == -1) > 1
            ):
                continue
            second.input[0] = first.input[0]
            redundant_first = first
            break
        if redundant_first is None:
            break
        graph.node.remove(redundant_first)
        fused_reshapes += 1

    # 4. Fuse consecutive Transpose -> Transpose pairs and eliminate identity Transposes.
    fused_transposes = 0
    while True:
        consumers = {}
        for node in graph.node:
            for inp in node.input:
                if inp:
                    consumers.setdefault(inp, []).append(node)
        producers = {out: node for node in graph.node for out in node.output if out}
        changed = False
        for second in list(graph.node):
            if second.op_type != "Transpose":
                continue
            perm2 = list(next(attr.ints for attr in second.attribute if attr.name == "perm"))
            if perm2 == list(range(len(perm2))) and second.output[0] not in graph_outputs:
                src, dst = second.input[0], second.output[0]
                for other in graph.node:
                    for idx, inp in enumerate(other.input):
                        if inp == dst:
                            other.input[idx] = src
                graph.node.remove(second)
                fused_transposes += 1
                changed = True
                break
            first = producers.get(second.input[0])
            if first is None or first.op_type != "Transpose":
                continue
            middle = first.output[0]
            if middle in graph_outputs or len(consumers.get(middle, ())) != 1:
                continue
            perm1 = list(next(attr.ints for attr in first.attribute if attr.name == "perm"))
            if len(perm1) != len(perm2):
                continue
            composed = [perm1[p] for p in perm2]
            second.input[0] = first.input[0]
            for attr in second.attribute:
                if attr.name == "perm":
                    del attr.ints[:]
                    attr.ints.extend(composed)
            graph.node.remove(first)
            fused_transposes += 1
            changed = True
            break
        if not changed:
            break

    # 5. Deduplicate identical Constant nodes.
    deduped_constants = 0
    canonical_constants: dict[tuple[int, tuple[int, ...], bytes], str] = {}
    const_remap: dict[str, str] = {}
    kept_after_dedup: List[onnx.NodeProto] = []
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp in const_remap:
                node.input[idx] = const_remap[inp]
        if (
            node.op_type == "Constant"
            and node.output
            and node.output[0] not in graph_outputs
            and len(node.attribute) == 1
            and node.attribute[0].name == "value"
        ):
            tensor = node.attribute[0].t
            arr = np.asarray(onnx.numpy_helper.to_array(tensor))
            key = (int(tensor.data_type), tuple(arr.shape), arr.tobytes())
            existing = canonical_constants.get(key)
            if existing is not None:
                const_remap[node.output[0]] = existing
                deduped_constants += 1
                continue
            canonical_constants[key] = node.output[0]
        kept_after_dedup.append(node)
    if deduped_constants:
        del graph.node[:]
        graph.node.extend(kept_after_dedup)

    # 6. Iteratively prune dead nodes and unused initializers.
    while True:
        used_values = set(graph_outputs)
        for node in graph.node:
            for inp in node.input:
                if inp:
                    used_values.add(inp)
        alive_nodes = [
            node for node in graph.node if any(out in used_values for out in node.output if out)
        ]
        if len(alive_nodes) == len(graph.node):
            break
        del graph.node[:]
        graph.node.extend(alive_nodes)

    used_values = set(graph_outputs)
    for node in graph.node:
        for inp in node.input:
            if inp:
                used_values.add(inp)
    graph_inputs = {value.name for value in graph.input}
    kept_initializers = [
        init for init in graph.initializer if init.name in used_values or init.name in graph_inputs
    ]
    if len(kept_initializers) != len(graph.initializer):
        del graph.initializer[:]
        model.graph.initializer.extend(kept_initializers)

    return {
        "stripped_grus": stripped_grus,
        "removed_identities": removed_identities,
        "rewritten_gru_squeezes": rewritten_gru_squeezes,
        "fused_reshapes": fused_reshapes,
        "fused_transposes": fused_transposes,
        "deduped_constants": deduped_constants,
    }


def _known_value_nbytes(value: Optional[onnx.ValueInfoProto]) -> int:
    if value is None:
        return 0
    _name, element_type, dimensions = _value_shape_signature(value)
    if element_type not in _TENSOR_ELEMENT_BYTES or not dimensions:
        return 0
    if any(not isinstance(dimension, int) or dimension < 1 for dimension in dimensions):
        return 0
    return math.prod(dimensions) * _TENSOR_ELEMENT_BYTES[element_type]


def _initializer_nbytes(initializer: onnx.TensorProto) -> int:
    if initializer.raw_data:
        return len(initializer.raw_data)
    element_bytes = _TENSOR_ELEMENT_BYTES.get(initializer.data_type, 0)
    return math.prod(initializer.dims) * element_bytes if element_bytes else 0


def _iter_graph_nodes(graph: onnx.GraphProto):
    for node in graph.node:
        yield node
        for attribute in node.attribute:
            if attribute.HasField("g"):
                yield from _iter_graph_nodes(attribute.g)
            for nested_graph in attribute.graphs:
                yield from _iter_graph_nodes(nested_graph)


def graph_metrics(model: onnx.ModelProto) -> dict:
    """Collect graph-only export metrics without creating an on-disk diagnostic artifact."""

    try:
        shaped_model = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
        shape_inference = "complete"
    except (onnx.shape_inference.InferenceError, ValueError) as error:
        shaped_model = model
        shape_inference = f"partial ({type(error).__name__})"
    value_infos = {
        value.name: value
        for value in (*shaped_model.graph.input, *shaped_model.graph.output, *shaped_model.graph.value_info)
    }
    known_nbytes = {name: _known_value_nbytes(value) for name, value in value_infos.items()}
    known_nbytes.update(
        {initializer.name: _initializer_nbytes(initializer) for initializer in shaped_model.graph.initializer}
    )
    remaining_consumers = Counter(
        value_name
        for node in shaped_model.graph.node
        for value_name in node.input
        if value_name
    )
    remaining_consumers.update(output.name for output in shaped_model.graph.output)
    live_values = {value.name for value in shaped_model.graph.input}
    live_bytes = sum(known_nbytes[value.name] for value in shaped_model.graph.input)
    peak_live_bytes = live_bytes
    static_traffic_bytes = 0
    for node in shaped_model.graph.node:
        static_traffic_bytes += sum(known_nbytes.get(input_name, 0) for input_name in node.input if input_name)
        for output_name in node.output:
            output_bytes = known_nbytes.get(output_name, 0)
            live_bytes += output_bytes
            static_traffic_bytes += output_bytes
            live_values.add(output_name)
        peak_live_bytes = max(peak_live_bytes, live_bytes)
        for input_name in node.input:
            if input_name in live_values:
                remaining_consumers[input_name] -= 1
                if remaining_consumers[input_name] == 0:
                    live_bytes -= known_nbytes.get(input_name, 0)
                    live_values.remove(input_name)
    all_nodes = tuple(_iter_graph_nodes(shaped_model.graph))
    histogram = Counter(node.op_type for node in all_nodes)
    custom_nodes = sorted(
        f"{node.domain or 'ai.onnx'}::{node.op_type}"
        for node in all_nodes
        if node.domain not in {"", "ai.onnx"} or node.op_type.startswith("ATen")
    )
    return {
        "node_count": len(all_nodes),
        "top_level_node_count": len(shaped_model.graph.node),
        "nested_node_count": len(all_nodes) - len(shaped_model.graph.node),
        "initializer_count": len(shaped_model.graph.initializer),
        "initializer_bytes": sum(_initializer_nbytes(initializer) for initializer in shaped_model.graph.initializer),
        "cast_count": histogram["Cast"],
        "shape_op_count": sum(histogram[operator] for operator in _SHAPE_OPERATORS),
        "layout_op_count": histogram["Transpose"] + histogram["Reshape"],
        "indexing_op_count": sum(histogram[operator] for operator in _INDEXING_OPERATORS),
        "elementwise_op_count": sum(histogram[operator] for operator in _ELEMENTWISE_OPERATORS),
        "copy_op_count": sum(histogram[operator] for operator in _COPY_OPERATORS),
        "estimated_static_traffic_bytes": static_traffic_bytes,
        "estimated_peak_live_activation_bytes": peak_live_bytes,
        "histogram": histogram,
        "interface": _model_interface_signature(model),
        "opsets": tuple((entry.domain or "ai.onnx", entry.version) for entry in model.opset_import),
        "custom_nodes": tuple(custom_nodes),
        "shape_inference": shape_inference,
    }


def print_graph_metrics(label: str, metrics: dict) -> None:
    histogram = ", ".join(f"{operator}:{count}" for operator, count in sorted(metrics["histogram"].items()))
    print(
        f"{label} graph metrics: nodes={metrics['node_count']} "
        f"(top-level={metrics['top_level_node_count']}, nested={metrics['nested_node_count']}); "
        f"initializers={metrics['initializer_count']} ({metrics['initializer_bytes']} bytes); "
        f"Cast={metrics['cast_count']}; shape={metrics['shape_op_count']}; "
        f"layout={metrics['layout_op_count']}; indexing={metrics['indexing_op_count']}; "
        f"elementwise={metrics['elementwise_op_count']}; copy-family={metrics['copy_op_count']}; "
        f"top-level-estimated-static-traffic={metrics['estimated_static_traffic_bytes']} bytes; "
        f"top-level-estimated-peak-live-activations={metrics['estimated_peak_live_activation_bytes']} bytes; "
        f"shape-inference={metrics['shape_inference']}."
    )
    print(f"{label} operator histogram: {histogram}")
    if metrics["custom_nodes"]:
        raise RuntimeError(f"Unexpected custom or fallback nodes in {label} graph: {metrics['custom_nodes']}")


def _metadata_properties(model: onnx.ModelProto) -> dict[str, str]:
    return {property_.key: property_.value for property_ in model.metadata_props}


def _onnx_tensor_type(dtype: torch.dtype) -> int:
    tensor_types = {
        torch.float16: onnx.TensorProto.FLOAT16,
        torch.float32: onnx.TensorProto.FLOAT,
        torch.int16: onnx.TensorProto.INT16,
    }
    try:
        return tensor_types[dtype]
    except KeyError as error:
        raise ValueError(f"Unsupported public ONNX audio dtype: {dtype}.") from error


def export_streaming_audio_model(
    stream_model: DPDFNet_STREAM_AUDIO,
    noisy_audio: Tensor,
    raw_model_path: Path,
) -> None:
    """Export the causal streaming waveform model with explicit zero-initialized state I/O."""

    raw_model_path.parent.mkdir(parents=True, exist_ok=True)
    state_specs = stream_model.state_specs()
    initial_states = stream_model.initial_states(dtype=torch.float32)
    input_names = ["noisy_audio", *[f"in_{name}" for name, _ in state_specs]]
    output_names = ["denoised_audio", *[f"out_{name}" for name, _ in state_specs]]
    dynamic_axes = (
        {
            "noisy_audio": {2: "audio_len"},
            "denoised_audio": {2: "denoised_len"},
        }
        if DYNAMIC_AXES
        else None
    )
    torch.onnx.export(
        stream_model,
        (noisy_audio, *initial_states),
        str(raw_model_path),
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
        opset_version=OPSET,
        dynamo=False,
    )


def _create_in_memory_session(model: onnx.ModelProto) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.log_severity_level = 4
    return onnxruntime.InferenceSession(
        model.SerializeToString(),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _report_numerical_difference(label: str, reference: np.ndarray, candidate: np.ndarray) -> None:
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise RuntimeError(
            f"{label} changed output contract: reference={reference.shape}/{reference.dtype}, "
            f"candidate={candidate.shape}/{candidate.dtype}."
        )
    if np.issubdtype(reference.dtype, np.integer) or reference.dtype == np.bool_:
        if not np.array_equal(reference, candidate):
            mismatch = reference != candidate
            mismatch_count = int(np.count_nonzero(mismatch))
            indices = np.argwhere(mismatch)[:3].tolist()
            difference = np.abs(
                reference.astype(np.int64, copy=False) - candidate.astype(np.int64, copy=False)
            )
            max_absolute = int(difference.max(initial=0))
            if reference.dtype == np.bool_ or max_absolute > INTEGER_VALIDATION_ATOL:
                raise RuntimeError(
                    f"{label} changed {mismatch_count} integer or boolean output values; "
                    f"max-abs={max_absolute}; first-indices={indices}."
                )
            print(
                f"{label}: {mismatch_count} integer values differ; max-abs={max_absolute}; "
                f"within {INTEGER_VALIDATION_ATOL}-LSB tolerance; first-indices={indices}."
            )
            return
        print(f"{label}: exact integer/bool equality.")
        return
    if not np.array_equal(np.isnan(reference), np.isnan(candidate)) or not np.array_equal(
        np.isinf(reference), np.isinf(candidate)
    ):
        raise RuntimeError(f"{label} changed NaN or Inf behavior.")
    finite = np.isfinite(reference) & np.isfinite(candidate)
    reference_finite = reference[finite].astype(np.float64, copy=False)
    candidate_finite = candidate[finite].astype(np.float64, copy=False)
    absolute = np.abs(reference_finite - candidate_finite)
    relative = absolute / np.maximum(np.abs(reference_finite), np.finfo(np.float64).tiny)
    np.testing.assert_allclose(
        candidate,
        reference,
        rtol=FLOAT_VALIDATION_RTOL,
        atol=FLOAT_VALIDATION_ATOL,
        equal_nan=True,
    )
    denominator = np.linalg.norm(reference_finite) * np.linalg.norm(candidate_finite)
    cosine = float(np.dot(reference_finite, candidate_finite) / denominator) if denominator else 1.0
    print(
        f"{label}: max-abs={absolute.max(initial=0.0):.6g}; "
        f"mean-abs={absolute.mean() if absolute.size else 0.0:.6g}; "
        f"max-rel={relative.max(initial=0.0):.6g}; cosine={cosine:.9f}."
    )


def _run_ort_streaming_sequence(
    session: onnxruntime.InferenceSession,
    chunks: Iterable[Tensor],
    state_specs: Tuple[StateSpec, ...],
) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    state_names = [f"in_{name}" for name, _ in state_specs]
    states = [np.zeros(shape, dtype=np.float32) for _, shape in state_specs]
    outputs: List[np.ndarray] = []
    for chunk in chunks:
        feeds = {"noisy_audio": chunk.detach().cpu().numpy()}
        feeds.update(zip(state_names, states))
        step_outputs = session.run(None, feeds)
        outputs.append(step_outputs[0])
        states = list(step_outputs[1:])
    return np.concatenate(outputs, axis=-1), tuple(states)


def validate_export_models(
    raw_model: onnx.ModelProto,
    final_model: onnx.ModelProto,
    stream_model: DPDFNet_STREAM_AUDIO,
    chunks: Tuple[Tensor, ...],
    model_metadata: dict,
) -> None:
    """Validate the metadata-free streaming graph and multi-step source/raw/final numerics."""

    onnx.checker.check_model(raw_model)
    onnx.checker.check_model(final_model)
    embedded_runtime_keys = set(build_model_metadata(model_metadata)).intersection(
        _metadata_properties(final_model)
    )
    if embedded_runtime_keys:
        raise RuntimeError(
            "DPDFNet runtime metadata must be stored only in the Metadata.onnx sidecar; "
            f"found embedded keys: {sorted(embedded_runtime_keys)}."
        )
    state_specs = stream_model.state_specs()
    final_inputs, final_outputs = _model_interface_signature(final_model)
    expected_in_len: int | str = "audio_len" if DYNAMIC_AXES else EXPORT_AUDIO_LENGTH
    expected_out_len: int | str = "denoised_len" if DYNAMIC_AXES else OUTPUT_AUDIO_LENGTH
    expected_inputs = (
        ("noisy_audio", _onnx_tensor_type(IN_TORCH_DTYPE), (1, 1, expected_in_len)),
        *tuple((f"in_{name}", TensorProto.FLOAT, shape) for name, shape in state_specs),
    )
    expected_outputs = (
        ("denoised_audio", _onnx_tensor_type(OUT_TORCH_DTYPE), (1, 1, expected_out_len)),
        *tuple((f"out_{name}", TensorProto.FLOAT, shape) for name, shape in state_specs),
    )
    if final_inputs != expected_inputs or final_outputs != expected_outputs:
        raise RuntimeError(
            f"Unexpected final exported streaming contract: inputs={final_inputs}, outputs={final_outputs}."
        )

    reference_oracle = DPDFNet_STREAM_REFERENCE(stream_model).eval()
    with torch.inference_mode():
        ref_state = reference_oracle.initial_state()
        ref_outputs: List[np.ndarray] = []
        torch_states = stream_model.initial_states(dtype=torch.float32)
        torch_outputs: List[np.ndarray] = []
        for chunk in chunks:
            ref_chunk, ref_state = reference_oracle.step(chunk, ref_state)
            ref_outputs.append(ref_chunk.detach().cpu().numpy())
            step_res = stream_model(chunk, *torch_states)
            torch_outputs.append(step_res[0].detach().cpu().numpy())
            torch_states = step_res[1:]
        ref_waveform = np.concatenate(ref_outputs, axis=-1)
        torch_waveform = np.concatenate(torch_outputs, axis=-1)
        torch_final_states = tuple(state.detach().cpu().numpy() for state in torch_states)

    raw_session = _create_in_memory_session(raw_model)
    raw_waveform, raw_final_states = _run_ort_streaming_sequence(raw_session, chunks, state_specs)
    del raw_session
    gc.collect()
    final_session = _create_in_memory_session(final_model)
    final_waveform, final_final_states = _run_ort_streaming_sequence(final_session, chunks, state_specs)

    _report_numerical_difference("Frame-by-frame reference vs streaming PyTorch", ref_waveform, torch_waveform)
    _report_numerical_difference("Streaming PyTorch vs raw ONNX", torch_waveform, raw_waveform)
    _report_numerical_difference("Raw ONNX vs final ONNX", raw_waveform, final_waveform)
    for (state_name, _), pt_state, raw_state, fin_state in zip(
        state_specs,
        torch_final_states,
        raw_final_states,
        final_final_states,
    ):
        np.testing.assert_allclose(raw_state, pt_state, rtol=FLOAT_VALIDATION_RTOL, atol=FLOAT_VALIDATION_ATOL)
        np.testing.assert_allclose(fin_state, raw_state, rtol=FLOAT_VALIDATION_RTOL, atol=FLOAT_VALIDATION_ATOL)

    if DYNAMIC_AXES:
        base = torch.cat(chunks, dim=-1)
        dyn_chunks: List[Tensor] = []
        offset = 0
        for hop_mult in (1, 3, 2, 5):
            seg_len = hop_mult * INPUT_HOP_LENGTH
            if offset + seg_len > base.shape[-1]:
                repeats = (offset + seg_len + base.shape[-1] - 1) // base.shape[-1]
                base = base.repeat(1, 1, repeats)
            dyn_chunks.append(base[..., offset : offset + seg_len].contiguous())
            offset += seg_len
        with torch.inference_mode():
            dyn_states = stream_model.initial_states(dtype=torch.float32)
            dyn_pt_outs: List[np.ndarray] = []
            for dyn_chunk in dyn_chunks:
                res = stream_model(dyn_chunk, *dyn_states)
                dyn_pt_outs.append(res[0].detach().cpu().numpy())
                dyn_states = res[1:]
            dyn_pt_wave = np.concatenate(dyn_pt_outs, axis=-1)
        dyn_ort_wave, _ = _run_ort_streaming_sequence(final_session, dyn_chunks, state_specs)
        _report_numerical_difference("Dynamic multi-hop streaming PyTorch vs ONNX", dyn_pt_wave, dyn_ort_wave)
    del final_session
    gc.collect()


def _write_final_model_atomically(model: onnx.ModelProto, final_path: Path) -> None:
    """Write the audio graph without exposing or retaining a staging path."""

    if any(initializer.data_location == onnx.TensorProto.EXTERNAL for initializer in model.graph.initializer):
        raise RuntimeError("DPDFNet export unexpectedly requires external ONNX data; refusing multi-file output.")
    final_path.parent.mkdir(parents=True, exist_ok=True)
    staging_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{final_path.stem}.",
            suffix=".onnx",
            dir=final_path.parent,
            delete=False,
        ) as staging_file:
            staging_path = Path(staging_file.name)
            staging_file.write(model.SerializeToString())
        onnx.checker.check_model(str(staging_path))
        os.replace(staging_path, final_path)
    finally:
        if staging_path is not None:
            staging_path.unlink(missing_ok=True)


def _write_metadata_model_atomically(metadata: dict, model_path: Path) -> Path:
    """Write the validated runtime-metadata sidecar without embedding it in the audio graph."""

    metadata_path = metadata_path_for_model(model_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    expected_metadata = build_model_metadata(metadata)
    with tempfile.TemporaryDirectory(prefix=f".{metadata_path.stem}.", dir=metadata_path.parent) as staging_dir:
        staging_path = Path(staging_dir) / metadata_path.name
        export_metadata_carrier(staging_path, metadata, OPSET)
        sidecar_model = onnx.load(str(staging_path), load_external_data=False)
        onnx.checker.check_model(sidecar_model)
        actual_metadata = _metadata_properties(sidecar_model)
        if actual_metadata != expected_metadata:
            raise RuntimeError(
                "DPDFNet metadata sidecar does not contain the expected runtime metadata: "
                f"expected={sorted(expected_metadata)}, actual={sorted(actual_metadata)}."
            )
        os.replace(staging_path, metadata_path)
    return metadata_path


def _remove_legacy_export_artifacts(final_path: Path) -> None:
    """Remove obsolete raw exports and prior optimized artifacts after export."""

    for artifact in (
        final_path.with_name(f"{final_path.stem}.raw.onnx"),
        Path(f"{final_path}.data"),
    ):
        artifact.unlink(missing_ok=True)
    legacy_directory = parent_path / "DPDFNet_Optimized"
    for artifact in (
        legacy_directory / final_path.name,
        legacy_directory / f"{final_path.stem}_Metadata.onnx",
        legacy_directory / f"{final_path.name}.data",
    ):
        artifact.unlink(missing_ok=True)
    try:
        legacy_directory.rmdir()
    except OSError:
        pass


_ONNX_NUMPY_DTYPES: Final[dict[int, np.dtype]] = {
    onnx.TensorProto.FLOAT: np.dtype(np.float32),
    onnx.TensorProto.FLOAT16: np.dtype(np.float16),
    onnx.TensorProto.INT64: np.dtype(np.int64),
    onnx.TensorProto.INT32: np.dtype(np.int32),
    onnx.TensorProto.INT16: np.dtype(np.int16),
    onnx.TensorProto.INT8: np.dtype(np.int8),
    onnx.TensorProto.UINT8: np.dtype(np.uint8),
    onnx.TensorProto.BOOL: np.dtype(np.bool_),
    onnx.TensorProto.DOUBLE: np.dtype(np.float64),
}


def _eval_constant_tensors(graph: onnx.GraphProto, value_shapes: dict[str, list]) -> dict[str, np.ndarray]:
    """Evaluate constant-only subgraphs (including F.pad Slice(steps=-1) and static Shape chains)."""
    const_map: dict[str, np.ndarray] = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    const_map[node.output[0]] = numpy_helper.to_array(attr.t)
                elif attr.name == "value_int":
                    const_map[node.output[0]] = np.asarray(attr.i, dtype=np.int64)
                elif attr.name == "value_ints":
                    const_map[node.output[0]] = np.asarray(list(attr.ints), dtype=np.int64)
    for node in graph.node:
        if len(node.output) != 1 or not node.output[0] or node.output[0] in const_map:
            continue
        op_type = node.op_type
        if op_type == "Shape" and len(node.input) == 1:
            dims = value_shapes.get(node.input[0])
            if dims is not None and all(isinstance(dim, int) and dim >= 0 for dim in dims):
                const_map[node.output[0]] = np.asarray(dims, dtype=np.int64)
            continue
        if any(inp and inp not in const_map for inp in node.input):
            continue
        ins = [const_map[inp] if inp else None for inp in node.input]
        try:
            if op_type == "Cast" and ins[0] is not None:
                to_type = next(attr.i for attr in node.attribute if attr.name == "to")
                if to_type in _ONNX_NUMPY_DTYPES:
                    const_map[node.output[0]] = ins[0].astype(_ONNX_NUMPY_DTYPES[to_type])
            elif op_type == "Reshape" and len(ins) >= 2 and ins[0] is not None and ins[1] is not None:
                target = [ins[0].shape[i] if int(d) == 0 else int(d) for i, d in enumerate(ins[1].reshape(-1))]
                const_map[node.output[0]] = ins[0].reshape(target)
            elif op_type == "Transpose" and ins[0] is not None:
                perm = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), None)
                const_map[node.output[0]] = np.transpose(ins[0], perm)
            elif op_type == "Unsqueeze" and len(ins) >= 2 and ins[0] is not None and ins[1] is not None:
                const_map[node.output[0]] = np.expand_dims(ins[0], axis=tuple(int(v) for v in ins[1].reshape(-1)))
            elif op_type == "Squeeze" and ins[0] is not None:
                if len(ins) >= 2 and ins[1] is not None:
                    const_map[node.output[0]] = np.squeeze(ins[0], axis=tuple(int(v) for v in ins[1].reshape(-1)))
                else:
                    const_map[node.output[0]] = np.squeeze(ins[0])
            elif op_type == "Concat" and all(arr is not None for arr in ins):
                axis = next(attr.i for attr in node.attribute if attr.name == "axis")
                const_map[node.output[0]] = np.concatenate(ins, axis=int(axis))
            elif op_type == "Gather" and len(ins) >= 2 and ins[0] is not None and ins[1] is not None:
                axis = next((int(attr.i) for attr in node.attribute if attr.name == "axis"), 0)
                const_map[node.output[0]] = np.take(ins[0], ins[1], axis=axis)
            elif op_type == "Slice" and len(ins) >= 3 and ins[0] is not None:
                data = ins[0]
                starts, ends = ins[1].reshape(-1), ins[2].reshape(-1)
                axes = ins[3].reshape(-1) if len(ins) >= 4 and ins[3] is not None else np.arange(len(starts))
                steps = ins[4].reshape(-1) if len(ins) >= 5 and ins[4] is not None else np.ones(len(starts), dtype=np.int64)
                slices = [slice(None)] * data.ndim
                for sv, ev, av, stv in zip(starts, ends, axes, steps):
                    ai, dl, sti, si, ei = int(av) % data.ndim, data.shape[int(av) % data.ndim], int(stv), int(sv), int(ev)
                    if sti > 0:
                        slices[ai] = slice(max(0, min(dl, si if si >= 0 else dl + si)), max(0, min(dl, ei if ei >= 0 else dl + ei)), sti)
                    else:
                        ec = max(-1, min(dl - 1, ei if ei >= 0 else dl + ei))
                        slices[ai] = slice(max(-1, min(dl - 1, si if si >= 0 else dl + si)), None if ec < 0 else ec, sti)
                const_map[node.output[0]] = data[tuple(slices)]
            elif op_type == "ConstantOfShape" and len(ins) >= 1 and ins[0] is not None:
                val_attr = next((a for a in node.attribute if a.name == "value" and a.type == onnx.AttributeProto.TENSOR), None)
                st = tuple(int(d) for d in ins[0].reshape(-1))
                if val_attr is not None:
                    va = numpy_helper.to_array(val_attr.t)
                    const_map[node.output[0]] = np.full(st, va.reshape(-1)[0], dtype=va.dtype)
                else:
                    const_map[node.output[0]] = np.zeros(st, dtype=np.float32)
            elif op_type == "Expand" and len(ins) >= 2 and ins[0] is not None and ins[1] is not None:
                const_map[node.output[0]] = np.broadcast_to(ins[0], tuple(int(d) for d in ins[1].reshape(-1))).copy()
            elif op_type in ("Add", "Sub", "Mul") and len(ins) == 2 and ins[0] is not None and ins[1] is not None and ins[0].size <= 64 and ins[1].size <= 64:
                const_map[node.output[0]] = (ins[0] + ins[1]) if op_type == "Add" else ((ins[0] - ins[1]) if op_type == "Sub" else (ins[0] * ins[1]))
        except Exception:
            pass
    return const_map


def repair_static_audio_output_shape_(model: onnx.ModelProto, expected_output_length: int) -> bool:
    """Repair symbolic output dimensions emitted by the legacy exporter for static non-streaming graphs."""
    expected_shape = (1, 1, expected_output_length)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError("Static audio shape repair requires exactly one graph input and output.")
    return _set_expected_value_shape_(
        model.graph.output[0],
        "denoised_audio",
        _onnx_tensor_type(OUT_TORCH_DTYPE),
        expected_shape,
    )


def optimize_static_onnx_graph_(model: onnx.ModelProto) -> dict[str, int]:
    """Losslessly simplify the exported static non-streaming ONNX graph."""
    graph = model.graph
    stats = {"gru_zero": 0, "bigru_perm": 0, "gru_sq": 0, "pad_const": 0, "pad_conv": 0, "reshape": 0, "transpose": 0, "const": 0}
    graph_out_names = {out.name for out in graph.output}

    def infer_value_shapes() -> dict[str, list]:
        shaped = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
        return {
            vi.name: [int(d.dim_value) if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim]
            for vi in (*shaped.graph.input, *shaped.graph.output, *shaped.graph.value_info)
            if vi.type.tensor_type.HasField("shape")
        }

    kept_nodes = []
    for node in graph.node:
        if node.op_type == "Identity" and node.output[0] not in graph_out_names:
            src_name, dst_name = node.input[0], node.output[0]
            for consumer in graph.node:
                for idx, inp in enumerate(consumer.input):
                    if inp == dst_name:
                        consumer.input[idx] = src_name
        else:
            kept_nodes.append(node)
    del graph.node[:]
    graph.node.extend(kept_nodes)

    value_shapes = infer_value_shapes()
    const_map = _eval_constant_tensors(graph, value_shapes)
    producers = {out: node for node in graph.node for out in node.output if out}

    for node in graph.node:
        if node.op_type == "GRU" and len(node.input) >= 6 and node.input[5]:
            h_name = node.input[5]
            is_zero = h_name in const_map and bool(np.all(const_map[h_name] == 0))
            if not is_zero:
                prod = producers.get(h_name)
                if prod is not None and prod.op_type == "Expand" and prod.input[0] in const_map:
                    is_zero = bool(np.all(const_map[prod.input[0]] == 0))
            if is_zero:
                node.input[5] = ""
                while node.input and node.input[-1] == "":
                    node.input.pop()
                stats["gru_zero"] += 1

    init_names = {init.name for init in graph.initializer}
    for idx, node in enumerate(graph.node):
        if node.op_type in ("Pad", "Reshape") and len(node.input) >= 2 and node.input[1] and node.input[1] not in init_names and node.input[1] in const_map:
            arr_val = const_map[node.input[1]].astype(np.int64)
            cname = f"static_{node.op_type.lower()}_{idx}"
            graph.initializer.append(numpy_helper.from_array(arr_val, name=cname))
            init_names.add(cname)
            const_map[cname] = arr_val
            node.input[1] = cname
            if node.op_type == "Pad":
                stats["pad_const"] += 1

    consumers_map: dict[str, List[onnx.NodeProto]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers_map.setdefault(inp, []).append(node)
    dead_ids: set[int] = set()
    for node in graph.node:
        if id(node) in dead_ids or node.op_type != "Transpose":
            continue
        perm1 = next((tuple(int(v) for v in a.ints) for a in node.attribute if a.name == "perm"), None)
        if perm1 != (0, 2, 1, 3):
            continue
        c1 = consumers_map.get(node.output[0], [])
        if len(c1) != 1 or c1[0].op_type != "Reshape" or c1[0].output[0] in graph_out_names:
            continue
        r1 = c1[0]
        c2 = consumers_map.get(r1.output[0], [])
        if len(c2) != 1 or c2[0].op_type != "Transpose" or c2[0].output[0] in graph_out_names:
            continue
        t2 = c2[0]
        perm2 = next((tuple(int(v) for v in a.ints) for a in t2.attribute if a.name == "perm"), None)
        c3 = consumers_map.get(t2.output[0], [])
        if perm2 != (1, 0, 2) or len(c3) != 1 or c3[0].op_type != "Reshape":
            continue
        r2 = c3[0]
        s1, s2 = value_shapes.get(r1.output[0]), value_shapes.get(r2.output[0])
        if s1 and s2 and len(s1) == 3 and len(s2) == 2 and all(isinstance(d, int) and d > 0 for d in (*s1, *s2)) and s1[2] == s2[1] and s1[0] * s1[1] == s2[0]:
            for attr in node.attribute:
                if attr.name == "perm":
                    attr.ints[:] = [2, 0, 1, 3]
            r2.input[0] = node.output[0]
            dead_ids.update((id(r1), id(t2)))
            stats["bigru_perm"] += 1
    if dead_ids:
        kept_nodes = [n for n in graph.node if id(n) not in dead_ids]
        del graph.node[:]; graph.node.extend(kept_nodes)

    consumers_map = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers_map.setdefault(inp, []).append(node)
    dead_ids = set()
    for node in graph.node:
        if node.op_type != "Pad" or node.output[0] in graph_out_names:
            continue
        mode = next((a.s.decode("utf-8") if isinstance(a.s, bytes) else str(a.s) for a in node.attribute if a.name == "mode"), "constant")
        if mode != "constant":
            continue
        if len(node.input) >= 3 and node.input[2]:
            va = const_map.get(node.input[2])
            if va is None or float(va.reshape(-1)[0]) != 0.0:
                continue
        pads_arr = const_map.get(node.input[1]) if len(node.input) >= 2 else None
        consumers = consumers_map.get(node.output[0], [])
        if pads_arr is None or len(consumers) != 1 or consumers[0].op_type != "Conv" or consumers[0].input[0] != node.output[0]:
            continue
        pl = [int(v) for v in pads_arr.reshape(-1)]
        if len(pl) == 6 and pl[0] == pl[1] == pl[3] == pl[4] == 0:
            sp, ns = [pl[2], pl[5]], 1
        elif len(pl) == 8 and pl[0] == pl[1] == pl[4] == pl[5] == 0:
            sp, ns = [pl[2], pl[3], pl[6], pl[7]], 2
        else:
            continue
        if any(v < 0 for v in sp):
            continue
        conv_node = consumers[0]
        conv_pads = [0] * (2 * ns)
        pads_attr = None
        auto_pad = "NOTSET"
        for attr in conv_node.attribute:
            if attr.name == "pads":
                conv_pads, pads_attr = [int(v) for v in attr.ints], attr
            elif attr.name == "auto_pad":
                auto_pad = attr.s.decode("utf-8") if isinstance(attr.s, bytes) else str(attr.s)
        if auto_pad not in ("NOTSET", "VALID") or len(conv_pads) != 2 * ns:
            continue
        merged = [c + e for c, e in zip(conv_pads, sp)]
        if pads_attr is not None:
            pads_attr.ints[:] = merged
        else:
            conv_node.attribute.append(helper.make_attribute("pads", merged))
        conv_node.input[0] = node.input[0]
        dead_ids.add(id(node))
        stats["pad_conv"] += 1
    if dead_ids:
        kept_nodes = [n for n in graph.node if id(n) not in dead_ids]
        del graph.node[:]; graph.node.extend(kept_nodes)

    value_shapes = infer_value_shapes()
    producers = {out: node for node in graph.node for out in node.output if out}
    rewritten_nodes = []
    for idx, node in enumerate(graph.node):
        if node.op_type == "Squeeze" and len(node.input) >= 2:
            prod = producers.get(node.input[0])
            axes = const_map.get(node.input[1])
            in_dims = value_shapes.get(node.input[0])
            if prod is not None and prod.op_type == "GRU" and prod.output[0] == node.input[0] and axes is not None and tuple(int(v) for v in axes.reshape(-1)) == (1,) and in_dims and len(in_dims) == 4 and in_dims[1] == 1 and all(isinstance(d, int) and d > 0 for d in in_dims):
                target = np.asarray([in_dims[0], in_dims[2], in_dims[3]], dtype=np.int64)
                sname = f"{node.name or 'gru_sq'}_shape_{idx}"
                graph.initializer.append(numpy_helper.from_array(target, name=sname))
                const_map[sname] = target
                rewritten_nodes.append(helper.make_node("Reshape", [node.input[0], sname], list(node.output), name=f"{node.name or 'gru'}_reshape_{idx}"))
                stats["gru_sq"] += 1
                continue
        rewritten_nodes.append(node)
    del graph.node[:]; graph.node.extend(rewritten_nodes)

    changed = True
    while changed:
        changed = False
        consumers_map = {}
        for node in graph.node:
            for inp in node.input:
                if inp:
                    consumers_map.setdefault(inp, []).append(node)
        dead_ids = set()
        for node in graph.node:
            if id(node) in dead_ids:
                continue
            if node.op_type in {"Reshape", "Squeeze", "Unsqueeze"} and node.output[0] not in graph_out_names:
                cs = consumers_map.get(node.output[0], [])
                if len(cs) == 1 and cs[0].op_type == "Reshape" and id(cs[0]) not in dead_ids:
                    tgt = const_map.get(cs[0].input[1])
                    if tgt is not None and not np.any(tgt == 0):
                        cs[0].input[0] = node.input[0]
                        dead_ids.add(id(node))
                        stats["reshape"] += 1
                        changed = True
            elif node.op_type == "Transpose" and node.output[0] not in graph_out_names:
                p1 = next(([int(v) for v in a.ints] for a in node.attribute if a.name == "perm"), None)
                cs = consumers_map.get(node.output[0], [])
                if p1 is not None and len(cs) == 1 and cs[0].op_type == "Transpose" and id(cs[0]) not in dead_ids:
                    p2a = next((a for a in cs[0].attribute if a.name == "perm"), None)
                    if p2a is not None and len(p1) == len(p2a.ints):
                        comb = [p1[i] for i in p2a.ints]
                        cs[0].input[0] = node.input[0]
                        p2a.ints[:] = comb
                        dead_ids.add(id(node))
                        stats["transpose"] += 1
                        changed = True
                        if comb == list(range(len(comb))) and cs[0].output[0] not in graph_out_names:
                            sn, dn = cs[0].input[0], cs[0].output[0]
                            for other in graph.node:
                                for idx, inp in enumerate(other.input):
                                    if inp == dn:
                                        other.input[idx] = sn
                            dead_ids.add(id(cs[0]))
        if dead_ids:
            kept_nodes = [n for n in graph.node if id(n) not in dead_ids]
            del graph.node[:]; graph.node.extend(kept_nodes)

    seen_constants: dict[tuple, str] = {}
    remap: dict[str, str] = {}
    deduped = []
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1 and node.output[0] not in graph_out_names:
            va = next((a for a in node.attribute if a.name == "value" and a.type == onnx.AttributeProto.TENSOR), None)
            if va is not None:
                arr = numpy_helper.to_array(va.t)
                key = (int(va.t.data_type), tuple(arr.shape), arr.tobytes())
                if key in seen_constants:
                    remap[node.output[0]] = seen_constants[key]
                    stats["const"] += 1
                    continue
                seen_constants[key] = node.output[0]
        for idx, inp in enumerate(node.input):
            if inp in remap:
                node.input[idx] = remap[inp]
        deduped.append(node)
    del graph.node[:]; graph.node.extend(deduped)

    needed_values = {out.name for out in graph.output}
    alive_rev = []
    for node in reversed(graph.node):
        if any(out in needed_values for out in node.output if out):
            alive_rev.append(node)
            for inp in node.input:
                if inp:
                    needed_values.add(inp)
    alive_rev.reverse()
    del graph.node[:]; graph.node.extend(alive_rev)
    kept_inits = [init for init in graph.initializer if init.name in needed_values]
    del graph.initializer[:]; graph.initializer.extend(kept_inits)
    del graph.value_info[:]
    try:
        model.CopyFrom(onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False))
    except (onnx.shape_inference.InferenceError, ValueError):
        pass
    return stats


def build_static_audio_metadata(
    *,
    input_audio_length: int,
    model_audio_length: int,
    output_audio_length: int,
    fp16_scale_safe: bool,
) -> dict:
    """Describe the static non-streaming waveform graph with the shared audio metadata schema."""
    ns = dict(globals())
    ns.update(
        {
            "DYNAMIC_AXES": False,
            "INPUT_AUDIO_LENGTH": input_audio_length,
            "EXPORT_AUDIO_LENGTH": input_audio_length,
            "MODEL_AUDIO_LENGTH": model_audio_length,
            "OUTPUT_AUDIO_LENGTH": output_audio_length,
            "MAX_SIGNAL_LENGTH": None,
            "PAD_MODE": "reflect",
        }
    )
    return build_audio_metadata_from_globals(
        ns,
        producer=Path(__file__).name,
        model_name=MODEL_NAME,
        task="denoise",
        model_family="dpdfnet",
        max_dynamic_audio_seconds=30,
        normalize_audio_default=False,
        input_channels=1,
        output_channels=1,
        num_audio_inputs=1,
        feature_kind="stft",
        center_pad=True,
        pad_mode="reflect",
        extra={"streaming": False, "fp16_scale_safe": fp16_scale_safe},
    )


def validate_static_export_models(
    raw_model: onnx.ModelProto,
    final_model: onnx.ModelProto,
    sequence_model: DPDFNet_AUDIO_SEQUENCE,
    reference_model: DPDFNet_AUDIO,
    input_audio_length: int,
    output_audio_length: int,
    model_metadata: dict,
) -> None:
    """Validate metadata-free static non-streaming ONNX graph against frame-by-frame PyTorch oracle."""
    onnx.checker.check_model(raw_model)
    onnx.checker.check_model(final_model)
    embedded = set(build_model_metadata(model_metadata)).intersection(_metadata_properties(final_model))
    if embedded:
        raise RuntimeError(f"Runtime metadata must be stored only in sidecar; found embedded: {sorted(embedded)}.")
    expected_in = (("noisy_audio", _onnx_tensor_type(IN_TORCH_DTYPE), (1, 1, input_audio_length)),)
    expected_out = (("denoised_audio", _onnx_tensor_type(OUT_TORCH_DTYPE), (1, 1, output_audio_length)),)
    fin_in, fin_out = _model_interface_signature(final_model)
    if fin_in != expected_in or fin_out != expected_out:
        raise RuntimeError(f"Unexpected static non-streaming contract: inputs={fin_in}, outputs={fin_out}.")
    torch.manual_seed(0)
    shape = (1, 1, input_audio_length)
    test_audio = (
        torch.randint(-32768, 32768, shape, dtype=torch.int16)
        if IN_TORCH_DTYPE == torch.int16
        else (torch.randn(shape, dtype=torch.float32) * 0.25).to(IN_TORCH_DTYPE)
    )
    feeds = {"noisy_audio": test_audio.detach().cpu().numpy()}
    with torch.inference_mode():
        ref_out = reference_model(test_audio).detach().cpu().numpy()
        seq_out = sequence_model(test_audio).detach().cpu().numpy()
    raw_sess = _create_in_memory_session(raw_model)
    raw_out = raw_sess.run(None, feeds)[0]
    del raw_sess
    fin_sess = _create_in_memory_session(final_model)
    fin_out_arr = fin_sess.run(None, feeds)[0]
    del fin_sess
    gc.collect()
    _report_numerical_difference("Frame-by-frame reference vs sequence PyTorch", ref_out, seq_out)
    _report_numerical_difference("Sequence PyTorch vs raw ONNX", seq_out, raw_out)
    _report_numerical_difference("Raw ONNX vs final ONNX", raw_out, fin_out_arr)


def _parse_mode_cli(default_streaming: bool) -> bool:
    streaming = bool(default_streaming)
    for token in sys.argv[1:]:
        if token == "--streaming":
            streaming = True
        elif token == "--non-streaming":
            streaming = False
        else:
            raise ValueError(f"Unknown option: {token} (expected --streaming or --non-streaming)")
    return streaming


def _sync_export_mode_globals(selected_streaming: bool) -> int:
    """Synchronize derived export dimensions and dtype flags for the active streaming/non-streaming mode."""
    global INPUT_AUDIO_LENGTH, INPUT_HOP_LENGTH, OUTPUT_HOP_LENGTH, STREAM_CHUNK_HOPS
    global EXPORT_AUDIO_LENGTH, MODEL_AUDIO_LENGTH, OUTPUT_AUDIO_LENGTH
    global INPUT_STREAM_DELAY, OUTPUT_STREAM_DELAY, MAX_SIGNAL_LENGTH
    global IN_TORCH_DTYPE, OUT_TORCH_DTYPE, _ACTIVE_DYNAMIC_AXES

    if IN_SAMPLE_RATE < 1 or OUT_SAMPLE_RATE < 1:
        raise ValueError(f"Sample rates must be positive, got IN={IN_SAMPLE_RATE}, OUT={OUT_SAMPLE_RATE}.")
    selected_len = (
        int(INPUT_AUDIO_LENGTH)
        if selected_streaming == bool(STREAMING)
        else int(STREAMING_INPUT_AUDIO_LENGTH if selected_streaming else NON_STREAMING_INPUT_AUDIO_LENGTH)
    )
    if selected_len < 1:
        raise ValueError(f"Selected input audio length must be positive, got {selected_len}.")

    IN_TORCH_DTYPE = audio_torch_dtype(IN_AUDIO_DTYPE)
    OUT_TORCH_DTYPE = audio_torch_dtype(OUT_AUDIO_DTYPE)
    _ACTIVE_DYNAMIC_AXES = bool(DYNAMIC_AXES) if selected_streaming else False

    if selected_streaming:
        if (IN_SAMPLE_RATE * HOP_LENGTH) % MODEL_SAMPLE_RATE != 0:
            raise ValueError(
                f"IN_SAMPLE_RATE={IN_SAMPLE_RATE} does not yield an integer 10 ms hop for MODEL_SAMPLE_RATE={MODEL_SAMPLE_RATE}."
            )
        if (OUT_SAMPLE_RATE * HOP_LENGTH) % MODEL_SAMPLE_RATE != 0:
            raise ValueError(
                f"OUT_SAMPLE_RATE={OUT_SAMPLE_RATE} does not yield an integer 10 ms hop for MODEL_SAMPLE_RATE={MODEL_SAMPLE_RATE}."
            )
        INPUT_AUDIO_LENGTH = selected_len
        INPUT_HOP_LENGTH = (IN_SAMPLE_RATE * HOP_LENGTH) // MODEL_SAMPLE_RATE
        OUTPUT_HOP_LENGTH = (OUT_SAMPLE_RATE * HOP_LENGTH) // MODEL_SAMPLE_RATE
        STREAM_CHUNK_HOPS = max(1, math.ceil(INPUT_AUDIO_LENGTH / INPUT_HOP_LENGTH))
        EXPORT_AUDIO_LENGTH = STREAM_CHUNK_HOPS * INPUT_HOP_LENGTH
        MODEL_AUDIO_LENGTH = STREAM_CHUNK_HOPS * HOP_LENGTH
        OUTPUT_AUDIO_LENGTH = STREAM_CHUNK_HOPS * OUTPUT_HOP_LENGTH
        INPUT_STREAM_DELAY = STREAM_LOOKAHEAD_HOPS * INPUT_HOP_LENGTH
        OUTPUT_STREAM_DELAY = STREAM_LOOKAHEAD_HOPS * OUTPUT_HOP_LENGTH
        MAX_SIGNAL_LENGTH = 4096 if DYNAMIC_AXES else STREAM_CHUNK_HOPS
    return selected_len


def main() -> None:
    selected_streaming = _parse_mode_cli(STREAMING)
    selected_input_len = _sync_export_mode_globals(selected_streaming)
    print(f"Export start ({'streaming' if selected_streaming else 'non-streaming'}) ...")
    final_model_path = Path(onnx_model_A).expanduser().resolve()
    export_dir = final_model_path.parent
    export_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dpdfnet_onnx_export_") as temp_dir:
        raw_model_path = Path(temp_dir) / "DPDFNet.raw.onnx"
        with torch.inference_mode():
            dpdfnet = DPDFNet(
                n_fft=NFFT,
                win_length=WINDOW_LENGTH / MODEL_SAMPLE_RATE,
                hop_length=HOP_LENGTH / MODEL_SAMPLE_RATE,
                samplerate=MODEL_SAMPLE_RATE,
                conv_kernel_inp=(3, 3),
                conv_ch=64,
                enc_gru_dim=256,
                erb_dec_gru_dim=256,
                df_dec_gru_dim=256,
                enc_lin_groups=32,
                lin_groups=16,
                upsample_conv_type="subpixel",
                group_linear_type="loop",
                point_wise_type="cnn",
                separable_first_conv=True,
                dprnn_num_blocks=DPRNN_NUM_BLOCKS,
            ).eval()
            dpdfnet.load_state_dict(correct_state_dict(load_checkpoint_state(checkpoint_path)), strict=True)
            dpdfnet.prepare_for_export_()

            if selected_streaming:
                custom_stft, custom_istft = build_streaming_audio_transforms(dpdfnet)
                stream_model = DPDFNet_STREAM_AUDIO(
                    dpdfnet.float(),
                    custom_stft,
                    custom_istft,
                    in_sample_rate=IN_SAMPLE_RATE,
                    out_sample_rate=OUT_SAMPLE_RATE,
                    model_sample_rate=MODEL_SAMPLE_RATE,
                    chunk_hops=STREAM_CHUNK_HOPS,
                    dynamic_axes=DYNAMIC_AXES,
                    input_is_integer=IN_TORCH_DTYPE == torch.int16,
                    output_dtype=OUT_TORCH_DTYPE,
                ).eval()
                state_specs = stream_model.state_specs()
                noisy_audio = torch.ones((1, 1, EXPORT_AUDIO_LENGTH), dtype=IN_TORCH_DTYPE)
                export_streaming_audio_model(stream_model, noisy_audio, raw_model_path)
                model_metadata = build_audio_metadata(state_specs)
                raw_model = onnx.load(str(raw_model_path), load_external_data=False)
                final_model = onnx.ModelProto()
                final_model.CopyFrom(raw_model)
                repaired_shapes = repair_streaming_io_shapes_(final_model, state_specs)
                cleanup_stats = optimize_streaming_onnx_graph_(final_model)
                print(
                    f"Streaming graph cleanup: stripped {cleanup_stats['stripped_grus']} stateless intra-GRU zero states, "
                    f"rewrote {cleanup_stats['rewritten_gru_squeezes']} GRU squeezes, "
                    f"fused {cleanup_stats['fused_reshapes']} reshapes & {cleanup_stats['fused_transposes']} transposes, "
                    f"deduplicated {cleanup_stats['deduped_constants']} constants; "
                    f"I/O shape repair {'applied' if repaired_shapes else 'already valid'}."
                )
                print_graph_metrics("Raw source-optimized", graph_metrics(raw_model))
                print_graph_metrics("Final streaming audio", graph_metrics(final_model))
                validate_export_models(raw_model, final_model, stream_model, validation_audio_chunks(), model_metadata)
                contract_summary = (
                    f"Streaming contract: chunk={EXPORT_AUDIO_LENGTH} samples ({STREAM_CHUNK_HOPS * 10} ms) -> "
                    f"{OUTPUT_AUDIO_LENGTH} samples; states={len(state_specs)}; "
                    f"lookahead delay={OUTPUT_STREAM_DELAY} samples ({STREAM_LOOKAHEAD_HOPS * 10} ms)."
                )
            else:
                static_in_len = int(selected_input_len)
                static_model_len = math.ceil(static_in_len * MODEL_SAMPLE_RATE / IN_SAMPLE_RATE)
                static_out_len = math.ceil(static_in_len * OUT_SAMPLE_RATE / IN_SAMPLE_RATE)
                static_stft_frames = (static_model_len + WINDOW_LENGTH) // HOP_LENGTH + 1
                custom_stft, custom_istft = build_static_audio_transforms(dpdfnet, static_stft_frames)
                ref_audio_model = DPDFNet_AUDIO(
                    dpdfnet.float(),
                    custom_stft,
                    custom_istft,
                    in_sample_rate=IN_SAMPLE_RATE,
                    out_sample_rate=OUT_SAMPLE_RATE,
                    model_sample_rate=MODEL_SAMPLE_RATE,
                    model_audio_length=static_model_len,
                    output_audio_length=static_out_len,
                    frame_count=static_stft_frames,
                    input_is_integer=IN_TORCH_DTYPE == torch.int16,
                    output_dtype=OUT_TORCH_DTYPE,
                ).eval()
                seq_audio_model = DPDFNet_AUDIO_SEQUENCE(ref_audio_model).eval()
                noisy_audio = torch.ones((1, 1, static_in_len), dtype=IN_TORCH_DTYPE)
                torch.onnx.export(
                    seq_audio_model,
                    (noisy_audio,),
                    str(raw_model_path),
                    input_names=["noisy_audio"],
                    output_names=["denoised_audio"],
                    do_constant_folding=True,
                    dynamic_axes=None,
                    opset_version=OPSET,
                    dynamo=False,
                )
                model_metadata = build_static_audio_metadata(
                    input_audio_length=static_in_len,
                    model_audio_length=static_model_len,
                    output_audio_length=static_out_len,
                    fp16_scale_safe=seq_audio_model.spectral_sequence.spec_gain != 1.0,
                )
                raw_model = onnx.load(str(raw_model_path), load_external_data=False)
                final_model = onnx.ModelProto()
                final_model.CopyFrom(raw_model)
                repaired_shapes = repair_static_audio_output_shape_(final_model, static_out_len)
                opt_stats = optimize_static_onnx_graph_(final_model)
                print(
                    f"Static graph cleanup: stripped {opt_stats['gru_zero']} stateless GRU zero states, "
                    f"fused {opt_stats['bigru_perm']} BiGRU permutes & {opt_stats['pad_conv']} Conv pads, "
                    f"rewrote {opt_stats['gru_sq']} GRU squeezes, "
                    f"folded {opt_stats['reshape']} reshapes & {opt_stats['transpose']} transposes, "
                    f"deduplicated {opt_stats['const']} constants; "
                    f"static-output repair {'applied' if repaired_shapes else 'already static'}."
                )
                print_graph_metrics("Raw source-optimized", graph_metrics(raw_model))
                print_graph_metrics("Final non-streaming audio", graph_metrics(final_model))
                validate_static_export_models(
                    raw_model,
                    final_model,
                    seq_audio_model,
                    ref_audio_model,
                    static_in_len,
                    static_out_len,
                    model_metadata,
                )
                contract_summary = (
                    f"Non-streaming contract: window={static_in_len} -> {static_out_len} samples "
                    f"(frames={static_stft_frames}, fp16_scale_safe={int(seq_audio_model.spectral_sequence.spec_gain != 1.0)})."
                )

            _write_final_model_atomically(final_model, final_model_path)
            metadata_model_path = _write_metadata_model_atomically(model_metadata, final_model_path)
            _remove_legacy_export_artifacts(final_model_path)
            del noisy_audio, final_model, raw_model, custom_stft, custom_istft, dpdfnet
            gc.collect()

    print(f"\nExport done: {final_model_path}")
    print(f"Runtime metadata: {metadata_model_path}")
    print(contract_summary)
    inference_script = Path(__file__).resolve().with_name("Inference_DPDFNet_ONNX.py")
    mode_flag = "--streaming" if selected_streaming else "--non-streaming"
    print(f"\nStart inference demo with {inference_script.name} ({mode_flag}) using: {export_dir}\n")
    cmd = [
        sys.executable,
        *(["-B"] if sys.flags.dont_write_bytecode else []),
        str(inference_script),
        str(export_dir),
        mode_flag,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
