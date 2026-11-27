import math
import time
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf
from pydub import AudioSegment

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "audio_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from audio_onnx_metadata import (
    load_runtime_metadata,
    numpy_dtype_from_onnx_meta,
    resolve_onnx_shape,
    runtime_config_from_metadata,
    validate_audio_metadata,
)
from Example_Audio import model_audio_path


parent_path              = Path(__file__).resolve().parent                           # The folder that contains this script.
onnx_model_A             = str(parent_path / "RTAEC_Optimized" / "RTAEC.onnx")       # The onnx model path.
test_near_end_audio      = model_audio_path("rtaec", "near_end")                     # The near end audio path.
test_far_end_audio       = model_audio_path("rtaec", "far_end")                      # The far end audio path.
save_aec_output          = str(parent_path / "aec.wav")                              # The output Acoustic Echo Cancellation audio path.


def _resolve_onnx_model_path(default_model_path: str) -> str:
    if len(sys.argv) <= 1:
        return default_model_path
    candidate = Path(sys.argv[1]).expanduser()
    if candidate.is_dir():
        candidate = candidate / Path(default_model_path).name
    return str(candidate)


onnx_model_A = _resolve_onnx_model_path(onnx_model_A)


ORT_Accelerate_Providers   = []       # The mixed FP16 RTAEC graph is validated on CUDA. Use [] for CPU fallback.
ORT_LOG                    = False    # Enable ONNX Runtime logging for debugging. Set to False for best performance.
ORT_FP16                   = False    # Set to True for FP16 ONNX Runtime settings. For CPUs, this requires ARM64-v8.2a or newer.
CPU_DISABLE_MATMUL_ADD_FUSION = True  # ORT wraps rank-3 MatMul+Add in costly Reshape/Gemm/Reshape chains.
CPU_DISABLE_NCHWC = True              # NCHWc reorders regress mean/tail latency on CPU.
CPU_DISABLE_NHWC = True               # Required by SessionPolicy::RTAEC (avoids FP16 NHWC AveragePool issues on ARMv8.2 ORT).
CPU_DISABLE_MATMUL_TRANSPOSE_FUSION = False
CPU_EXTRA_DISABLED_OPTIMIZERS = [     # Individually benchmarked on CPU / ORT build.
    "ConvAddActivationFusion",
]
MAX_THREADS                = 1        # Number of ONNX Runtime/OpenVINO worker threads (1 matches real-time DSP SessionPolicy::RTAEC; 0 for auto).
DEVICE_ID                  = 0        # The GPU id, default to 0.
NORMALIZE_AUDIO            = False    # Set True to RMS-normalize input audio before inference.
NORMALIZE_TARGET_RMS       = 4096.0   # Target RMS when NORMALIZE_AUDIO is True.
CHUNK_OVERLAP_RATIO        = 0.25     # Measured quality/compute Pareto point for the stateless block model.
INV_INT16                  = float(1.0 / 32768.0)


def align_to_multiple(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


if "OpenVINOExecutionProvider" in ORT_Accelerate_Providers:
    device_type      = 'cpu'
    provider_options = [
        {
            'device_type': 'CPU',                         # [CPU, NPU, GPU, GPU.0, GPU.1]]
            'precision': 'ACCURACY',                      # [FP32, FP16, ACCURACY]
            'num_of_threads': MAX_THREADS if MAX_THREADS != 0 else 8,
            'num_streams': 1,
            'enable_opencl_throttling': False,
            'enable_qdq_optimizer': False,                # Enable it carefully
            'disable_dynamic_shapes': False
        }
    ]
elif "CUDAExecutionProvider" in ORT_Accelerate_Providers:
    device_type      = 'cuda'
    provider_options = [
        {
            'device_id': DEVICE_ID,
            'gpu_mem_limit': 24 * 1024 * 1024 * 1024,     # 24 GB
            'arena_extend_strategy': 'kNextPowerOfTwo',   # ["kNextPowerOfTwo", "kSameAsRequested"]
            'cudnn_conv_algo_search': 'EXHAUSTIVE',       # ["DEFAULT", "HEURISTIC", "EXHAUSTIVE"]
            'sdpa_kernel': '2',                           # ["0", "1", "2"]
            'use_tf32': '1',
            'fuse_conv_bias': '0',                        # Set to '0' to avoid potential errors when enabled.
            'cudnn_conv_use_max_workspace': '1',
            'cudnn_conv1d_pad_to_nc1d': '0',
            'tunable_op_enable': '0',
            'tunable_op_tuning_enable': '0',
            'tunable_op_max_tuning_duration_ms': 10,
            'do_copy_in_default_stream': '0',
            'enable_cuda_graph': '0',                     # Set to '0' to avoid potential errors when enabled.
            'prefer_nhwc': '0',
            'enable_skip_layer_norm_strict_mode': '0',
            'use_ep_level_unified_stream': '0',
        }
    ]
elif "DmlExecutionProvider" in ORT_Accelerate_Providers:
    device_type      = 'dml'
    provider_options = [
        {
            'device_id': DEVICE_ID,
            'performance_preference': 'high_performance',  # [high_performance, default, minimum_power]
            'device_filter': 'gpu',                        # [any, npu, gpu]
            'disable_metacommands': 'false',
            'enable_graph_capture': 'false',
            'enable_graph_serialization': 'false',
        }
    ]
else:
    device_type      = 'cpu'
    provider_options = None


def normalise_audio(audio: np.ndarray, input_dtype_np, target_rms=None) -> np.ndarray:
    if target_rms is None:
        target_rms = NORMALIZE_TARGET_RMS
    target_dtype = np.dtype(input_dtype_np)
    if NORMALIZE_AUDIO:
        _audio = audio.astype(np.float32)
        rms = np.sqrt(np.mean(_audio * _audio, dtype=np.float32), dtype=np.float32)
        if rms > 0.0:
            _audio *= (target_rms / (rms + 1e-7))
        if np.issubdtype(target_dtype, np.integer):
            limits = np.iinfo(target_dtype)
            np.clip(_audio, limits.min, limits.max, out=_audio)
    else:
        _audio = audio
    if np.issubdtype(target_dtype, np.floating):
        _audio = _audio.astype(np.float32, copy=False) * INV_INT16
    return _audio.astype(target_dtype, copy=False)


def _build_run_options(silent: bool, disable_sync: bool = False) -> onnxruntime.RunOptions:
    run_options = onnxruntime.RunOptions()
    run_options.log_severity_level  = 0 if not silent else 4
    run_options.log_verbosity_level = 4
    run_options.add_run_config_entry("disable_synchronize_execution_providers", "1" if disable_sync else "0")
    return run_options


def _build_session_opts_ort() -> onnxruntime.SessionOptions:
    opts = onnxruntime.SessionOptions()
    opts.log_severity_level       = 0 if ORT_LOG else 4
    opts.log_verbosity_level      = 4
    opts.inter_op_num_threads     = 1
    opts.intra_op_num_threads     = MAX_THREADS
    opts.execution_mode           = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL

    cfgs = {
        "session.set_denormal_as_zero": "1",
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
        "session.enable_quant_qdq_cleanup": "1",
        "session.qdq_matmulnbits_accuracy_level": "2" if ORT_FP16 else "4",
        "session.use_device_allocator_for_initializers": "1",
        "session.graph_optimizations_loop_level": "2",
        "optimization.enable_gelu_approximation": "1",
        "optimization.minimal_build_optimizations": "",
        "optimization.enable_cast_chain_elimination": "1",
        "optimization.disable_specified_optimizers": (
            "CastFloat16Transformer;FuseFp16InitializerToFp32NodeTransformer"
            if ORT_FP16 else ""
        ),
    }
    for key, value in cfgs.items():
        opts.add_session_config_entry(key, value)
    return opts


def _update_ortvalue(ort_value, array):
    array = np.ascontiguousarray(array)
    if hasattr(ort_value, "update_inplace"):
        ort_value.update_inplace(array)
    else:
        np.copyto(ort_value.numpy(), array)


def _make_session(path: str) -> onnxruntime.InferenceSession:
    return onnxruntime.InferenceSession(path, **_packed)


_CPU_EP_ONLY = not ORT_Accelerate_Providers or set(ORT_Accelerate_Providers) == {"CPUExecutionProvider"}
session_opts_ort = _build_session_opts_ort()
run_options = _build_run_options(silent=not ORT_LOG, disable_sync=_CPU_EP_ONLY and MAX_THREADS == 1)
disabled_opts = []
if ORT_FP16:
    disabled_opts.extend(["CastFloat16Transformer", "FuseFp16InitializerToFp32NodeTransformer"])
if _CPU_EP_ONLY and CPU_DISABLE_MATMUL_ADD_FUSION:
    disabled_opts.append("MatMulAddFusion")
if _CPU_EP_ONLY and CPU_DISABLE_NCHWC:
    disabled_opts.append("NchwcTransformer")
if _CPU_EP_ONLY and CPU_DISABLE_NHWC:
    disabled_opts.append("NhwcTransformer")
if _CPU_EP_ONLY and CPU_DISABLE_MATMUL_TRANSPOSE_FUSION:
    disabled_opts.append("MatmulTransposeFusion")
if _CPU_EP_ONLY:
    disabled_opts.extend(CPU_EXTRA_DISABLED_OPTIMIZERS)
disabled_opts = disabled_opts or None
_packed = {
    'sess_options': session_opts_ort,
    'providers': ORT_Accelerate_Providers or ['CPUExecutionProvider'],
    'provider_options': provider_options,
    'disabled_optimizers': disabled_opts,
}

# Auto-fallback to exported ONNX model if optimized model is not generated yet
if not Path(onnx_model_A).is_file():
    _fallback_model = str(parent_path / "RTAEC_ONNX" / "RTAEC.onnx")
    if Path(_fallback_model).is_file():
        print(f"Optimized model not found at {onnx_model_A}; falling back to exported model: {_fallback_model}")
        onnx_model_A = _fallback_model

ort_session_A = _make_session(onnx_model_A)
_model_metadata = load_runtime_metadata(
    onnx_model_A,
    lambda path: ort_session_A if path == onnx_model_A else _make_session(path),
)
validate_audio_metadata(_model_metadata, ort_session_A)
_runtime_config = runtime_config_from_metadata(_model_metadata)
IN_SAMPLE_RATE = _runtime_config["IN_SAMPLE_RATE"]
OUT_SAMPLE_RATE = _runtime_config["OUT_SAMPLE_RATE"]
MODEL_SAMPLE_RATE = _runtime_config["MODEL_SAMPLE_RATE"]
INPUT_TO_OUTPUT_SCALE = _runtime_config["INPUT_TO_OUTPUT_SCALE"]
HOP_LENGTH = _runtime_config["HOP_LENGTH"]
print(f"\nUsable Providers: {ort_session_A.get_providers()}")
in_name_A = ort_session_A.get_inputs()
out_name_A = ort_session_A.get_outputs()
output_dtype_np = numpy_dtype_from_onnx_meta(out_name_A[0])


def load_model_audio(path, input_meta):
    audio_segment = AudioSegment.from_file(path).set_frame_rate(IN_SAMPLE_RATE)
    input_shape = input_meta.shape
    if len(input_shape) != 3:
        raise ValueError(
            f"Expected rank-3 ONNX audio input {input_meta.name!r}, got shape {input_shape}."
        )
    input_channels = input_shape[1] if isinstance(input_shape[1], int) else audio_segment.channels
    audio = np.array(
        audio_segment.set_channels(input_channels).get_array_of_samples(),
        dtype=np.int16,
    )
    audio = normalise_audio(audio, numpy_dtype_from_onnx_meta(input_meta))
    return audio.reshape(-1, input_channels).T[np.newaxis, ...]


class RTAECStreamer:
    """Zero-copy ping-pong IOBinding engine for causal stateful streaming RTAEC.

    Pre-allocates persistent input/output `OrtValue` buffers and two ping-pong state banks
    (`bank 0` and `bank 1`) bound into two reusable `IOBinding` objects (`bindings[0]` and
    `bindings[1]`). Each streaming step executes `run_with_iobinding(bindings[parity])` and
    flips `parity ^= 1`, feeding all recurrent state outputs directly into the next step
    with zero per-step memory allocations and zero host/device state copies.
    """

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        metadata,
        run_opts: onnxruntime.RunOptions,
        dev_type: str = "cpu",
        dev_id: int = 0,
    ) -> None:
        self.session = session
        self.metadata = metadata
        self.run_options = run_opts
        self.device_type = dev_type
        self.device_id = int(dev_id)
        self._cpu_zero_copy = self.device_type == "cpu"

        self.in_sample_rate = int(metadata.optional_int("in_sample_rate", 16000))
        self.out_sample_rate = int(metadata.optional_int("out_sample_rate", 16000))
        self.model_sample_rate = int(metadata.optional_int("model_sample_rate", 16000))
        self.hop_length = int(metadata.optional_int("hop_length", 160))
        self.input_hop_length = max(
            1,
            int(metadata.optional_int("input_hop_length", round(self.hop_length * self.in_sample_rate / self.model_sample_rate))),
        )
        self.output_hop_length = max(
            1,
            int(metadata.optional_int("output_hop_length", round(self.hop_length * self.out_sample_rate / self.model_sample_rate))),
        )
        lookahead_16k = int(metadata.optional_int("lookahead_samples", 352))
        self.input_lookahead_samples = int(round(lookahead_16k * self.in_sample_rate / self.model_sample_rate))
        self.output_lookahead_samples = int(
            metadata.optional_int("output_delay_samples", round(lookahead_16k * self.out_sample_rate / self.model_sample_rate))
        )

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) < 3 or len(inputs) != len(outputs) + 1:
            raise ValueError(
                "RTAECStreamer requires a stateful streaming ONNX graph with (near, far, in_states...) -> "
                f"(aec_audio, out_states...), got {len(inputs)} inputs and {len(outputs)} outputs."
            )
        self.near_meta = inputs[0]
        self.far_meta = inputs[1]
        self.out_meta = outputs[0]
        self.state_in_metas = tuple(inputs[2:])
        self.state_out_metas = tuple(outputs[1:])

        self.near_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.near_meta))
        self.far_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.far_meta))
        self.output_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.out_meta))
        self.zero_far_fastpath = bool(metadata.optional_bool("rtaec_zero_far_fastpath", False))
        self.tde_switch_confirm = metadata.string("tde_switch_confirm", "")

        in_len = self.near_meta.shape[-1]
        out_len = self.out_meta.shape[-1]
        if not isinstance(in_len, int) or not isinstance(out_len, int) or in_len <= 0 or out_len <= 0:
            raise ValueError(f"Expected static streaming chunk shapes, got {self.near_meta.shape} -> {self.out_meta.shape}.")
        self.chunk_in_samples = int(in_len)
        self.chunk_out_samples = int(out_len)
        self.chunk_hops = max(1, self.chunk_in_samples // self.input_hop_length)

        self._state_shapes: list[tuple[int, ...]] = []
        self._state_dtypes: list[np.dtype] = []
        for s_in, s_out in zip(self.state_in_metas, self.state_out_metas):
            in_shape = resolve_onnx_shape(s_in, s_in.shape)
            out_shape = resolve_onnx_shape(s_out, s_out.shape)
            in_dt = np.dtype(numpy_dtype_from_onnx_meta(s_in))
            out_dt = np.dtype(numpy_dtype_from_onnx_meta(s_out))
            if in_shape != out_shape or in_dt != out_dt:
                raise ValueError(
                    f"Mismatched streaming state pair {s_in.name!r} ({in_shape}/{in_dt}) -> "
                    f"{s_out.name!r} ({out_shape}/{out_dt})."
                )
            self._state_shapes.append(in_shape)
            self._state_dtypes.append(in_dt)

        # Persistent audio chunk buffers and dual ping-pong OrtValue state banks.
        self._near_host = np.zeros((1, 1, self.chunk_in_samples), dtype=self.near_dtype)
        self._far_host = np.zeros((1, 1, self.chunk_in_samples), dtype=self.far_dtype)
        self._out_host = np.zeros((1, 1, self.chunk_out_samples), dtype=self.output_dtype)
        self._near_host_1d = self._near_host[0, 0]
        self._far_host_1d = self._far_host[0, 0]
        self._out_host_1d = self._out_host[0, 0]
        self._near_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._near_host, self.device_type, self.device_id)
        self._far_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._far_host, self.device_type, self.device_id)
        self._out_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._out_host, self.device_type, self.device_id)

        self._state_hosts: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
        self._state_ortvalues: tuple[list[onnxruntime.OrtValue], list[onnxruntime.OrtValue]] = ([], [])
        for bank in range(2):
            for shape, dt in zip(self._state_shapes, self._state_dtypes):
                host_arr = np.zeros(shape, dtype=dt)
                ort_val = onnxruntime.OrtValue.ortvalue_from_numpy(host_arr, self.device_type, self.device_id)
                self._state_hosts[bank].append(host_arr)
                self._state_ortvalues[bank].append(ort_val)

        bindings = []
        for parity in range(2):
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.near_meta.name, self._near_ort)
            binding.bind_ortvalue_input(self.far_meta.name, self._far_ort)
            for meta, state_ort in zip(self.state_in_metas, self._state_ortvalues[parity]):
                binding.bind_ortvalue_input(meta.name, state_ort)
            binding.bind_ortvalue_output(self.out_meta.name, self._out_ort)
            for meta, state_ort in zip(self.state_out_metas, self._state_ortvalues[1 - parity]):
                binding.bind_ortvalue_output(meta.name, state_ort)
            bindings.append(binding)
        self._bindings = (bindings[0], bindings[1])

        self._parity = 0
        self._far_nonzero = False
        self._pending_near = np.empty(0, dtype=self.near_dtype)
        self._pending_far = np.empty(0, dtype=self.far_dtype)
        self._discard_remaining = self.output_lookahead_samples

    @property
    def num_states(self) -> int:
        return len(self.state_in_metas)

    @property
    def state_bytes_per_bank(self) -> int:
        return sum(math.prod(shape) * dt.itemsize for shape, dt in zip(self._state_shapes, self._state_dtypes))

    def reset(self) -> None:
        """Zero active state bank 0 and reset pending callback queues without reallocating OrtValues."""
        for host_arr, ort_val in zip(self._state_hosts[0], self._state_ortvalues[0]):
            host_arr.fill(0)
            if not self._cpu_zero_copy:
                _update_ortvalue(ort_val, host_arr)
        if self._far_nonzero:
            self._far_host.fill(0)
            if not self._cpu_zero_copy:
                _update_ortvalue(self._far_ort, self._far_host)
            self._far_nonzero = False
        self._parity = 0
        self._pending_near = np.empty(0, dtype=self.near_dtype)
        self._pending_far = np.empty(0, dtype=self.far_dtype)
        self._discard_remaining = self.output_lookahead_samples

    def step(self, near_chunk_1d: np.ndarray, far_chunk_1d: np.ndarray | None = None) -> np.ndarray:
        """Execute one zero-copy ping-pong IOBinding step on exact chunk_in_samples slices.

        Passing ``far_chunk_1d=None`` elides redundant zero-fills across consecutive silent blocks.
        """
        if self._cpu_zero_copy:
            np.copyto(self._near_host_1d, near_chunk_1d)
            if far_chunk_1d is None:
                if self._far_nonzero:
                    self._far_host_1d.fill(0)
                    self._far_nonzero = False
            else:
                np.copyto(self._far_host_1d, far_chunk_1d)
                self._far_nonzero = True
        else:
            _update_ortvalue(self._near_ort, near_chunk_1d.reshape(1, 1, self.chunk_in_samples))
            if far_chunk_1d is None:
                if self._far_nonzero:
                    self._far_host_1d.fill(0)
                    _update_ortvalue(self._far_ort, self._far_host)
                    self._far_nonzero = False
            else:
                _update_ortvalue(self._far_ort, far_chunk_1d.reshape(1, 1, self.chunk_in_samples))
                self._far_nonzero = True
        self.session.run_with_iobinding(self._bindings[self._parity], run_options=self.run_options)
        self._parity ^= 1
        return self._out_host_1d if self._cpu_zero_copy else self._out_ort.numpy().reshape(-1)

    def process(self, near_chunk: np.ndarray, far_chunk: np.ndarray) -> np.ndarray:
        """Push arbitrary-length 1-D callback frames and return delay-compensated output samples."""
        n_samp = np.asarray(near_chunk, dtype=self.near_dtype).reshape(-1)
        f_samp = np.asarray(far_chunk, dtype=self.far_dtype).reshape(-1)
        pair_len = min(n_samp.size, f_samp.size)
        if pair_len == 0:
            return np.empty(0, dtype=self.output_dtype)
        n_samp, f_samp = n_samp[:pair_len], f_samp[:pair_len]
        if self._pending_near.size:
            n_samp = np.concatenate((self._pending_near, n_samp))
            f_samp = np.concatenate((self._pending_far, f_samp))

        step_in = self.chunk_in_samples
        num_steps = n_samp.size // step_in
        rem = n_samp.size - num_steps * step_in
        if rem:
            self._pending_near = n_samp[num_steps * step_in:].copy()
            self._pending_far = f_samp[num_steps * step_in:].copy()
        else:
            self._pending_near = np.empty(0, dtype=self.near_dtype)
            self._pending_far = np.empty(0, dtype=self.far_dtype)
        if num_steps == 0:
            return np.empty(0, dtype=self.output_dtype)

        produced = np.empty(num_steps * self.chunk_out_samples, dtype=self.output_dtype)
        for s_idx in range(num_steps):
            i0, i1 = s_idx * step_in, (s_idx + 1) * step_in
            o0, o1 = s_idx * self.chunk_out_samples, (s_idx + 1) * self.chunk_out_samples
            produced[o0:o1] = self.step(n_samp[i0:i1], f_samp[i0:i1])

        if self._discard_remaining > 0:
            trim = min(self._discard_remaining, produced.size)
            self._discard_remaining -= trim
            produced = produced[trim:]
        return produced

    def flush(self) -> np.ndarray:
        """Drain remaining partial samples and causal STFT/ISTFT lookahead tail at EOF."""
        real_pending = self._pending_near.size
        target_extra = int(round(real_pending * self.out_sample_rate / self.in_sample_rate)) + (
            self.output_lookahead_samples - self._discard_remaining
        )
        if target_extra <= 0 and real_pending == 0:
            return np.empty(0, dtype=self.output_dtype)
        total_needed_in = real_pending + self.input_lookahead_samples
        padded_steps = max(1, math.ceil(total_needed_in / self.chunk_in_samples))
        pad_len = padded_steps * self.chunk_in_samples - real_pending
        zeros_n = np.zeros(pad_len, dtype=self.near_dtype)
        zeros_f = np.zeros(pad_len, dtype=self.far_dtype)
        drained = self.process(zeros_n, zeros_f)
        return drained[:max(0, target_extra)]

    def process_waveform(
        self, near_1d: np.ndarray, far_1d: np.ndarray | None = None, show_progress: bool = False
    ) -> tuple[np.ndarray, int, float]:
        """Stream an entire waveform pair with zero-allocation hot-loop IOBinding."""
        n_src = np.asarray(near_1d, dtype=self.near_dtype).reshape(-1)
        if far_1d is None:
            src_len = int(n_src.size)
            f_src = None
        else:
            f_src = np.asarray(far_1d, dtype=self.far_dtype).reshape(-1)
            src_len = min(int(n_src.size), int(f_src.size))
        if src_len < 1:
            raise ValueError("Cannot process an empty audio waveform.")

        self.reset()
        total_in = src_len + self.input_lookahead_samples
        num_steps = max(1, math.ceil(total_in / self.chunk_in_samples))
        pad_in_len = num_steps * self.chunk_in_samples
        near_pad = np.zeros(pad_in_len, dtype=self.near_dtype)
        near_pad[:src_len] = n_src[:src_len]
        if f_src is not None:
            far_pad = np.zeros(pad_in_len, dtype=self.far_dtype)
            far_pad[:src_len] = f_src[:src_len]
        else:
            far_pad = None

        raw_out = np.empty(num_steps * self.chunk_out_samples, dtype=self.output_dtype)
        step_in = self.chunk_in_samples
        step_out = self.chunk_out_samples
        report_every = max(1, num_steps // 10)

        t0 = time.perf_counter()
        for k in range(num_steps):
            s0 = k * step_in
            far_slice = None if far_pad is None else far_pad[s0:s0 + step_in]
            raw_out[k * step_out:(k + 1) * step_out] = self.step(near_pad[s0:s0 + step_in], far_slice)
            if show_progress and (k % report_every == 0):
                print(f"Complete: {100.0 * min(s0, src_len) / src_len:.2f}%")
        elapsed = time.perf_counter() - t0
        if show_progress:
            print("Complete: 100.00%")

        expected_out = int(round(src_len * self.out_sample_rate / self.in_sample_rate))
        d = self.output_lookahead_samples
        return raw_out[d:d + expected_out], num_steps, elapsed


# Load the input audio
print(f"\nTest Input Near_End Audio: {test_near_end_audio}\nTest Input Far_End Audio: {test_far_end_audio}")
near_end_audio = load_model_audio(test_near_end_audio, in_name_A[0])
far_end_audio = load_model_audio(test_far_end_audio, in_name_A[1])
original_input_length = min(near_end_audio.shape[-1], far_end_audio.shape[-1])
near_end_audio = near_end_audio[..., :original_input_length]
far_end_audio = far_end_audio[..., :original_input_length]
min_len = int(round(original_input_length * OUT_SAMPLE_RATE / IN_SAMPLE_RATE))

_is_stateful_streaming = (
    len(in_name_A) >= 3
    and len(in_name_A) == len(out_name_A) + 1
    and in_name_A[2].name.startswith("in_")
)

if _is_stateful_streaming:
    streamer = RTAECStreamer(
        ort_session_A, _model_metadata, run_options, dev_type=device_type, dev_id=DEVICE_ID
    )
    step_ms = 1000.0 * streamer.chunk_in_samples / IN_SAMPLE_RATE
    lookahead_ms = 1000.0 * streamer.output_lookahead_samples / OUT_SAMPLE_RATE
    print(
        f"\nRunning causal stateful RTAEC via zero-copy ping-pong IOBinding "
        f"(chunk={streamer.chunk_in_samples} samples / {step_ms:.1f} ms, "
        f"lookahead={lookahead_ms:.1f} ms, io=near:{streamer.near_dtype.name}/far:{streamer.far_dtype.name}->out:{streamer.output_dtype.name}, "
        f"states={streamer.num_states}, state_bank={streamer.state_bytes_per_bank / 1024.0:.1f} KB, "
        f"zero_far_fastpath={int(streamer.zero_far_fastpath)}"
        + (f", tde_switch_confirm={streamer.tde_switch_confirm}" if streamer.tde_switch_confirm else "")
        + ")."
    )
    out_wav_raw, num_steps, elapsed = streamer.process_waveform(
        near_end_audio.reshape(-1), far_end_audio.reshape(-1), show_progress=True
    )
    denoised_wav = out_wav_raw.astype(np.float32)
else:
    INPUT_AUDIO_LENGTH = in_name_A[0].shape[-1]
    OUTPUT_WINDOW_LENGTH = out_name_A[1].shape[-1]
    if not isinstance(INPUT_AUDIO_LENGTH, int) or not isinstance(OUTPUT_WINDOW_LENGTH, int):
        raise ValueError("The in-graph overlap RTAEC needs a static window length.")

    input_hop_length = max(1, int(round(HOP_LENGTH * IN_SAMPLE_RATE / MODEL_SAMPLE_RATE)))
    input_stride = INPUT_AUDIO_LENGTH
    if original_input_length > INPUT_AUDIO_LENGTH and CHUNK_OVERLAP_RATIO > 0:
        input_stride = align_to_multiple(
            int(round(INPUT_AUDIO_LENGTH * (1.0 - CHUNK_OVERLAP_RATIO))), input_hop_length
        )
        input_stride = min(max(input_hop_length, input_stride), INPUT_AUDIO_LENGTH - input_hop_length)
    num_windows = (
        1
        if original_input_length <= INPUT_AUDIO_LENGTH
        else int(np.ceil((original_input_length - INPUT_AUDIO_LENGTH) / input_stride)) + 1
    )
    output_stride = int(round(input_stride * INPUT_TO_OUTPUT_SCALE))
    aligned_input_length = (num_windows - 1) * input_stride + INPUT_AUDIO_LENGTH
    aligned_output_length = (num_windows - 1) * output_stride + OUTPUT_WINDOW_LENGTH

    def pad_audio(audio, aligned_length):
        pad_amount = aligned_length - audio.shape[-1]
        if pad_amount <= 0:
            return audio
        return np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(0, pad_amount)])

    near_padded = pad_audio(near_end_audio, aligned_input_length)
    far_padded = pad_audio(far_end_audio, aligned_input_length)

    out_dtype = numpy_dtype_from_onnx_meta(out_name_A[0])
    window_dtype = numpy_dtype_from_onnx_meta(out_name_A[1])
    near_buf = np.zeros((1, 1, INPUT_AUDIO_LENGTH), dtype=numpy_dtype_from_onnx_meta(in_name_A[0]))
    far_buf = np.zeros_like(near_buf, dtype=numpy_dtype_from_onnx_meta(in_name_A[1]))
    windows = (
        np.zeros((1, 1, OUTPUT_WINDOW_LENGTH), window_dtype),
        np.zeros((1, 1, OUTPUT_WINDOW_LENGTH), window_dtype),
    )
    out_timeline = np.zeros((1, 1, aligned_output_length), dtype=out_dtype)
    ratio_first, ratio_next = np.zeros(1, np.float32), np.full(1, CHUNK_OVERLAP_RATIO, np.float32)
    offset_first, offset_next = np.zeros(1, np.int64), np.full(1, output_stride, np.int64)

    def make_binding(index, ratio, offset, out_view):
        binding = ort_session_A.io_binding()
        for name, array in (
            (in_name_A[0].name, near_buf),
            (in_name_A[1].name, far_buf),
            (in_name_A[2].name, windows[1 - index]),
            (in_name_A[3].name, ratio),
            (in_name_A[4].name, offset),
        ):
            binding.bind_ortvalue_input(name, onnxruntime.OrtValue.ortvalue_from_numpy(array))
        binding.bind_ortvalue_output(out_name_A[0].name, onnxruntime.OrtValue.ortvalue_from_numpy(out_view))
        binding.bind_ortvalue_output(out_name_A[1].name, onnxruntime.OrtValue.ortvalue_from_numpy(windows[index]))
        return binding

    print("\nRunning legacy RTAEC by ONNX Runtime (overlap inside the graph).")
    start_time = time.time()
    for k in range(num_windows):
        slice_start = k * input_stride
        np.copyto(near_buf, near_padded[:, :, slice_start:slice_start + INPUT_AUDIO_LENGTH])
        np.copyto(far_buf, far_padded[:, :, slice_start:slice_start + INPUT_AUDIO_LENGTH])
        out_start = k * output_stride
        if k == 0:
            binding = make_binding(0, ratio_first, offset_first, out_timeline[:, :, :OUTPUT_WINDOW_LENGTH])
        else:
            binding = make_binding(
                k % 2, ratio_next, offset_next, out_timeline[:, :, out_start:out_start + output_stride]
            )
        ort_session_A.run_with_iobinding(binding, run_options=run_options)
        if k > 0 and k == num_windows - 1:
            np.copyto(out_timeline[:, :, out_start + output_stride:], windows[k % 2][:, :, output_stride:])
        print(f"Complete: {100.0 * min(slice_start, original_input_length) / original_input_length:.3f}%")
    denoised_wav = out_timeline.reshape(-1)[:min_len].astype(np.float32)
    elapsed = time.time() - start_time
    print("Complete: 100.00%")

rtf = elapsed / (min_len / OUT_SAMPLE_RATE)
if output_dtype_np == np.int16:
    denoised_wav = denoised_wav * INV_INT16
sf.write(save_aec_output, np.clip(denoised_wav, -1.0, 1.0), OUT_SAMPLE_RATE, subtype='PCM_16')
print(f"\nAEC Process Complete.\n\nSaving to: {save_aec_output}.\n\nReal-Time Factor (RTF): {rtf:.4f}")


