"""Run DPDFNet ONNX inference (causal stateful streaming or static non-streaming) with zero-copy IOBinding."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf
from pydub import AudioSegment

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "Example_Audio.py").exists() and (_candidate / "audio_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate Example_Audio.py and audio_onnx_metadata.py")
from Example_Audio import example_audio_path
from audio_onnx_metadata import (
    MetadataReader,
    REQUIRED_AUDIO_METADATA_KEYS,
    load_runtime_metadata,
    numpy_dtype_from_onnx_meta,
    resolve_onnx_shape,
    runtime_config_from_metadata,
    validate_audio_metadata,
)

_COMPLETE_DPDFNET_METADATA_KEYS = (
    *REQUIRED_AUDIO_METADATA_KEYS,
    "input_hop_length",
    "output_hop_length",
    "stream_chunk_hops",
    "stream_lookahead_hops",
    "input_stream_delay",
    "output_stream_delay",
)


parent_path = Path(__file__).resolve().parent
onnx_model_A = parent_path / "DPDFNet_Optimized" / "DPDFNet.onnx"
test_noisy_audio = Path(example_audio_path("denoise/speech_with_noise1.wav"))
save_denoised_audio = parent_path / "denoised.wav"


STREAMING = True  # True: causal stateful streaming engine; False: static windowed non-streaming engine.
ORT_Accelerate_Providers = []  # Choose one: CUDAExecutionProvider, OpenVINOExecutionProvider, DmlExecutionProvider.
ORT_LOG = False
ORT_FP16 = False
CPU_DISABLE_MATMUL_ADD_FUSION = True
CPU_DISABLE_NCHWC = True
CPU_DISABLE_NHWC = True  # Required by SessionPolicy::DPDFNET (eliminates 23 NHWC <-> NCHW Transpose pairs).
CPU_EXTRA_DISABLED_OPTIMIZERS = ["ConvAddActivationFusion", "MatmulTransposeFusion"]
MAX_THREADS = 1  # Streaming small-hop recurrent steps run fastest without multi-thread spin sync; 0 lets ORT choose.
DEVICE_ID = 0
DYNAMIC_STREAM_HOPS = 0  # Used only when STREAMING=True and DYNAMIC_AXES=True; 0 uses metadata stream_chunk_hops.
MIX_FACTOR = 1.0  # Dry/wet blend for Stage-2 models with in-graph mixer (0.0 = dry passthrough, 1.0 = full denoise).
NORMALIZE_AUDIO = False
NORMALIZE_TARGET_RMS = 4096.0
INV_INT16 = float(1.0 / 32768.0)


def _parse_cli_args(
    default_model_path: Path,
    default_mix_factor: float,
    default_streaming: bool = STREAMING,
) -> tuple[Path, float, bool]:
    model_arg: str | None = None
    mix_factor = float(default_mix_factor)
    streaming = bool(default_streaming)
    args = sys.argv[1:]
    idx = 0
    while idx < len(args):
        token = args[idx]
        if token == "--mix-factor":
            if idx + 1 >= len(args):
                raise ValueError("--mix-factor requires a numeric value.")
            mix_factor = float(args[idx + 1])
            idx += 2
        elif token.startswith("--mix-factor="):
            mix_factor = float(token.split("=", 1)[1])
            idx += 1
        elif token == "--streaming":
            streaming = True
            idx += 1
        elif token == "--non-streaming":
            streaming = False
            idx += 1
        elif token.startswith("-"):
            raise ValueError(f"Unknown option: {token}")
        elif model_arg is None:
            model_arg = token
            idx += 1
        else:
            raise ValueError(f"Unexpected extra positional argument: {token}")

    if model_arg is None:
        if not default_model_path.is_file():
            fallback = parent_path / "DPDFNet_ONNX" / default_model_path.name
            if fallback.is_file():
                return fallback, mix_factor, streaming
        return default_model_path, mix_factor, streaming
    candidate = Path(model_arg).expanduser()
    if candidate.is_dir():
        candidate = candidate / default_model_path.name
    return candidate, mix_factor, streaming


def resolve_model_path(candidate: Path) -> Path:
    candidate = candidate.expanduser()
    if candidate.is_dir():
        candidate = candidate / onnx_model_A.name
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"DPDFNet ONNX model was not found: {candidate}")
    return candidate


def _selected_provider() -> tuple[list[str], list[dict], str]:
    requested = set(ORT_Accelerate_Providers)
    if "OpenVINOExecutionProvider" in requested:
        options = {
            "device_type": "CPU",  # CPU, NPU, GPU, GPU.0, GPU.1
            "precision": "ACCURACY",  # FP32, FP16, ACCURACY
            "num_of_threads": MAX_THREADS if MAX_THREADS != 0 else 8,
            "num_streams": 1,
            "enable_opencl_throttling": False,
            "enable_qdq_optimizer": False,
            "disable_dynamic_shapes": False,
        }
        return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], [options, {}], "cpu"
    if "CUDAExecutionProvider" in requested:
        options = {
            "device_id": DEVICE_ID,
            "gpu_mem_limit": 24 * 1024 * 1024 * 1024,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "cudnn_conv_algo_search": "EXHAUSTIVE",
            "sdpa_kernel": "2",
            "use_tf32": "1",
            "fuse_conv_bias": "0",
            "cudnn_conv_use_max_workspace": "1",
            "cudnn_conv1d_pad_to_nc1d": "0",
            "tunable_op_enable": "0",
            "tunable_op_tuning_enable": "0",
            "tunable_op_max_tuning_duration_ms": 10,
            "do_copy_in_default_stream": "1",
            "enable_cuda_graph": "0",
            "prefer_nhwc": "0",
            "enable_skip_layer_norm_strict_mode": "0",
            "use_ep_level_unified_stream": "0",
        }
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], [options, {}], "cuda"
    if "DmlExecutionProvider" in requested:
        options = {
            "device_id": DEVICE_ID,
            "performance_preference": "high_performance",
            "device_filter": "gpu",
            "disable_metacommands": "false",
            "enable_graph_capture": "false",
            "enable_graph_serialization": "false",
        }
        return ["DmlExecutionProvider", "CPUExecutionProvider"], [options, {}], "dml"
    return ["CPUExecutionProvider"], [{}], "cpu"


def build_session_options(
    disabled_optimizers: list[str] | tuple[str, ...] | None = None,
) -> onnxruntime.SessionOptions:
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 0 if ORT_LOG else 4
    options.log_verbosity_level = 4
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = MAX_THREADS
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    if disabled_optimizers is not None:
        disabled_spec = ";".join(dict.fromkeys(disabled_optimizers))
    elif ORT_FP16:
        disabled_spec = "CastFloat16Transformer;FuseFp16InitializerToFp32NodeTransformer"
    else:
        disabled_spec = ""
    configs = {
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
        "optimization.disable_specified_optimizers": disabled_spec,
    }
    for key, value in configs.items():
        options.add_session_config_entry(key, value)
    return options


def build_run_options(*, disable_sync: bool = False) -> onnxruntime.RunOptions:
    options = onnxruntime.RunOptions()
    options.log_severity_level = 0 if ORT_LOG else 4
    options.log_verbosity_level = 4
    options.add_run_config_entry("disable_synchronize_execution_providers", "1" if disable_sync else "0")
    return options


def create_metadata_session(model_path: Path) -> onnxruntime.InferenceSession:
    """Create a minimal ORT_DISABLE_ALL session matching SessionPolicy::METADATA."""
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 0 if ORT_LOG else 4
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    return onnxruntime.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def create_session(model_path: Path) -> tuple[onnxruntime.InferenceSession, str, onnxruntime.RunOptions]:
    providers, provider_options, device_type = _selected_provider()
    cpu_only = providers == ["CPUExecutionProvider"]
    disabled_optimizers: list[str] = []
    if ORT_FP16:
        disabled_optimizers.extend(["CastFloat16Transformer", "FuseFp16InitializerToFp32NodeTransformer"])
    if cpu_only and CPU_DISABLE_MATMUL_ADD_FUSION:
        disabled_optimizers.append("MatMulAddFusion")
    if cpu_only and CPU_DISABLE_NCHWC:
        disabled_optimizers.append("NchwcTransformer")
    if cpu_only and CPU_DISABLE_NHWC:
        disabled_optimizers.append("NhwcTransformer")
    if cpu_only:
        disabled_optimizers.extend(CPU_EXTRA_DISABLED_OPTIMIZERS)
    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=build_session_options(disabled_optimizers=disabled_optimizers),
        providers=providers,
        provider_options=provider_options,
    )
    run_options = build_run_options(disable_sync=cpu_only and MAX_THREADS == 1)
    return session, device_type, run_options


def load_merged_metadata(
    model_path: Path,
    session: onnxruntime.InferenceSession,
) -> MetadataReader:
    """Resolve runtime metadata directly from main session when complete, else merge sidecar."""
    main_meta = session.get_modelmeta().custom_metadata_map or {}
    streaming_flag = main_meta.get("streaming")
    if streaming_flag is not None and str(streaming_flag).strip() != "":
        is_streaming_meta = str(streaming_flag).strip().lower() in {"1", "true", "yes", "on"}
    else:
        non_mix_in = sum(1 for v in session.get_inputs() if v.name not in ("in_mix_dry", "mix_factor"))
        non_mix_out = sum(1 for v in session.get_outputs() if v.name not in ("out_mix_dry", "mixed_audio"))
        is_streaming_meta = non_mix_in > 1 and non_mix_out > 1
    required_keys = _COMPLETE_DPDFNET_METADATA_KEYS if is_streaming_meta else REQUIRED_AUDIO_METADATA_KEYS
    if all(main_meta.get(key) not in {None, ""} for key in required_keys):
        return MetadataReader(main_meta)
    resolved_model = model_path.resolve()
    reader = load_runtime_metadata(
        resolved_model,
        lambda candidate: (
            session
            if Path(candidate).resolve() == resolved_model
            else create_metadata_session(Path(candidate))
        ),
    )
    if not main_meta:
        return reader
    merged = dict(reader.metadata)
    merged.update(main_meta)
    return MetadataReader(merged)


def _as_1d_array(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype == dtype and values.ndim == 1:
        return values
    return np.asarray(values, dtype=dtype).reshape(-1)


def _is_streaming_session(session: onnxruntime.InferenceSession, metadata: MetadataReader) -> bool:
    meta_streaming = metadata.optional_bool("streaming", None)
    if meta_streaming is not None:
        return bool(meta_streaming)
    non_mix_in = [v for v in session.get_inputs() if v.name not in ("in_mix_dry", "mix_factor")]
    non_mix_out = [v for v in session.get_outputs() if v.name not in ("out_mix_dry", "mixed_audio")]
    return len(non_mix_in) > 1 and len(non_mix_out) > 1


def _update_ortvalue(ort_value: onnxruntime.OrtValue, values: np.ndarray) -> None:
    values = np.ascontiguousarray(values)
    if hasattr(ort_value, "update_inplace"):
        ort_value.update_inplace(values)
    else:
        np.copyto(ort_value.numpy(), values)


def normalise_audio(audio: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Convert decoded int16 PCM to the dtype expected by the exported audio graph."""

    values = audio.astype(np.float32, copy=False)
    if NORMALIZE_AUDIO:
        rms = np.sqrt(np.mean(values * values, dtype=np.float32), dtype=np.float32)
        if rms > 0.0:
            values = values * (NORMALIZE_TARGET_RMS / (rms + 1e-7))
    if np.issubdtype(target_dtype, np.integer):
        limits = np.iinfo(target_dtype)
        return np.clip(values, limits.min, limits.max).astype(target_dtype, copy=False)
    return (values * INV_INT16).astype(target_dtype, copy=False)


class DPDFNetStreamer:
    """Zero-copy ping-pong IOBinding engine for true causal streaming DPDFNet ONNX models.

    Supports both Stage-0/Stage-1 neural streaming graphs (21 in / 21 out) and Stage-2 adapted
    graphs with an in-graph phase-aligned dry delay and fast-finite F32 dry/wet mixer (23 in / 23 out:
    ``in_mix_dry``/``out_mix_dry`` in the ping-pong state banks, persistent scalar ``mix_factor``,
    and bound ``mixed_audio`` output).
    """

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        metadata,
        *,
        device_type: str = "cpu",
        device_id: int = 0,
        run_options: onnxruntime.RunOptions | None = None,
        dynamic_stream_hops: int = 0,
        mix_factor: float = MIX_FACTOR,
        use_mixed_output: bool = True,
    ) -> None:
        self.session = session
        self.device_type = device_type
        self.device_id = int(device_id)
        self.run_options = run_options
        self._cpu_zero_copy = device_type == "cpu"

        runtime_config = runtime_config_from_metadata(metadata)
        self.in_sample_rate = int(runtime_config["IN_SAMPLE_RATE"])
        self.out_sample_rate = int(runtime_config["OUT_SAMPLE_RATE"])
        self.model_sample_rate = int(runtime_config["MODEL_SAMPLE_RATE"])
        self.hop_length = int(runtime_config["HOP_LENGTH"] or 160)

        self.input_hop_length = int(
            metadata.optional_int(
                "input_hop_length",
                max(1, int(round(self.hop_length * self.in_sample_rate / self.model_sample_rate))),
            )
        )
        self.output_hop_length = int(
            metadata.optional_int(
                "output_hop_length",
                max(1, int(round(self.hop_length * self.out_sample_rate / self.model_sample_rate))),
            )
        )
        lookahead_hops = int(metadata.optional_int("stream_lookahead_hops", 5))
        self.input_stream_delay = int(
            metadata.optional_int("input_stream_delay", lookahead_hops * self.input_hop_length)
        )
        self.output_stream_delay = int(
            metadata.optional_int("output_stream_delay", lookahead_hops * self.output_hop_length)
        )

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) < 2 or len(outputs) < 2:
            raise ValueError(
                "DPDFNetStreamer requires a stateful streaming ONNX graph with matching state inputs/outputs "
                f"(got {len(inputs)} inputs and {len(outputs)} outputs). Re-export with Export_DPDFNet.py."
            )
        self.audio_in_meta = inputs[0]
        self.audio_out_meta = outputs[0]

        self.mix_factor_in_meta = next((meta for meta in inputs[1:] if meta.name == "mix_factor"), None)
        self.mixed_audio_out_meta = next((meta for meta in outputs[1:] if meta.name == "mixed_audio"), None)
        if (self.mix_factor_in_meta is None) != (self.mixed_audio_out_meta is None):
            raise ValueError(
                "Incomplete in-graph dry/wet mixer contract: both 'mix_factor' input and "
                "'mixed_audio' output must be present together."
            )
        self.has_dry_wet_mix = self.mix_factor_in_meta is not None
        self.dn_mix_fast_finite = bool(metadata.optional_bool("dn_mix_fast_finite", False))
        self.use_mixed_output = bool(use_mixed_output and self.has_dry_wet_mix)

        self.state_in_metas = tuple(meta for meta in inputs[1:] if meta.name != "mix_factor")
        self.state_out_metas = tuple(meta for meta in outputs[1:] if meta.name != "mixed_audio")
        if len(self.state_in_metas) != len(self.state_out_metas) or not self.state_in_metas:
            raise ValueError(
                "DPDFNetStreamer requires matching recurrent state inputs and outputs "
                f"(got {len(self.state_in_metas)} state inputs and {len(self.state_out_metas)} state outputs)."
            )
        if self.has_dry_wet_mix:
            in_state_names = {meta.name for meta in self.state_in_metas}
            out_state_names = {meta.name for meta in self.state_out_metas}
            if "in_mix_dry" not in in_state_names or "out_mix_dry" not in out_state_names:
                raise ValueError("In-graph dry/wet mixer requires 'in_mix_dry' and 'out_mix_dry' delay states.")

        if len(self.audio_in_meta.shape) != 3 or len(self.audio_out_meta.shape) != 3:
            raise ValueError(
                f"Expected rank-3 mono audio I/O [1, 1, samples], got "
                f"{self.audio_in_meta.shape} -> {self.audio_out_meta.shape}."
            )
        if self.mixed_audio_out_meta is not None and len(self.mixed_audio_out_meta.shape) != 3:
            raise ValueError(
                f"Expected rank-3 mono mixed_audio output [1, 1, samples], got {self.mixed_audio_out_meta.shape}."
            )

        self.input_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.audio_in_meta))
        self.denoised_output_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.audio_out_meta))
        self.mixed_output_dtype = (
            np.dtype(numpy_dtype_from_onnx_meta(self.mixed_audio_out_meta))
            if self.mixed_audio_out_meta is not None
            else self.denoised_output_dtype
        )
        self.output_dtype = self.mixed_output_dtype if self.use_mixed_output else self.denoised_output_dtype
        supported_dtypes = {np.dtype(np.int16), np.dtype(np.float16), np.dtype(np.float32)}
        if (
            self.input_dtype not in supported_dtypes
            or self.denoised_output_dtype not in supported_dtypes
            or self.mixed_output_dtype not in supported_dtypes
        ):
            raise TypeError(
                f"Unsupported DPDFNet audio dtypes: input={self.input_dtype}, "
                f"denoised={self.denoised_output_dtype}, mixed={self.mixed_output_dtype}."
            )

        static_in = self.audio_in_meta.shape[2]
        self.dynamic_audio = not isinstance(static_in, int) or static_in <= 0
        if self.dynamic_audio:
            default_hops = int(metadata.optional_int("stream_chunk_hops", 1))
            self.chunk_hops = int(dynamic_stream_hops) if dynamic_stream_hops > 0 else max(1, default_hops)
        else:
            if int(static_in) % self.input_hop_length != 0:
                raise ValueError(
                    f"Static ONNX input length {static_in} is not divisible by input_hop_length={self.input_hop_length}."
                )
            self.chunk_hops = int(static_in) // self.input_hop_length

        self.chunk_in_samples = self.chunk_hops * self.input_hop_length
        self.chunk_out_samples = self.chunk_hops * self.output_hop_length

        # Persistent scalar mix_factor OrtValue (zero-copy mutated in-place on CPU).
        self._mix_factor_value = float(mix_factor)
        self._mix_factor_host: np.ndarray | None = None
        self._mix_factor_ort: onnxruntime.OrtValue | None = None
        if self.mix_factor_in_meta is not None:
            mf_shape = resolve_onnx_shape(self.mix_factor_in_meta, self.mix_factor_in_meta.shape)
            if math.prod(mf_shape) != 1:
                raise ValueError(f"Expected scalar mix_factor input, got shape {mf_shape}.")
            mf_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.mix_factor_in_meta))
            self._mix_factor_host = np.full(mf_shape, self._mix_factor_value, dtype=mf_dtype)
            self._mix_factor_ort = onnxruntime.OrtValue.ortvalue_from_numpy(
                self._mix_factor_host, self.device_type, self.device_id
            )

        # Validate state tensor pairs and pre-allocate persistent ping-pong OrtValue state banks.
        self._state_shapes: list[tuple[int, ...]] = []
        self._state_dtypes: list[np.dtype] = []
        for s_in, s_out in zip(self.state_in_metas, self.state_out_metas):
            in_shape = resolve_onnx_shape(s_in, s_in.shape)
            out_shape = resolve_onnx_shape(s_out, s_out.shape)
            in_dtype = np.dtype(numpy_dtype_from_onnx_meta(s_in))
            out_dtype = np.dtype(numpy_dtype_from_onnx_meta(s_out))
            if in_shape != out_shape or in_dtype != out_dtype:
                raise ValueError(
                    f"Mismatched streaming state pair {s_in.name!r} ({in_shape}/{in_dtype}) -> "
                    f"{s_out.name!r} ({out_shape}/{out_dtype})."
                )
            self._state_shapes.append(in_shape)
            self._state_dtypes.append(in_dtype)

        self._state_hosts: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
        self._state_ortvalues: tuple[list[onnxruntime.OrtValue], list[onnxruntime.OrtValue]] = ([], [])
        for bank in range(2):
            for shape, dtype in zip(self._state_shapes, self._state_dtypes):
                host_arr = np.zeros(shape, dtype=dtype)
                ort_val = onnxruntime.OrtValue.ortvalue_from_numpy(host_arr, self.device_type, self.device_id)
                self._state_hosts[bank].append(host_arr)
                self._state_ortvalues[bank].append(ort_val)

        self._io_cache: dict[
            int,
            tuple[
                np.ndarray,
                np.ndarray,
                onnxruntime.OrtValue,
                np.ndarray,
                np.ndarray,
                onnxruntime.OrtValue,
                np.ndarray | None,
                np.ndarray | None,
                onnxruntime.OrtValue | None,
                tuple[onnxruntime.IOBinding, onnxruntime.IOBinding],
            ],
        ] = {}
        self._parity = 0
        self._warmed_up = False
        self._pending_buf = np.empty(self.chunk_in_samples, dtype=self.input_dtype)
        self._pending_len = 0
        self._empty_out = np.empty(0, dtype=self.output_dtype)
        self._discard_remaining = self.output_stream_delay
        self._total_in_samples = 0
        self._total_out_emitted = 0
        self._io_for_hops(self.chunk_hops)

    @property
    def num_states(self) -> int:
        return len(self.state_in_metas)

    @property
    def total_state_elements(self) -> int:
        return sum(math.prod(shape) for shape in self._state_shapes)

    @property
    def state_bytes_per_bank(self) -> int:
        return sum(math.prod(shape) * dt.itemsize for shape, dt in zip(self._state_shapes, self._state_dtypes))

    @property
    def mix_factor(self) -> float:
        return self._mix_factor_value

    def set_mix_factor(self, factor: float) -> None:
        """Update the bound scalar mix_factor OrtValue in-place without rebinding."""
        self._mix_factor_value = float(factor)
        if self._mix_factor_host is not None and self._mix_factor_ort is not None:
            self._mix_factor_host[()] = self._mix_factor_value
            if not self._cpu_zero_copy:
                _update_ortvalue(self._mix_factor_ort, self._mix_factor_host)

    def _io_for_hops(self, hops: int):
        cached = self._io_cache.get(hops)
        if cached is not None:
            return cached
        in_samples = hops * self.input_hop_length
        out_samples = hops * self.output_hop_length
        in_shape = resolve_onnx_shape(self.audio_in_meta, (1, 1, in_samples))
        out_shape = resolve_onnx_shape(self.audio_out_meta, (1, 1, out_samples))
        in_host = np.zeros(in_shape, dtype=self.input_dtype)
        out_host = np.zeros(out_shape, dtype=self.denoised_output_dtype)
        in_flat = in_host.reshape(-1)
        out_flat = out_host.reshape(-1)
        in_ort = onnxruntime.OrtValue.ortvalue_from_numpy(in_host, self.device_type, self.device_id)
        out_ort = onnxruntime.OrtValue.ortvalue_from_numpy(out_host, self.device_type, self.device_id)

        mixed_host: np.ndarray | None = None
        mixed_flat: np.ndarray | None = None
        mixed_ort: onnxruntime.OrtValue | None = None
        if self.mixed_audio_out_meta is not None:
            mixed_shape = resolve_onnx_shape(self.mixed_audio_out_meta, (1, 1, out_samples))
            mixed_host = np.zeros(mixed_shape, dtype=self.mixed_output_dtype)
            mixed_flat = mixed_host.reshape(-1)
            mixed_ort = onnxruntime.OrtValue.ortvalue_from_numpy(mixed_host, self.device_type, self.device_id)

        bindings = []
        for parity in range(2):
            binding = self.session.io_binding()
            binding.bind_ortvalue_input(self.audio_in_meta.name, in_ort)
            for meta, state_ort in zip(self.state_in_metas, self._state_ortvalues[parity]):
                binding.bind_ortvalue_input(meta.name, state_ort)
            if self.mix_factor_in_meta is not None and self._mix_factor_ort is not None:
                binding.bind_ortvalue_input(self.mix_factor_in_meta.name, self._mix_factor_ort)
            binding.bind_ortvalue_output(self.audio_out_meta.name, out_ort)
            for meta, state_ort in zip(self.state_out_metas, self._state_ortvalues[1 - parity]):
                binding.bind_ortvalue_output(meta.name, state_ort)
            if self.mixed_audio_out_meta is not None and mixed_ort is not None:
                binding.bind_ortvalue_output(self.mixed_audio_out_meta.name, mixed_ort)
            bindings.append(binding)

        entry = (
            in_host,
            in_flat,
            in_ort,
            out_host,
            out_flat,
            out_ort,
            mixed_host,
            mixed_flat,
            mixed_ort,
            (bindings[0], bindings[1]),
        )
        self._io_cache[hops] = entry
        return entry

    def reset(self) -> None:
        """Zero the active state bank (including in_mix_dry) and reset FIFO counters without reallocating."""

        for host_arr, ort_val in zip(self._state_hosts[0], self._state_ortvalues[0]):
            host_arr.fill(0)
            if not self._cpu_zero_copy:
                _update_ortvalue(ort_val, host_arr)
        self._parity = 0
        self._pending_len = 0
        self._discard_remaining = self.output_stream_delay
        self._total_in_samples = 0
        self._total_out_emitted = 0

    def _step_hops_view(self, chunk_1d: np.ndarray, hops: int) -> np.ndarray:
        """Internal zero-copy step returning a direct view into the bound CPU output buffer."""

        in_host, in_flat, in_ort, _out_host, out_flat, out_ort, _mixed_host, mixed_flat, mixed_ort, bindings = (
            self._io_for_hops(hops)
        )
        samples = _as_1d_array(chunk_1d, self.input_dtype)
        if samples.size != in_flat.size:
            raise ValueError(f"Expected {in_flat.size} samples for {hops} hops, got {samples.size}.")
        if self._cpu_zero_copy:
            np.copyto(in_flat, samples)
        else:
            _update_ortvalue(in_ort, samples.reshape(in_host.shape))
        self.session.run_with_iobinding(bindings[self._parity], run_options=self.run_options)
        self._parity ^= 1
        self._warmed_up = True
        if self.use_mixed_output and mixed_flat is not None and mixed_ort is not None:
            return mixed_flat if self._cpu_zero_copy else mixed_ort.numpy().reshape(-1)
        return out_flat if self._cpu_zero_copy else out_ort.numpy().reshape(-1)

    def step_hops(self, chunk_1d: np.ndarray, hops: int, *, copy: bool = True) -> np.ndarray:
        """Run one hop-aligned streaming step with zero-copy ping-pong state feedback.

        Returns an owned copy by default (``copy=True``) so callers retaining outputs across
        consecutive steps are never corrupted by CPU bound-buffer reuse. Pass ``copy=False``
        only when the returned slice is consumed immediately before the next step.
        """

        view = self._step_hops_view(chunk_1d, hops)
        return view.copy() if (copy and self._cpu_zero_copy) else view

    def _run_chunk_blocks(self, samples: np.ndarray, *, count_as_input: bool) -> np.ndarray:
        n = samples.size
        if n == 0:
            return self._empty_out
        if count_as_input:
            self._total_in_samples += n

        step_in = self.chunk_in_samples
        step_out = self.chunk_out_samples
        pending_len = self._pending_len
        total_avail = pending_len + n

        if total_avail < step_in:
            self._pending_buf[pending_len : pending_len + n] = samples
            self._pending_len = total_avail
            return self._empty_out

        num_steps = total_avail // step_in
        total_out = num_steps * step_out
        discard = min(self._discard_remaining, total_out)
        self._discard_remaining -= discard
        out_len = total_out - discard
        produced = np.empty(out_len, dtype=self.output_dtype) if out_len > 0 else self._empty_out

        src_offset = 0
        out_cursor = 0
        skip = discard
        hops = self.chunk_hops
        for step_idx in range(num_steps):
            if step_idx == 0 and pending_len > 0:
                need = step_in - pending_len
                self._pending_buf[pending_len:step_in] = samples[:need]
                step_view = self._step_hops_view(self._pending_buf, hops)
                src_offset = need
            else:
                step_view = self._step_hops_view(samples[src_offset : src_offset + step_in], hops)
                src_offset += step_in

            if skip >= step_out:
                skip -= step_out
            elif skip > 0:
                take = step_out - skip
                produced[out_cursor : out_cursor + take] = step_view[skip:]
                out_cursor += take
                skip = 0
            else:
                produced[out_cursor : out_cursor + step_out] = step_view
                out_cursor += step_out

        rem = n - src_offset
        if rem > 0:
            self._pending_buf[:rem] = samples[src_offset:]
        self._pending_len = rem
        if count_as_input:
            self._total_out_emitted += out_len
        return produced

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Push an arbitrary-length 1-D chunk and return any ready delay-compensated output samples."""

        samples = _as_1d_array(chunk, self.input_dtype)
        return self._run_chunk_blocks(samples, count_as_input=True)

    def flush(self) -> np.ndarray:
        """Drain any partial input and the causal lookahead tail at end-of-stream (idempotent)."""

        real_pending = self._pending_len
        target_total_out = int(round(self._total_in_samples * self.out_sample_rate / self.in_sample_rate))
        target_extra_out = target_total_out - self._total_out_emitted
        if target_extra_out <= 0:
            self._pending_len = 0
            return self._empty_out

        total_needed_in = real_pending + self.input_stream_delay
        padded_steps = max(1, math.ceil(total_needed_in / self.chunk_in_samples))
        pad_len = padded_steps * self.chunk_in_samples - real_pending
        drained = self._run_chunk_blocks(np.zeros(pad_len, dtype=self.input_dtype), count_as_input=False)
        result = drained[:target_extra_out]
        self._total_out_emitted += result.size
        return result

    def denoise_waveform(
        self,
        audio_1d: np.ndarray,
        *,
        mix_factor: float | None = None,
        use_mixed_output: bool | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Stream an entire 1-D waveform with zero-allocation hot-loop IOBinding and exact length alignment."""

        source_samples = _as_1d_array(audio_1d, self.input_dtype)
        source_length = int(source_samples.size)
        if source_length < 1:
            raise ValueError("Cannot process an empty audio waveform.")

        if mix_factor is not None:
            self.set_mix_factor(mix_factor)
        select_mixed = (
            self.use_mixed_output if use_mixed_output is None else bool(use_mixed_output)
        ) and self.has_dry_wet_mix

        in_host, in_flat, in_ort, _out_host, out_flat, out_ort, _mixed_host, mixed_flat, mixed_ort, bindings = (
            self._io_for_hops(self.chunk_hops)
        )
        step_in = self.chunk_in_samples
        step_out = self.chunk_out_samples
        active_out_flat = mixed_flat if (select_mixed and mixed_flat is not None) else out_flat
        active_out_ort = mixed_ort if (select_mixed and mixed_ort is not None) else out_ort

        # Warm up bound ORT buffers once per streamer instance, then reset cleanly before timed streaming.
        if not self._warmed_up:
            in_flat.fill(0)
            if not self._cpu_zero_copy:
                _update_ortvalue(in_ort, in_host)
            self.session.run_with_iobinding(bindings[0], run_options=self.run_options)
            self._warmed_up = True
        self.reset()

        total_in_needed = source_length + self.input_stream_delay
        num_steps = max(1, math.ceil(total_in_needed / step_in))
        target_output_length = int(round(source_length * self.out_sample_rate / self.in_sample_rate))
        delay = self.output_stream_delay
        out_end_target = delay + target_output_length
        aligned = np.empty(target_output_length, dtype=active_out_flat.dtype)

        cpu_direct = self._cpu_zero_copy
        session = self.session
        run_options = self.run_options
        parity = 0
        in_is_zero = False

        start_time = time.perf_counter()
        for step_idx in range(num_steps):
            in_offset = step_idx * step_in
            out_offset = step_idx * step_out
            if in_offset + step_in <= source_length:
                block_slice = source_samples[in_offset : in_offset + step_in]
                if cpu_direct:
                    np.copyto(in_flat, block_slice)
                else:
                    _update_ortvalue(in_ort, block_slice.reshape(in_host.shape))
                in_is_zero = False
            elif in_offset < source_length:
                avail = source_length - in_offset
                in_flat[:avail] = source_samples[in_offset:source_length]
                in_flat[avail:] = 0
                if not cpu_direct:
                    _update_ortvalue(in_ort, in_host)
                in_is_zero = False
            elif not in_is_zero:
                in_flat.fill(0)
                if not cpu_direct:
                    _update_ortvalue(in_ort, in_host)
                in_is_zero = True

            session.run_with_iobinding(bindings[parity], run_options=run_options)
            parity ^= 1

            lo = delay if out_offset < delay else out_offset
            hi = out_offset + step_out
            if hi > out_end_target:
                hi = out_end_target
            if hi > lo:
                step_out_view = active_out_flat if cpu_direct else active_out_ort.numpy().reshape(-1)
                aligned[lo - delay : hi - delay] = step_out_view[lo - out_offset : hi - out_offset]

        elapsed = time.perf_counter() - start_time
        self._parity = parity
        return aligned, num_steps, elapsed


class DPDFNetStaticProcessor:
    """Pre-bound zero-copy IOBinding engine for static non-streaming DPDFNet ONNX models.

    Supports both Stage-0/Stage-1 (1 in / 1 out) and Stage-2 adapted graphs with an in-graph
    0-delay fast-finite F32 dry/wet mixer (2 in / 2 out: ``mix_factor`` and ``mixed_audio``).
    """

    def __init__(
        self,
        session: onnxruntime.InferenceSession,
        metadata: MetadataReader,
        *,
        device_type: str = "cpu",
        device_id: int = 0,
        run_options: onnxruntime.RunOptions | None = None,
        mix_factor: float = MIX_FACTOR,
        use_mixed_output: bool = True,
    ) -> None:
        self.session = session
        self.device_type = device_type
        self.device_id = int(device_id)
        self.run_options = run_options
        self._cpu_zero_copy = device_type == "cpu"

        runtime_config = runtime_config_from_metadata(metadata)
        self.in_sample_rate = int(runtime_config["IN_SAMPLE_RATE"])
        self.out_sample_rate = int(runtime_config["OUT_SAMPLE_RATE"])
        self.input_to_output_scale = float(runtime_config["INPUT_TO_OUTPUT_SCALE"])

        inputs = session.get_inputs()
        outputs = session.get_outputs()
        self.audio_in_meta = inputs[0]
        self.audio_out_meta = outputs[0]
        self.mix_factor_in_meta = next((m for m in inputs[1:] if m.name == "mix_factor"), None)
        self.mixed_audio_out_meta = next((m for m in outputs[1:] if m.name == "mixed_audio"), None)
        if (self.mix_factor_in_meta is None) != (self.mixed_audio_out_meta is None):
            raise ValueError("Incomplete in-graph dry/wet mixer contract on non-streaming model.")
        extra_in = [m.name for m in inputs[1:] if m.name != "mix_factor"]
        extra_out = [m.name for m in outputs[1:] if m.name != "mixed_audio"]
        if extra_in or extra_out:
            raise ValueError(
                f"Expected static non-streaming DPDFNet without recurrent states, got extra I/O {extra_in} -> {extra_out}."
            )
        self.has_dry_wet_mix = self.mix_factor_in_meta is not None
        self.dn_mix_fast_finite = bool(metadata.optional_bool("dn_mix_fast_finite", False))
        self.use_mixed_output = bool(use_mixed_output and self.has_dry_wet_mix)

        self.in_shape = resolve_onnx_shape(self.audio_in_meta, self.audio_in_meta.shape)
        self.out_shape = resolve_onnx_shape(self.audio_out_meta, self.audio_out_meta.shape)
        if len(self.in_shape) != 3 or len(self.out_shape) != 3 or self.in_shape[:2] != (1, 1) or self.out_shape[:2] != (1, 1):
            raise ValueError(f"Expected static mono audio I/O [1, 1, N], got {self.in_shape} -> {self.out_shape}.")
        self.window_in_samples = int(self.in_shape[-1])
        self.window_out_samples = int(self.out_shape[-1])

        self.input_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.audio_in_meta))
        self.denoised_output_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.audio_out_meta))
        self.mixed_output_dtype = (
            np.dtype(numpy_dtype_from_onnx_meta(self.mixed_audio_out_meta))
            if self.mixed_audio_out_meta is not None
            else self.denoised_output_dtype
        )
        self.output_dtype = self.mixed_output_dtype if self.use_mixed_output else self.denoised_output_dtype
        supported_dtypes = {np.dtype(np.int16), np.dtype(np.float16), np.dtype(np.float32)}
        if (
            self.input_dtype not in supported_dtypes
            or self.denoised_output_dtype not in supported_dtypes
            or self.mixed_output_dtype not in supported_dtypes
        ):
            raise TypeError(
                f"Unsupported DPDFNet audio dtypes: input={self.input_dtype}, "
                f"denoised={self.denoised_output_dtype}, mixed={self.mixed_output_dtype}."
            )

        self._in_host = np.zeros(self.in_shape, dtype=self.input_dtype)
        self._out_host = np.zeros(self.out_shape, dtype=self.denoised_output_dtype)
        self._in_flat = self._in_host.reshape(-1)
        self._out_flat = self._out_host.reshape(-1)
        self._in_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._in_host, self.device_type, self.device_id)
        self._out_ort = onnxruntime.OrtValue.ortvalue_from_numpy(self._out_host, self.device_type, self.device_id)

        self._mix_factor_value = float(mix_factor)
        self._mix_factor_host: np.ndarray | None = None
        self._mix_factor_ort: onnxruntime.OrtValue | None = None
        self._mixed_host: np.ndarray | None = None
        self._mixed_flat: np.ndarray | None = None
        self._mixed_ort: onnxruntime.OrtValue | None = None
        if self.mix_factor_in_meta is not None and self.mixed_audio_out_meta is not None:
            mf_shape = resolve_onnx_shape(self.mix_factor_in_meta, self.mix_factor_in_meta.shape)
            mf_dtype = np.dtype(numpy_dtype_from_onnx_meta(self.mix_factor_in_meta))
            self._mix_factor_host = np.full(mf_shape, self._mix_factor_value, dtype=mf_dtype)
            self._mix_factor_ort = onnxruntime.OrtValue.ortvalue_from_numpy(
                self._mix_factor_host, self.device_type, self.device_id
            )
            mixed_shape = resolve_onnx_shape(self.mixed_audio_out_meta, self.mixed_audio_out_meta.shape)
            self._mixed_host = np.zeros(mixed_shape, dtype=self.mixed_output_dtype)
            self._mixed_flat = self._mixed_host.reshape(-1)
            self._mixed_ort = onnxruntime.OrtValue.ortvalue_from_numpy(
                self._mixed_host, self.device_type, self.device_id
            )

        self._binding = self.session.io_binding()
        self._binding.bind_ortvalue_input(self.audio_in_meta.name, self._in_ort)
        if self.mix_factor_in_meta is not None and self._mix_factor_ort is not None:
            self._binding.bind_ortvalue_input(self.mix_factor_in_meta.name, self._mix_factor_ort)
        self._binding.bind_ortvalue_output(self.audio_out_meta.name, self._out_ort)
        if self.mixed_audio_out_meta is not None and self._mixed_ort is not None:
            self._binding.bind_ortvalue_output(self.mixed_audio_out_meta.name, self._mixed_ort)
        self._warmed_up = False

    @property
    def mix_factor(self) -> float:
        return self._mix_factor_value

    def set_mix_factor(self, factor: float) -> None:
        self._mix_factor_value = float(factor)
        if self._mix_factor_host is not None and self._mix_factor_ort is not None:
            self._mix_factor_host[()] = self._mix_factor_value
            if not self._cpu_zero_copy:
                _update_ortvalue(self._mix_factor_ort, self._mix_factor_host)

    def process_window(self, window_1d: np.ndarray, *, copy: bool = True) -> np.ndarray:
        """Run one static window; returns an owned copy by default so CPU buffer reuse never aliases."""
        samples = _as_1d_array(window_1d, self.input_dtype)
        if samples.size != self.window_in_samples:
            raise ValueError(f"Expected {self.window_in_samples} samples per window, got {samples.size}.")
        if self._cpu_zero_copy:
            np.copyto(self._in_flat, samples)
        else:
            _update_ortvalue(self._in_ort, samples.reshape(self.in_shape))
        self.session.run_with_iobinding(self._binding, run_options=self.run_options)
        self._warmed_up = True
        if self.use_mixed_output and self._mixed_flat is not None and self._mixed_ort is not None:
            view = self._mixed_flat if self._cpu_zero_copy else self._mixed_ort.numpy().reshape(-1)
        else:
            view = self._out_flat if self._cpu_zero_copy else self._out_ort.numpy().reshape(-1)
        return view.copy() if (copy and self._cpu_zero_copy) else view

    def denoise_waveform(
        self,
        audio_1d: np.ndarray,
        *,
        mix_factor: float | None = None,
        use_mixed_output: bool | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Denoise an entire 1-D waveform with pre-bound zero-copy IOBinding and zero upfront padding copy."""
        source_samples = _as_1d_array(audio_1d, self.input_dtype)
        source_length = int(source_samples.size)
        if source_length < 1:
            raise ValueError("Cannot process an empty audio waveform.")
        if mix_factor is not None:
            self.set_mix_factor(mix_factor)
        select_mixed = (
            self.use_mixed_output if use_mixed_output is None else bool(use_mixed_output)
        ) and self.has_dry_wet_mix

        active_out_flat = self._mixed_flat if (select_mixed and self._mixed_flat is not None) else self._out_flat
        active_out_ort = self._mixed_ort if (select_mixed and self._mixed_ort is not None) else self._out_ort

        if not self._warmed_up:
            self._in_flat.fill(0)
            if not self._cpu_zero_copy:
                _update_ortvalue(self._in_ort, self._in_host)
            self.session.run_with_iobinding(self._binding, run_options=self.run_options)
            self._warmed_up = True

        win_in = self.window_in_samples
        win_out = self.window_out_samples
        num_windows = max(1, math.ceil(source_length / win_in))
        target_output_length = int(round(source_length * self.input_to_output_scale))
        output = np.empty(target_output_length, dtype=active_out_flat.dtype)

        cpu_direct = self._cpu_zero_copy
        in_flat = self._in_flat
        session = self.session
        binding = self._binding
        run_options = self.run_options

        start_time = time.perf_counter()
        for win_idx in range(num_windows):
            in_start = win_idx * win_in
            avail = min(win_in, source_length - in_start)
            if avail == win_in:
                block_slice = source_samples[in_start : in_start + win_in]
                if cpu_direct:
                    np.copyto(in_flat, block_slice)
                else:
                    _update_ortvalue(self._in_ort, block_slice.reshape(self.in_shape))
            else:
                in_flat[:avail] = source_samples[in_start:source_length]
                in_flat[avail:] = 0
                if not cpu_direct:
                    _update_ortvalue(self._in_ort, self._in_host)

            session.run_with_iobinding(binding, run_options=run_options)

            out_start = win_idx * win_out
            take = min(win_out, target_output_length - out_start)
            if take > 0:
                step_out_view = active_out_flat if cpu_direct else active_out_ort.numpy().reshape(-1)
                output[out_start : out_start + take] = step_out_view[:take]
        elapsed = time.perf_counter() - start_time
        return output, num_windows, elapsed


def main() -> None:
    cli_model_path, cli_mix_factor, cli_streaming = _parse_cli_args(onnx_model_A, MIX_FACTOR, STREAMING)
    model_path = resolve_model_path(cli_model_path)
    input_path = test_noisy_audio.expanduser().resolve()
    output_path = save_denoised_audio.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input audio was not found: {input_path}")

    session, device_type, run_options = create_session(model_path)
    metadata = load_merged_metadata(model_path, session)
    validate_audio_metadata(metadata, session)

    actual_streaming = _is_streaming_session(session, metadata)
    if actual_streaming != cli_streaming:
        expected_label = "streaming" if cli_streaming else "non-streaming"
        actual_label = "streaming" if actual_streaming else "non-streaming"
        raise ValueError(
            f"Inference_DPDFNet_ONNX.py is configured for {expected_label} mode (STREAMING={cli_streaming}), "
            f"but {model_path} is a {actual_label} model. "
            f"Set STREAMING={actual_streaming} (or pass --{'streaming' if actual_streaming else 'non-streaming'})."
        )

    print(f"\nUsable Providers: {session.get_providers()}")
    print(f"Model: {model_path}")

    if cli_streaming:
        processor = DPDFNetStreamer(
            session,
            metadata,
            device_type=device_type,
            device_id=DEVICE_ID,
            run_options=run_options,
            dynamic_stream_hops=DYNAMIC_STREAM_HOPS,
            mix_factor=cli_mix_factor,
        )
        mix_desc = (
            f"; in-graph dry/wet mix: mix_factor={processor.mix_factor:.3f}, "
            f"fast_finite={int(processor.dn_mix_fast_finite)}, "
            f"selected={'mixed_audio' if processor.use_mixed_output else 'denoised_audio'}"
            if processor.has_dry_wet_mix
            else ""
        )
        print(
            f"DPDFNet streaming profile: {metadata.string('model_name', required=True)}; "
            f"input={processor.in_sample_rate} Hz/{processor.input_dtype.name}, "
            f"output={processor.out_sample_rate} Hz/{processor.output_dtype.name}{mix_desc}"
        )
        print(
            f"Streaming step: {processor.chunk_in_samples} in -> {processor.chunk_out_samples} out samples "
            f"({processor.chunk_hops * 10} ms/step); "
            f"zero-copy ping-pong states: {processor.num_states} tensors "
            f"({processor.total_state_elements} values / {processor.state_bytes_per_bank / 1024.0:.1f} KB); "
            f"lookahead delay: {processor.output_stream_delay} samples"
        )
    else:
        processor = DPDFNetStaticProcessor(
            session,
            metadata,
            device_type=device_type,
            device_id=DEVICE_ID,
            run_options=run_options,
            mix_factor=cli_mix_factor,
        )
        mix_desc = (
            f"; in-graph 0-delay dry/wet mix: mix_factor={processor.mix_factor:.3f}, "
            f"fast_finite={int(processor.dn_mix_fast_finite)}, "
            f"selected={'mixed_audio' if processor.use_mixed_output else 'denoised_audio'}"
            if processor.has_dry_wet_mix
            else ""
        )
        print(
            f"DPDFNet non-streaming profile: {metadata.string('model_name', required=True)}; "
            f"input={processor.in_sample_rate} Hz/{processor.input_dtype.name}, "
            f"output={processor.out_sample_rate} Hz/{processor.output_dtype.name}{mix_desc}"
        )
        print(
            f"Static audio window: {processor.window_in_samples} in -> {processor.window_out_samples} out samples "
            f"(pre-bound zero-copy IOBinding)"
        )

    audio_segment = (
        AudioSegment.from_file(str(input_path))
        .set_frame_rate(processor.in_sample_rate)
        .set_channels(1)
        .set_sample_width(2)
    )
    source_pcm = np.asarray(audio_segment.get_array_of_samples(), dtype=np.int16)
    if source_pcm.size == 0:
        raise ValueError("Cannot process an empty audio file.")
    audio = normalise_audio(source_pcm, processor.input_dtype)

    denoised_audio, num_steps, elapsed = processor.denoise_waveform(audio)
    if denoised_audio.dtype == np.float16:
        denoised_audio = denoised_audio.astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(output_path),
        denoised_audio,
        processor.out_sample_rate,
        subtype="PCM_16" if processor.output_dtype == np.int16 else "FLOAT",
    )
    duration_seconds = denoised_audio.size / processor.out_sample_rate
    rtf = elapsed / duration_seconds if duration_seconds > 0 else float("inf")
    if cli_streaming:
        ms_per_step = (elapsed * 1000.0 / num_steps) if num_steps > 0 else 0.0
        print(
            f"\nStreaming denoise complete.\n\nSaving to: {output_path}\n\n"
            f"Steps: {num_steps} ({ms_per_step:.3f} ms/step); audio: {duration_seconds:.3f} s; streaming RTF: {rtf:.4f}"
        )
    else:
        ms_per_win = (elapsed * 1000.0 / num_steps) if num_steps > 0 else 0.0
        print(
            f"\nNon-streaming denoise complete.\n\nSaving to: {output_path}\n\n"
            f"Windows: {num_steps} ({ms_per_win:.3f} ms/window); audio: {duration_seconds:.3f} s; end-to-end RTF: {rtf:.4f}"
        )


if __name__ == "__main__":
    main()