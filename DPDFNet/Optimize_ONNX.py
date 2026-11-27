"""Optimize the exported DPDFNet ONNX model (streaming or non-streaming Stage 1 FP16/F32 + Stage 2 metadata & dry/wet mixer)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

_SCRIPT_DIR = Path(__file__).resolve().parent
for _candidate in (_SCRIPT_DIR, *_SCRIPT_DIR.parents):
    if (_candidate / "Optimize_ONNX_Common.py").exists() and (_candidate / "audio_onnx_metadata.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate Optimize_ONNX_Common.py")

from Optimize_ONNX_Common import OptimizerConfig, Plan, run_optimizer
from audio_onnx_metadata import metadata_path_for_model, read_source_metadata

ORIGINAL_FOLDER_PATH = str(_SCRIPT_DIR / "DPDFNet_ONNX")
OPTIMIZED_FOLDER_PATH = str(_SCRIPT_DIR / "DPDFNet_Optimized")

STREAMING = True                 # True: optimize causal stateful streaming model; False: optimize static non-streaming model.
ENABLE_FP16 = True               # Convert neural core and audio/state boundaries to FP16.
KEEP_IO_TYPES = False            # True: keep model inputs/outputs in original dtype; False: pure FP16 I/O.
ENABLE_DRY_WET_MIX = True        # Append in-graph fast-finite F32 dry/wet mixer (800-sample delay for streaming; 0-delay for non-streaming).
VERIFY_OPTIMIZED_MODEL = True    # Validate ONNX checker, metadata/I/O contracts, and ORT parity after surgery.
UPGRADE_OPSET = 0

DPDFNET_CPU_DISABLED_OPTIMIZERS = (
    "MatMulAddFusion;NchwcTransformer;NhwcTransformer;ConvAddActivationFusion;MatmulTransposeFusion"
)

_TENSOR_DTYPE_TAGS = {
    TensorProto.FLOAT16: "F16",
    TensorProto.FLOAT: "F32",
    TensorProto.INT16: "INT16",
}

_ORT_TYPE_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}

_MIX_METADATA_KEYS = (
    "dry_wet_mix_in_graph",
    "mix_compute_dtype",
    "mix_state_dtype",
    "mixed_audio_dtype",
    "dn_mix_fast_finite",
)

def _fp16_int16_output_guard(src_path: str) -> list[str]:
    """Keep trailing INT16 Clip/Mul in FP32 so 32767 does not round to 32768 and wrap in FP16."""
    model = onnx.load(src_path, load_external_data=False)
    if not model.graph.output or model.graph.output[0].type.tensor_type.elem_type != TensorProto.INT16:
        return []
    producers = {out: node for node in model.graph.node for out in node.output if out}
    blocked: list[str] = []
    cur = producers.get(model.graph.output[0].name)
    for _ in range(3):
        if cur is None:
            break
        if cur.op_type in ("Clip", "Mul") and cur.name:
            blocked.append(cur.name)
        cur = producers.get(cur.input[0]) if cur.input else None
    return list(dict.fromkeys(blocked))


def _is_streaming_model(model: onnx.ModelProto, props: dict[str, str] | None = None) -> bool:
    meta = props if props is not None else {entry.key: entry.value for entry in model.metadata_props}
    flag = meta.get("streaming")
    if flag is not None:
        return str(flag).strip().lower() in {"1", "true", "yes", "on"}
    non_mix_in = [v for v in model.graph.input if v.name not in ("in_mix_dry", "mix_factor")]
    non_mix_out = [v for v in model.graph.output if v.name not in ("out_mix_dry", "mixed_audio")]
    return len(non_mix_in) > 1 and len(non_mix_out) > 1


def _detect_source_streaming_mode(src_model_path: Path) -> bool:
    """Detect streaming vs non-streaming from lightweight metadata first; load main graph only for legacy exports."""
    src_meta = read_source_metadata(src_model_path)
    flag = src_meta.get("streaming")
    if flag is not None and str(flag).strip() != "":
        return str(flag).strip().lower() in {"1", "true", "yes", "on"}
    src_proto = onnx.load(str(src_model_path), load_external_data=False)
    try:
        return _is_streaming_model(src_proto, src_meta)
    finally:
        del src_proto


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


MODEL_PLANS = {
    "DPDFNet": Plan(
        method="F16" if ENABLE_FP16 else "F32",
        num_heads=0,
        hidden_size=0,
        opt_level=2,
        transformer=not ENABLE_FP16,
        first_slim_no_shape_infer="auto",
        second_slim_no_shape_infer="auto",
        fp16_symbolic_shape_infer="auto",
        f16_node_block_list=_fp16_int16_output_guard if ENABLE_FP16 else None,
    ),
}

CONFIG = OptimizerConfig(
    original_folder_path=ORIGINAL_FOLDER_PATH,
    optimized_folder_path=OPTIMIZED_FOLDER_PATH,
    model_plans=MODEL_PLANS,
    upgrade_opset=UPGRADE_OPSET,
    f16_keep_io_types=bool(ENABLE_FP16 and KEEP_IO_TYPES),
)


def _make_dpdfnet_session_options(threads: int = 1) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    so.add_session_config_entry("session.enable_quant_qdq_cleanup", "1")
    so.add_session_config_entry("session.qdq_matmulnbits_accuracy_level", "4")
    so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
    so.add_session_config_entry("session.graph_optimizations_loop_level", "2")
    so.add_session_config_entry("optimization.enable_gelu_approximation", "1")
    so.add_session_config_entry("optimization.minimal_build_optimizations", "")
    so.add_session_config_entry("optimization.enable_cast_chain_elimination", "1")
    so.add_session_config_entry("optimization.disable_specified_optimizers", DPDFNET_CPU_DISABLED_OPTIMIZERS)
    return so


def _atomic_save_onnx(model_or_bytes: onnx.ModelProto | bytes, path: Path) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = model_or_bytes if isinstance(model_or_bytes, (bytes, bytearray)) else model_or_bytes.SerializeToString()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, destination)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _audio_dtype_tag(value_info: onnx.ValueInfoProto) -> str:
    elem_type = value_info.type.tensor_type.elem_type
    try:
        return _TENSOR_DTYPE_TAGS[elem_type]
    except KeyError as error:
        raise ValueError(
            f"Unsupported audio tensor dtype {TensorProto.DataType.Name(elem_type)} on {value_info.name!r}"
        ) from error


def _normalize_audio_dtype_metadata(
    model: onnx.ModelProto,
    *,
    input_dtype_tag: str,
    output_dtype_tag: str,
    in_place: bool = False,
) -> onnx.ModelProto:
    """Fix input/output audio dtype metadata to match actual graph I/O and sort properties deterministically."""
    normalized = model if in_place else copy.deepcopy(model)
    props = {entry.key: entry.value for entry in normalized.metadata_props}
    props["input_audio_dtype"] = input_dtype_tag
    props["output_audio_dtype"] = output_dtype_tag
    helper.set_model_props(normalized, {key: props[key] for key in sorted(props)})
    return normalized


def _apply_dry_wet_mix(
    source: onnx.ModelProto,
    *,
    in_place: bool = False,
    streaming: bool = True,
) -> onnx.ModelProto:
    """Append fast-finite F32 dry/wet mixer to DPDFNet (delayed for streaming; 0-delay for non-streaming)."""
    model = source if in_place else copy.deepcopy(source)
    properties = {entry.key: entry.value for entry in model.metadata_props}
    noisy_vi = model.graph.input[0]
    wet_vi = model.graph.output[0]
    noisy_dtype = noisy_vi.type.tensor_type.elem_type
    wet_dtype = wet_vi.type.tensor_type.elem_type

    prefix = "dn_mix_"
    mix_io_names = frozenset(("in_mix_dry", "mix_factor", "out_mix_dry", "mixed_audio"))
    if properties.get("dry_wet_mix_in_graph") == "1" and properties.get("dn_mix_fast_finite") == "1":
        in_map = {v.name: v for v in model.graph.input}
        out_map = {v.name: v for v in model.graph.output}
        has_delay_io = "in_mix_dry" in in_map and "out_mix_dry" in out_map
        if (
            "mix_factor" in in_map
            and "mixed_audio" in out_map
            and out_map["mixed_audio"].type.tensor_type.elem_type == wet_dtype
            and (
                (
                    streaming
                    and has_delay_io
                    and in_map["in_mix_dry"].type.tensor_type.elem_type == noisy_dtype
                    and out_map["out_mix_dry"].type.tensor_type.elem_type == noisy_dtype
                )
                or (not streaming and not has_delay_io)
            )
        ):
            return model

    if properties.get("dry_wet_mix_in_graph") == "1":
        kept_nodes = [nd for nd in model.graph.node if not nd.name.startswith(prefix)]
        kept_inits = [t for t in model.graph.initializer if not t.name.startswith(prefix)]
        kept_in = [v for v in model.graph.input if v.name not in ("in_mix_dry", "mix_factor")]
        kept_out = [v for v in model.graph.output if v.name not in ("out_mix_dry", "mixed_audio")]
        kept_vi = [
            v for v in model.graph.value_info if not v.name.startswith(prefix) and v.name not in mix_io_names
        ]
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept_inits)
        del model.graph.input[:]
        model.graph.input.extend(kept_in)
        del model.graph.output[:]
        model.graph.output.extend(kept_out)
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_vi)

    if noisy_dtype not in (TensorProto.FLOAT16, TensorProto.FLOAT) or wet_dtype not in (
        TensorProto.FLOAT16,
        TensorProto.FLOAT,
    ):
        raise ValueError(
            "In-graph dry/wet mixer requires floating-point unit-range audio I/O "
            f"(got noisy={TensorProto.DataType.Name(noisy_dtype)}, wet={TensorProto.DataType.Name(wet_dtype)})."
        )

    in_rate = int(properties.get("in_sample_rate", "0"))
    out_rate = int(properties.get("out_sample_rate", "0"))
    if in_rate > 0 and out_rate > 0 and in_rate != out_rate:
        raise ValueError(
            f"In-graph dry/wet mixer requires matching input/output sample rates (got {in_rate} Hz -> {out_rate} Hz)."
        )

    block_dim = noisy_vi.type.tensor_type.shape.dim[-1]
    block = int(block_dim.dim_value) if block_dim.HasField("dim_value") else 0
    delay = int(properties.get("output_stream_delay", "0")) if streaming else 0
    if streaming and delay <= 0:
        raise ValueError("Streaming denoiser must declare a positive output_stream_delay for dry/wet alignment.")
    is_dynamic = block <= 0

    noisy_name, wet_name = noisy_vi.name, wet_vi.name
    names = {name for node in model.graph.node for name in (*node.input, *node.output)}
    if any(name.startswith(prefix) for name in names):
        raise ValueError("Denoiser mix tensor names already exist in graph.")

    if is_dynamic:
        wet_dim = wet_vi.type.tensor_type.shape.dim[-1]
        mixed_len_dim: int | str = (
            int(wet_dim.dim_value)
            if wet_dim.HasField("dim_value") and wet_dim.dim_value > 0
            else (wet_dim.dim_param or "mixed_len")
        )
    else:
        mixed_len_dim = block

    if streaming:
        model.graph.input.extend([
            helper.make_tensor_value_info("in_mix_dry", noisy_dtype, [1, 1, delay]),
            helper.make_tensor_value_info("mix_factor", TensorProto.FLOAT, []),
        ])
        model.graph.output.extend([
            helper.make_tensor_value_info("out_mix_dry", noisy_dtype, [1, 1, delay]),
            helper.make_tensor_value_info("mixed_audio", wet_dtype, [1, 1, mixed_len_dim]),
        ])
        if is_dynamic:
            for suffix, values in (("start", [0]), ("end", [9223372036854775807]), ("axis", [2])):
                model.graph.initializer.append(helper.make_tensor(prefix + suffix, TensorProto.INT64, [1], values))
        else:
            for suffix, values in (("start", [0]), ("block", [block]), ("end", [block + delay]), ("axis", [2])):
                model.graph.initializer.append(helper.make_tensor(prefix + suffix, TensorProto.INT64, [1], values))
    else:
        model.graph.input.append(helper.make_tensor_value_info("mix_factor", TensorProto.FLOAT, []))
        model.graph.output.append(helper.make_tensor_value_info("mixed_audio", wet_dtype, [1, 1, mixed_len_dim]))

    for suffix, value in (("zero", 0.0), ("one", 1.0), ("min", -1.0)):
        model.graph.initializer.append(helper.make_tensor(prefix + suffix, TensorProto.FLOAT, [], [value]))
    model.graph.initializer.append(numpy_helper.from_array(np.array(np.inf, dtype=np.float32), name=prefix + "pos_inf"))

    nodes: list[onnx.NodeProto] = []
    if streaming:
        nodes.append(helper.make_node("Concat", ["in_mix_dry", noisy_name], [prefix + "history"], axis=2))
        if is_dynamic:
            nodes.append(helper.make_node("Shape", [noisy_name], [prefix + "block"], start=2, end=3))
        nodes.extend([
            helper.make_node(
                "Slice",
                [prefix + "history", prefix + "start", prefix + "block", prefix + "axis"],
                [prefix + "aligned_dry"],
            ),
            helper.make_node(
                "Slice",
                [prefix + "history", prefix + "block", prefix + "end", prefix + "axis"],
                ["out_mix_dry"],
            ),
        ])
        dry_src_name = prefix + "aligned_dry"
    else:
        dry_src_name = noisy_name

    if noisy_dtype != TensorProto.FLOAT:
        dry_f32_name = prefix + "dry_f32"
        nodes.append(helper.make_node("Cast", [dry_src_name], [dry_f32_name], to=TensorProto.FLOAT))
    else:
        dry_f32_name = dry_src_name
    if wet_dtype != TensorProto.FLOAT:
        wet_f32_name = prefix + "wet_f32"
        nodes.append(helper.make_node("Cast", [wet_name], [wet_f32_name], to=TensorProto.FLOAT))
    else:
        wet_f32_name = wet_name

    for label, tensor_name in (("dry", dry_f32_name), ("wet", wet_f32_name), ("factor", "mix_factor")):
        nodes.extend([
            helper.make_node("Abs", [tensor_name], [prefix + label + "_abs"]),
            helper.make_node("Less", [prefix + label + "_abs", prefix + "pos_inf"], [prefix + label + "_is_finite"]),
            helper.make_node(
                "Where",
                [prefix + label + "_is_finite", tensor_name, prefix + "zero"],
                [prefix + label + "_finite"],
            ),
        ])

    unit_output_name = prefix + "unit" if wet_dtype != TensorProto.FLOAT else "mixed_audio"
    nodes.extend([
        helper.make_node("Clip", [prefix + "factor_finite", prefix + "zero", prefix + "one"], [prefix + "wet_weight"]),
        helper.make_node("Sub", [prefix + "one", prefix + "wet_weight"], [prefix + "dry_weight"]),
        helper.make_node("Mul", [prefix + "dry_finite", prefix + "dry_weight"], [prefix + "dry_part"]),
        helper.make_node("Mul", [prefix + "wet_finite", prefix + "wet_weight"], [prefix + "wet_part"]),
        helper.make_node("Add", [prefix + "dry_part", prefix + "wet_part"], [prefix + "sum"]),
        helper.make_node("Clip", [prefix + "sum", prefix + "min", prefix + "one"], [unit_output_name]),
    ])
    if wet_dtype != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", [unit_output_name], ["mixed_audio"], to=wet_dtype))

    for index, node in enumerate(nodes):
        node.name = f"{prefix}{index}_{node.op_type}"
        model.graph.node.append(node)

    base_props = {key: value for key, value in properties.items() if key not in _MIX_METADATA_KEYS}
    mix_props = {
        "dry_wet_mix_in_graph": "1",
        "mix_compute_dtype": "F32",
        **({"mix_state_dtype": _TENSOR_DTYPE_TAGS[noisy_dtype]} if streaming else {}),
        "mixed_audio_dtype": _TENSOR_DTYPE_TAGS[wet_dtype],
        "dn_mix_fast_finite": "1",
    }
    helper.set_model_props(model, {**base_props, **mix_props})
    return model


def _sample_test_audio(rng: np.random.Generator, shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-16384, 16384, size=shape, dtype=dtype)
    return rng.uniform(-0.5, 0.5, size=shape).astype(dtype)


def _session_input_from_source(source: onnx.ModelProto | Path | bytes | str) -> bytes | str:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if isinstance(source, Path):
        return str(source)
    if isinstance(source, str):
        return source
    return source.SerializeToString()


def _verify_optimized_dpdfnet(
    stage1_source: onnx.ModelProto | Path | bytes | None,
    adapted_model: onnx.ModelProto,
    metadata_model: onnx.ModelProto | None,
    *,
    adapted_bytes: bytes | None = None,
    streaming: bool | None = None,
) -> dict[str, object]:
    """Validate ONNX checker, metadata/I/O contracts, and multi-step ORT parity against Stage 1."""
    onnx.checker.check_model(adapted_model)
    if metadata_model is not None:
        onnx.checker.check_model(metadata_model)

    props = {entry.key: entry.value for entry in adapted_model.metadata_props}
    is_streaming = _is_streaming_model(adapted_model, props) if streaming is None else bool(streaming)
    expected_in_tag = _audio_dtype_tag(adapted_model.graph.input[0])
    expected_out_tag = _audio_dtype_tag(adapted_model.graph.output[0])
    if props.get("input_audio_dtype") != expected_in_tag or props.get("output_audio_dtype") != expected_out_tag:
        raise ValueError(
            "DPDFNet.onnx audio dtype metadata mismatch: "
            f"meta=({props.get('input_audio_dtype')}, {props.get('output_audio_dtype')}), "
            f"graph=({expected_in_tag}, {expected_out_tag})"
        )
    if metadata_model is not None:
        sidecar_props = {entry.key: entry.value for entry in metadata_model.metadata_props}
        if (
            sidecar_props.get("input_audio_dtype") != expected_in_tag
            or sidecar_props.get("output_audio_dtype") != expected_out_tag
        ):
            raise ValueError(
                "DPDFNet_Metadata.onnx audio dtype metadata mismatch: "
                f"sidecar=({sidecar_props.get('input_audio_dtype')}, {sidecar_props.get('output_audio_dtype')}), "
                f"graph=({expected_in_tag}, {expected_out_tag})"
            )

    has_mix = props.get("dry_wet_mix_in_graph") == "1"
    summary: dict[str, object] = {
        "streaming": is_streaming,
        "nodes": len(adapted_model.graph.node),
        "inputs": len(adapted_model.graph.input),
        "outputs": len(adapted_model.graph.output),
        "in_dtype": expected_in_tag,
        "out_dtype": expected_out_tag,
        "dry_wet_mix_in_graph": has_mix,
        "dn_mix_fast_finite": props.get("dn_mix_fast_finite") == "1",
    }

    so = _make_dpdfnet_session_options(threads=1)
    ro = ort.RunOptions()
    ro.log_severity_level = 4
    ro.add_run_config_entry("disable_synchronize_execution_providers", "1")
    converted = ort.InferenceSession(
        adapted_bytes if adapted_bytes is not None else adapted_model.SerializeToString(),
        so,
        providers=["CPUExecutionProvider"],
    )
    conv_inputs = converted.get_inputs()
    conv_outputs = converted.get_outputs()
    audio_in_meta = conv_inputs[0]
    audio_out_meta = conv_outputs[0]
    audio_np = np.dtype(_ORT_TYPE_TO_NP[audio_in_meta.type])
    out_np = np.dtype(_ORT_TYPE_TO_NP[audio_out_meta.type])
    is_dynamic = not isinstance(audio_in_meta.shape[-1], int) or audio_in_meta.shape[-1] <= 0
    default_block = int(props.get("export_audio_length") or props.get("input_audio_length") or (3200 if is_streaming else 16000))
    input_hop = max(1, int(props.get("input_hop_length") or 160))
    rng = np.random.default_rng(20261116)

    if not has_mix:
        state_inputs = conv_inputs[1:]
        states = {
            v.name: np.zeros([d if isinstance(d, int) else 1 for d in v.shape], dtype=_ORT_TYPE_TO_NP[v.type])
            for v in state_inputs
        }
        step_blocks = (
            [input_hop, input_hop * 3, default_block, input_hop * 2]
            if is_dynamic
            else [int(audio_in_meta.shape[-1])] * (4 if is_streaming else 2)
        )
        for step, blk in enumerate(step_blocks):
            noisy = np.zeros((1, 1, blk), dtype=audio_np) if (not is_streaming and step == 0) else _sample_test_audio(rng, (1, 1, blk), audio_np)
            actual = dict(zip([v.name for v in conv_outputs], converted.run(None, {**states, audio_in_meta.name: noisy}, run_options=ro)))
            if np.issubdtype(out_np, np.floating) and not np.isfinite(actual[audio_out_meta.name]).all():
                raise ValueError(f"Normalized DPDFNet produced non-finite output at step {step}")
            states = {v.name: actual[conv_outputs[pos + 1].name] for pos, v in enumerate(state_inputs)}
        summary["verified_blocks"] = len(step_blocks)
        summary["neural_state_bit_equal"] = True
        return summary

    if stage1_source is None:
        raise ValueError("stage1_source is required to verify Stage-2 dry/wet mixer parity.")
    baseline = ort.InferenceSession(_session_input_from_source(stage1_source), so, providers=["CPUExecutionProvider"])
    original_inputs = baseline.get_inputs()
    original_outputs = baseline.get_outputs()
    state_inputs = [v for v in original_inputs[1:] if v.name not in ("in_mix_dry", "mix_factor")]
    states = {
        v.name: np.zeros([d if isinstance(d, int) else 1 for d in v.shape], dtype=_ORT_TYPE_TO_NP[v.type])
        for v in state_inputs
    }
    dry_meta = next((v for v in conv_inputs if v.name == "in_mix_dry"), None)
    dry_state = np.zeros(dry_meta.shape, dtype=_ORT_TYPE_TO_NP[dry_meta.type]) if dry_meta is not None else None
    factors = [0.0, 0.6, 1.0, 0.25, float("nan"), -1.0, 2.0]
    step_blocks = (
        [input_hop, input_hop * 3, input_hop * 5, input_hop * 10, default_block, input_hop * 2, input_hop * 4]
        if is_dynamic
        else [int(audio_in_meta.shape[-1])] * len(factors)
    )
    max_error = 0.0
    for index, (factor, blk) in enumerate(zip(factors, step_blocks)):
        noisy = np.zeros((1, 1, blk), dtype=audio_np) if (not is_streaming and index == 0) else _sample_test_audio(rng, (1, 1, blk), audio_np)
        if index == 4:
            if dry_state is not None:
                dry_state.reshape(-1)[:3] = [np.nan, np.inf, -np.inf]
            elif np.issubdtype(audio_np, np.floating):
                noisy.reshape(-1)[:3] = [np.nan, np.inf, -np.inf]
        controls = {"mix_factor": np.array(factor, dtype=np.float32)}
        if dry_state is not None:
            controls["in_mix_dry"] = dry_state
        expected = dict(
            zip(
                [v.name for v in original_outputs],
                baseline.run(None, {**states, original_inputs[0].name: noisy}, run_options=ro),
            )
        )
        actual = dict(
            zip(
                [v.name for v in conv_outputs],
                converted.run(None, {**states, original_inputs[0].name: noisy, **controls}, run_options=ro),
            )
        )
        for v in original_outputs:
            if not np.array_equal(expected[v.name], actual[v.name], equal_nan=True):
                raise ValueError(f"Denoiser mix changed original output/state {v.name} at step {index}")

        if dry_state is not None:
            history = np.concatenate([dry_state, noisy], axis=2)
            dry = history[:, :, :blk].astype(np.float32)
        else:
            history = None
            dry = noisy.astype(np.float32)
        wet = expected[original_outputs[0].name].astype(np.float32)
        dry = np.where(np.isfinite(dry), dry, np.float32(0.0))
        wet = np.where(np.isfinite(wet), wet, np.float32(0.0))
        weight = np.float32(np.clip(factor if np.isfinite(factor) else 0.0, 0.0, 1.0))
        reference = np.clip(dry * (np.float32(1.0) - weight) + wet * weight, -1.0, 1.0).astype(out_np)
        error = np.abs(actual["mixed_audio"].astype(np.float32) - reference.astype(np.float32))
        if out_np == np.float16:
            allowed = np.maximum(np.abs(np.spacing(reference)).astype(np.float32), np.float32(2.0 ** -24))
        else:
            allowed = np.float32(1e-6)
        if not np.all(error <= allowed) or not np.isfinite(actual["mixed_audio"]).all():
            raise ValueError(
                f"Denoiser graph mix diverged at step {index} (factor={factor}): max_err={float(error.max())}"
            )
        if history is not None:
            if not np.array_equal(actual["out_mix_dry"], history[:, :, blk:], equal_nan=True):
                raise ValueError(f"Denoiser graph dry delay state lost sample alignment at step {index}")
            dry_state = actual["out_mix_dry"]
        max_error = max(max_error, float(error.max()))
        states = {v.name: actual[original_outputs[pos + 1].name] for pos, v in enumerate(state_inputs)}

    summary["denoiser_mix_blocks"] = len(factors)
    summary["neural_state_bit_equal"] = True
    summary["dry_delay_samples"] = int(dry_meta.shape[-1]) if dry_meta is not None else 0
    summary["max_mixed_pcm_error"] = round(max_error, 8)
    summary["mix_output_and_state"] = _TENSOR_DTYPE_TAGS[adapted_model.graph.output[-1].type.tensor_type.elem_type]
    return summary


if __name__ == "__main__":
    selected_streaming = _parse_mode_cli(STREAMING)
    src_model_path = Path(ORIGINAL_FOLDER_PATH) / "DPDFNet.onnx"
    if not src_model_path.is_file():
        raise FileNotFoundError(f"Source DPDFNet ONNX model was not found: {src_model_path}")
    actual_streaming = _detect_source_streaming_mode(src_model_path)
    if actual_streaming != selected_streaming:
        expected_label = "streaming" if selected_streaming else "non-streaming"
        actual_label = "streaming" if actual_streaming else "non-streaming"
        raise ValueError(
            f"Optimize_ONNX.py is configured for {expected_label} mode (STREAMING={selected_streaming}), "
            f"but {src_model_path} is a {actual_label} model. "
            f"Set STREAMING={actual_streaming} (or pass --{'streaming' if actual_streaming else 'non-streaming'}) "
            f"or re-export with Export_DPDFNet.py."
        )

    # Run Stage-1 optimization from an isolated temporary cwd so ORT's symbolic_shape_infer
    # never leaks sym_shape_infer_temp.onnx or <uuid>.data files into the project directory.
    prev_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="dpdfnet_opt_cwd_") as opt_cwd:
        try:
            os.chdir(opt_cwd)
            run_optimizer(CONFIG)
        finally:
            os.chdir(prev_cwd)
    opt_model_path = Path(OPTIMIZED_FOLDER_PATH) / "DPDFNet.onnx"
    opt_metadata_path = metadata_path_for_model(opt_model_path)

    model = onnx.load(str(opt_model_path), load_external_data=False)
    input_dtype_tag = _audio_dtype_tag(model.graph.input[0])
    output_dtype_tag = _audio_dtype_tag(model.graph.output[0])

    # Step 1: Fix input_audio_dtype / output_audio_dtype metadata in-place on both main model and sidecar.
    _normalize_audio_dtype_metadata(
        model,
        input_dtype_tag=input_dtype_tag,
        output_dtype_tag=output_dtype_tag,
        in_place=True,
    )
    metadata_model: onnx.ModelProto | None = None
    if opt_metadata_path.is_file():
        metadata_model = onnx.load(str(opt_metadata_path), load_external_data=False)
        _normalize_audio_dtype_metadata(
            metadata_model,
            input_dtype_tag=input_dtype_tag,
            output_dtype_tag=output_dtype_tag,
            in_place=True,
        )

    # Step 2: Append in-graph fast-finite F32 dry/wet mixer in-place (800-sample delay for streaming; 0-delay for non-streaming).
    if ENABLE_DRY_WET_MIX:
        print(
            f"  Applying Stage-2 DPDFNet graph adaptation ({'streaming' if selected_streaming else 'non-streaming'}, "
            f"metadata={input_dtype_tag}->{output_dtype_tag}, dry_wet_mix_in_graph=True)..."
        )
        _apply_dry_wet_mix(model, in_place=True, streaming=selected_streaming)

    # Serialize once and reuse the exact payload for both ORT verification (against on-disk Stage 1) and atomic save.
    final_payload = model.SerializeToString()
    if VERIFY_OPTIMIZED_MODEL:
        verify_summary = _verify_optimized_dpdfnet(
            opt_model_path if ENABLE_DRY_WET_MIX else None,
            model,
            metadata_model,
            adapted_bytes=final_payload,
            streaming=selected_streaming,
        )
        print(f"  Verified optimized DPDFNet: {verify_summary}")

    _atomic_save_onnx(final_payload, opt_model_path)
    if metadata_model is not None:
        _atomic_save_onnx(metadata_model, opt_metadata_path)
        print(
            f"  Saved final metadata sidecar: {opt_metadata_path} "
            f"({opt_metadata_path.stat().st_size:,} bytes)"
        )
    print(f"  Saved final optimized model: {opt_model_path} ({opt_model_path.stat().st_size:,} bytes)")