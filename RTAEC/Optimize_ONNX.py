"""Optimize the exported RTAEC ONNX model (Stage 1 FP16 + Stage 2 boundary & zero-far fast-path)."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
import onnxslim

_SCRIPT_DIR = Path(__file__).resolve().parent
for _candidate in (_SCRIPT_DIR, *_SCRIPT_DIR.parents):
    if (_candidate / "Optimize_ONNX_Common.py").exists() and (_candidate / "audio_onnx_metadata.py").exists():
        sys.path.insert(0, str(_candidate))
        break
else:
    raise RuntimeError("Could not locate Optimize_ONNX_Common.py")

from Optimize_ONNX_Common import OptimizerConfig, Plan, run_optimizer

ORIGINAL_FOLDER_PATH = str(_SCRIPT_DIR / "RTAEC_ONNX")
OPTIMIZED_FOLDER_PATH = str(_SCRIPT_DIR / "RTAEC_Optimized")

ENABLE_FP16 = True              # FP16 graph; the exporter peak-normalises every row for it.
KEEP_IO_TYPES = False           # True: keep model inputs/outputs in their original dtype (Cast nodes added); False: pure FP16 I/O.
FAR_END_AUDIO_F32 = True        # Keep far_end_audio as FLOAT32 with in-graph finite sanitization, [-1, 1] clip, and F16 cast.
ENABLE_ZERO_FAR_FASTPATH = True # Hoisted If(has_far) hybrid graph with specialized zero-far silent branch (~3.7x silent speedup).
VERIFY_OPTIMIZED_MODEL = True   # Validate ONNX checker, silent-branch collapse, and 12-block ORT parity after surgery.
UPGRADE_OPSET = 0
NFFT_HINT = 512                 # inverse_kernel = 2 * window * cos / n_fft, so 2 * n_fft * max == 4 when unscaled.

RTAEC_CPU_DISABLED_OPTIMIZERS = "MatMulAddFusion;NchwcTransformer;NhwcTransformer;ConvAddActivationFusion"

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

_INT_BOOL_DTYPES = frozenset({
    TensorProto.BOOL,
    TensorProto.INT8,
    TensorProto.INT16,
    TensorProto.INT32,
    TensorProto.INT64,
    TensorProto.UINT8,
    TensorProto.UINT16,
    TensorProto.UINT32,
    TensorProto.UINT64,
})


def _fp16_sensitive_nodes(src_path: str) -> list[str]:
    """Validate the FP16-safe source and select the waveform-output safety island.

    The exporter peak-normalises both signals before the STFT, so spectral powers and
    Gram sums are bounded and no statistics island is needed. The PCM scales stay outside
    the DFT/COLA tables, but the final multiplication by 32767 and its clipping limits
    must remain FP32: 32767 rounds to 32768 in FP16, which can wrap to -32768 in INT16.
    """
    model = onnx.load(src_path, load_external_data=False)
    graph = model.graph
    initializers = {
        tensor.name: numpy_helper.to_array(tensor)
        for tensor in graph.initializer
    }

    def table(suffix):
        return next((value for name, value in initializers.items() if name.endswith(suffix)), None)

    stft_kernel = table("custom_stft.stft_kernel")
    inverse_kernel = table("custom_istft.inverse_kernel")
    if stft_kernel is None or inverse_kernel is None:
        raise RuntimeError("Could not find the RTAEC STFT/ISTFT table initializers")
    stft_max = float(np.max(np.abs(stft_kernel)))
    # COLA normalisation is constant-folded into the graph, so check the synthesis kernel's scale.
    inv_win_sum_max = float(np.max(np.abs(inverse_kernel))) * 2.0 * NFFT_HINT
    if not np.isfinite(stft_max) or not 0.5 <= stft_max <= 1.1:
        raise RuntimeError(
            "Unsafe RTAEC FP16 source: the PCM input scale appears folded into the "
            f"STFT kernel (max abs {stft_max:.8g}); re-export with input_scale=1.0"
        )
    if not np.isfinite(inv_win_sum_max) or inv_win_sum_max > 256.0:
        raise RuntimeError(
            "Unsafe RTAEC FP16 source: the PCM output scale appears folded into COLA "
            f"normalization (max abs {inv_win_sum_max:.8g}); re-export with output_scale=1.0"
        )

    metadata = {prop.key: prop.value for prop in model.metadata_props}
    if metadata.get("fp16_safe", "").lower() not in ("1", "true"):
        raise RuntimeError("RTAEC FP16 source must be exported with level normalisation (fp16_safe metadata)")

    producers = {
        output: node
        for node in graph.node
        for output in node.output
        if output
    }
    output_nodes: list[str] = []
    if graph.output[0].type.tensor_type.elem_type == TensorProto.INT16:
        output_cast = producers.get(graph.output[0].name)
        if output_cast is None or output_cast.op_type != "Cast":
            raise RuntimeError("Could not identify the RTAEC output INT16 Cast")
        cast_to = next(
            (
                helper.get_attribute_value(attribute)
                for attribute in output_cast.attribute
                if attribute.name == "to"
            ),
            None,
        )
        clip = producers.get(output_cast.input[0])
        scale = producers.get(clip.input[0]) if clip is not None and clip.input else None
        if (
            cast_to != TensorProto.INT16
            or clip is None
            or clip.op_type != "Clip"
            or scale is None
            or scale.op_type != "Mul"
        ):
            raise RuntimeError(
                "Unexpected RTAEC output topology; expected FP32 Mul -> Clip -> Cast(INT16)"
            )
        output_nodes.extend((scale.name, clip.name))
        if any(not name for name in output_nodes):
            raise RuntimeError("RTAEC FP16 output safety nodes must have stable non-empty names")

    blocked = list(dict.fromkeys(output_nodes))
    print(
        "  Scale-safe tables verified "
        f"(STFT max={stft_max:.6g}, COLA reciprocal max={inv_win_sum_max:.6g}); "
        f"keeping output nodes in FP32: {blocked}"
    )
    return blocked


MODEL_PLANS = {
    "RTAEC": Plan(
        method="F16" if ENABLE_FP16 else "F32",
        num_heads=0,
        hidden_size=0,
        opt_level=1,
        only_onnxruntime=True,
        f16_node_block_list=_fp16_sensitive_nodes if ENABLE_FP16 else None,
    ),
}

CONFIG = OptimizerConfig(
    original_folder_path=ORIGINAL_FOLDER_PATH,
    optimized_folder_path=OPTIMIZED_FOLDER_PATH,
    model_plans=MODEL_PLANS,
    upgrade_opset=UPGRADE_OPSET,
    f16_force_initializers=False,
    f16_keep_io_types=bool(ENABLE_FP16 and KEEP_IO_TYPES),
)

def _stamp_fp16_io_metadata(model: onnx.ModelProto) -> None:
    for prop in model.metadata_props:
        if prop.key in ("input_audio_dtype", "output_audio_dtype"):
            prop.value = "F16"


def _make_rtaec_session_options(threads: int = 1) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.log_severity_level = 4
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    so.add_session_config_entry("optimization.enable_cast_chain_elimination", "1")
    so.add_session_config_entry("optimization.disable_specified_optimizers", RTAEC_CPU_DISABLED_OPTIMIZERS)
    return so


def _atomic_save_onnx(model: onnx.ModelProto, path: Path) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = model.SerializeToString()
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


def _specialize_rtaec_zero_far(core_model: onnx.ModelProto, far_internal_name: str) -> onnx.GraphProto:
    """Specialize the silent-reference branch by folding zero far-end audio and far-end caches."""
    so = _make_rtaec_session_options(threads=1)
    mp = copy.deepcopy(core_model)
    try:
        mp = onnx.shape_inference.infer_shapes(mp)
    except Exception:
        pass

    vi_shapes: dict[str, tuple[int, list[int]]] = {}
    for v in (*mp.graph.input, *mp.graph.output, *mp.graph.value_info):
        if not v.type.HasField("tensor_type"):
            continue
        dt = v.type.tensor_type.elem_type
        dims = [d.dim_value if d.dim_value > 0 else -1 for d in v.type.tensor_type.shape.dim]
        if dt > 0 and all(d >= 0 for d in dims) and (len(dims) > 0 or v.type.tensor_type.HasField("shape")):
            vi_shapes[v.name] = (dt, dims)

    all_outs = [o for nd in mp.graph.node for o in nd.output if o and o not in vi_shapes]
    base_n = len(core_model.graph.output)
    if all_outs:
        for o in all_outs:
            mp.graph.output.append(onnx.ValueInfoProto(name=o))
        ps = ort.InferenceSession(mp.SerializeToString(), so, providers=["CPUExecutionProvider"])
        feeds = {
            s.name: np.zeros(
                [d if isinstance(d, int) else 1 for d in s.shape],
                dtype=_ORT_TYPE_TO_NP[s.type],
            )
            for s in ps.get_inputs()
        }
        res = ps.run(None, feeds)
        for o, arr in zip(all_outs, res[base_n:]):
            vi_shapes[o] = (helper.np_dtype_to_tensor_dtype(arr.dtype), list(arr.shape))

    def eval_single_node(nd: onnx.NodeProto, feeds_dict: dict[str, np.ndarray]) -> list[np.ndarray]:
        sub_in = [
            helper.make_tensor_value_info(k, helper.np_dtype_to_tensor_dtype(v.dtype), list(v.shape))
            for k, v in feeds_dict.items()
        ]
        sub_out = [helper.make_tensor_value_info(o, TensorProto.UNDEFINED, None) for o in nd.output if o]
        sm = helper.make_model(
            helper.make_graph([copy.deepcopy(nd)], "ev", sub_in, sub_out),
            opset_imports=core_model.opset_import,
        )
        sm.ir_version = core_model.ir_version
        return [np.asarray(v) for v in ReferenceEvaluator(sm).run(None, feeds_dict)]

    m = copy.deepcopy(core_model)
    g = m.graph
    chunk = g.input[0].type.tensor_type.shape.dim[-1].dim_value
    far_np_dtype = helper.tensor_dtype_to_np_dtype(g.input[1].type.tensor_type.elem_type)
    inits: dict[str, np.ndarray] = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    zero_inputs: dict[str, np.ndarray] = {
        far_internal_name: np.zeros((1, 1, chunk), dtype=far_np_dtype),
    }
    for v in g.input:
        if v.name in ("in_far_wav_cache", "in_far_phat_cache"):
            dims = [d.dim_value if d.dim_value > 0 else 1 for d in v.type.tensor_type.shape.dim]
            v_np_dtype = helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type)
            zero_inputs[v.name] = np.zeros(dims, dtype=v_np_dtype)
    inits.update(zero_inputs)

    zmask: dict[str, np.ndarray] = {
        nm: (arr == 0) for nm, arr in inits.items() if arr.dtype.kind in ("f", "i", "u")
    }
    for v in g.input:
        if v.name not in zero_inputs and v.name in vi_shapes:
            _, dims = vi_shapes[v.name]
            zmask[v.name] = np.zeros(dims, dtype=bool)

    alias: dict[str, str] = {}
    not_of: dict[str, str] = {}
    zero_when_not: dict[str, tuple[str, str]] = {}
    sub_zero_when: dict[str, str] = {}
    strictly_positive: set[str] = {
        nm
        for nm, arr in inits.items()
        if arr.dtype.kind in ("f", "i", "u") and bool(np.all(np.isfinite(arr) & (arr > 0)))
    }

    def canon(name: str) -> str:
        cur = name
        while cur in alias:
            cur = alias[cur]
        return cur

    def emit_alias(dst: str, src: str) -> None:
        csrc = canon(src)
        alias[dst] = csrc
        if csrc in inits:
            inits[dst] = inits[csrc]
        if csrc in zmask:
            zmask[dst] = zmask[csrc]
        if csrc in strictly_positive:
            strictly_positive.add(dst)
        kept.append(helper.make_node("Identity", [csrc], [dst]))

    layout_mask_ops = {"Concat", "Slice", "Split", "Reshape", "Transpose", "Squeeze", "Unsqueeze"}
    kept: list[onnx.NodeProto] = []
    for nd in g.node:
        nd.input[:] = [canon(x) if x else "" for x in nd.input]
        ins = [x for x in nd.input if x]
        outs = [o for o in nd.output if o]

        if ins and all(x in inits for x in ins):
            vals = eval_single_node(nd, {x: inits[x] for x in ins})
            for o, val in zip(outs, vals):
                inits[o] = val
                if val.dtype.kind in ("f", "i", "u"):
                    zmask[o] = val == 0
                    if bool(np.all(np.isfinite(val) & (val > 0))):
                        strictly_positive.add(o)
            continue

        if len(outs) == 1 and outs[0] in vi_shapes and ins:
            dt0, osh = vi_shapes[outs[0]]
            iz0 = ins[0] in inits and bool(np.all(inits[ins[0]] == 0))
            if iz0 and nd.op_type in (
                "Slice", "Gather", "GatherElements", "Reshape", "Transpose", "Squeeze",
                "Unsqueeze", "Abs", "Neg", "Sin", "Round", "ReduceMax", "ReduceSum", "ReduceMean",
            ):
                arr = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                inits[outs[0]] = arr
                zmask[outs[0]] = np.ones(osh, dtype=bool)
                continue
            if iz0 and nd.op_type in ("Conv", "ConvTranspose", "AveragePool") and len(ins) <= 2:
                arr = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                inits[outs[0]] = arr
                zmask[outs[0]] = np.ones(osh, dtype=bool)
                continue

        if nd.op_type in layout_mask_ops:
            data_ins = ins if nd.op_type == "Concat" else ins[:1]
            param_ins = [] if nd.op_type == "Concat" else ins[1:]
            if all(x in zmask for x in data_ins) and all(p in inits for p in param_ins):
                m_feeds = {x: (~zmask[x]).astype(np.uint8) for x in data_ins}
                for p in param_ins:
                    m_feeds[p] = inits[p]
                for o, mv in zip(outs, eval_single_node(nd, m_feeds)):
                    zmask[o] = mv == 0
        elif nd.op_type == "Gather" and nd.input[0] in zmask and nd.input[1] in inits:
            mv = eval_single_node(nd, {
                nd.input[0]: (~zmask[nd.input[0]]).astype(np.uint8),
                nd.input[1]: inits[nd.input[1]],
            })[0]
            zmask[outs[0]] = mv == 0
        elif nd.op_type in ("Abs", "Sqrt", "Neg", "Relu", "Sin", "Round") and nd.input[0] in zmask:
            zmask[outs[0]] = zmask[nd.input[0]].copy()
        elif nd.op_type == "Mul" and len(ins) == 2 and outs[0] in vi_shapes and (ins[0] in zmask or ins[1] in zmask):
            _, osh = vi_shapes[outs[0]]
            m0 = np.broadcast_to(zmask[ins[0]], osh) if ins[0] in zmask else np.zeros(osh, dtype=bool)
            m1 = np.broadcast_to(zmask[ins[1]], osh) if ins[1] in zmask else np.zeros(osh, dtype=bool)
            zmask[outs[0]] = m0 | m1
        elif nd.op_type == "Add" and len(ins) == 2 and outs[0] in vi_shapes and ins[0] in zmask and ins[1] in zmask:
            _, osh = vi_shapes[outs[0]]
            zmask[outs[0]] = np.broadcast_to(zmask[ins[0]], osh) & np.broadcast_to(zmask[ins[1]], osh)
        elif nd.op_type in ("ReduceMax", "ReduceSum", "ReduceMean") and nd.input[0] in zmask and (len(ins) == 1 or ins[1] in inits):
            m_feeds = {nd.input[0]: (~zmask[nd.input[0]]).astype(np.float32)}
            if len(ins) > 1:
                m_feeds[ins[1]] = inits[ins[1]]
            zmask[outs[0]] = eval_single_node(nd, m_feeds)[0] == 0
        elif nd.op_type == "Conv" and nd.input[0] in zmask and nd.input[1] in inits and len(ins) == 2 and outs[0] in vi_shapes:
            xm = zmask[nd.input[0]]
            dt0, osh = vi_shapes[outs[0]]
            if xm.ndim >= 2 and osh and osh[0] == xm.shape[0]:
                om = np.zeros(osh, dtype=bool)
                for b in range(xm.shape[0]):
                    if np.all(xm[b]):
                        om[b] = True
                zmask[outs[0]] = om
                if xm.shape[0] == 2 and np.all(xm[1]) and not np.all(xm[0]):
                    s0, c0_out, z1_nm = outs[0] + "__b0_in", outs[0] + "__b0_out", outs[0] + "__b1_zero"
                    i0_nm, i1_nm = outs[0] + "__c0", outs[0] + "__c1"
                    inits[i0_nm], inits[i1_nm] = np.array([0], dtype=np.int64), np.array([1], dtype=np.int64)
                    inits[z1_nm] = np.zeros([1, *osh[1:]], dtype=helper.tensor_dtype_to_np_dtype(dt0))
                    kept.append(helper.make_node("Slice", [nd.input[0], i0_nm, i1_nm, i0_nm], [s0]))
                    c_node = copy.deepcopy(nd)
                    c_node.input[0] = s0
                    c_node.output[0] = c0_out
                    kept.append(c_node)
                    kept.append(helper.make_node("Concat", [c0_out, z1_nm], [outs[0]], axis=0))
                    continue

        all_folded = True
        for o in outs:
            if o in vi_shapes and o in zmask and np.all(zmask[o]):
                dt0, osh = vi_shapes[o]
                if dt0 in (TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.INT32, TensorProto.INT64):
                    inits[o] = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                    continue
            all_folded = False
        if all_folded and outs:
            continue

        if len(outs) == 1 and outs[0] in vi_shapes:
            o0 = outs[0]
            dt0, osh = vi_shapes[o0]
            iz = lambda x: x in inits and bool(np.all(inits[x] == 0))
            is_one = lambda x: x in inits and inits[x].dtype.kind in ("f", "i", "u") and bool(np.all(inits[x] == 1))
            if_f = lambda x: x in inits and inits[x].dtype == np.bool_ and not bool(np.any(inits[x]))
            if_t = lambda x: x in inits and inits[x].dtype == np.bool_ and bool(np.all(inits[x]))

            if nd.op_type == "Identity":
                emit_alias(o0, ins[0])
                continue
            if nd.op_type == "Cast":
                to_dt = next((a.i for a in nd.attribute if a.name == "to"), None)
                if vi_shapes.get(ins[0]) == (to_dt, osh):
                    emit_alias(o0, ins[0])
                    continue
            if nd.op_type == "Not":
                if ins[0] in not_of:
                    emit_alias(o0, not_of[ins[0]])
                    continue
                not_of[o0] = ins[0]
            if nd.op_type == "Equal" and ins[0] == ins[1]:
                src_info = vi_shapes.get(ins[0])
                if src_info is not None and src_info[0] in _INT_BOOL_DTYPES:
                    inits[o0] = np.ones(osh, dtype=bool)
                    continue
            if nd.op_type in ("Mul", "MatMul") and (iz(ins[0]) or iz(ins[1])):
                inits[o0] = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                zmask[o0] = np.ones(osh, dtype=bool)
                continue
            if nd.op_type == "Mul":
                if is_one(ins[0]) and vi_shapes.get(ins[1]) == (dt0, osh):
                    emit_alias(o0, ins[1])
                    continue
                if is_one(ins[1]) and vi_shapes.get(ins[0]) == (dt0, osh):
                    emit_alias(o0, ins[0])
                    continue
            if nd.op_type == "Div" and iz(ins[0]) and ins[1] in strictly_positive:
                inits[o0] = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                zmask[o0] = np.ones(osh, dtype=bool)
                continue
            if nd.op_type == "And":
                a, b = ins[0], ins[1]
                if if_f(a) or if_f(b) or not_of.get(a) == b or not_of.get(b) == a:
                    inits[o0] = np.zeros(osh, dtype=bool)
                    continue
                if a == b and vi_shapes.get(a) == (dt0, osh):
                    emit_alias(o0, a)
                    continue
                if if_t(a) and vi_shapes.get(b) == (dt0, osh):
                    emit_alias(o0, b)
                    continue
                if if_t(b) and vi_shapes.get(a) == (dt0, osh):
                    emit_alias(o0, a)
                    continue
                # locked & (|Where(locked, x, 0) - x| > pos_const) is False for all IEEE-754 x.
                if sub_zero_when.get(b) == a or sub_zero_when.get(a) == b:
                    inits[o0] = np.zeros(osh, dtype=bool)
                    continue
            if nd.op_type == "Or":
                a, b = ins[0], ins[1]
                if if_t(a) or if_t(b) or not_of.get(a) == b or not_of.get(b) == a:
                    inits[o0] = np.ones(osh, dtype=bool)
                    continue
                if a == b and vi_shapes.get(a) == (dt0, osh):
                    emit_alias(o0, a)
                    continue
                if if_f(a) and vi_shapes.get(b) == (dt0, osh):
                    emit_alias(o0, b)
                    continue
                if if_f(b) and vi_shapes.get(a) == (dt0, osh):
                    emit_alias(o0, a)
                    continue
            if nd.op_type == "Where":
                c, a, b = ins
                if a == b and vi_shapes.get(a) == (dt0, osh):
                    emit_alias(o0, a)
                    continue
                if if_f(c):
                    if b in inits and list(inits[b].shape) == osh:
                        inits[o0] = inits[b].copy()
                        if inits[o0].dtype.kind in ("f", "i", "u"):
                            zmask[o0] = inits[o0] == 0
                        continue
                    if vi_shapes.get(b) == (dt0, osh):
                        emit_alias(o0, b)
                        continue
                if if_t(c):
                    if a in inits and list(inits[a].shape) == osh:
                        inits[o0] = inits[a].copy()
                        if inits[o0].dtype.kind in ("f", "i", "u"):
                            zmask[o0] = inits[a] == 0
                        continue
                    if vi_shapes.get(a) == (dt0, osh):
                        emit_alias(o0, a)
                        continue
                if c in not_of and iz(a):
                    zero_when_not[o0] = (not_of[c], b)
                elif iz(b):
                    zero_when_not[o0] = (c, a)
            if nd.op_type == "Add":
                if iz(ins[0]) and vi_shapes.get(ins[1]) == (dt0, osh):
                    emit_alias(o0, ins[1])
                    continue
                if iz(ins[1]) and vi_shapes.get(ins[0]) == (dt0, osh):
                    emit_alias(o0, ins[0])
                    continue
            if nd.op_type == "Sub":
                if iz(ins[1]) and vi_shapes.get(ins[0]) == (dt0, osh):
                    emit_alias(o0, ins[0])
                    continue
                if ins[0] == ins[1] and dt0 in _INT_BOOL_DTYPES and dt0 != TensorProto.BOOL:
                    inits[o0] = np.zeros(osh, dtype=helper.tensor_dtype_to_np_dtype(dt0))
                    zmask[o0] = np.ones(osh, dtype=bool)
                    continue
                if ins[0] in zero_when_not and zero_when_not[ins[0]][1] == ins[1]:
                    sub_zero_when[o0] = zero_when_not[ins[0]][0]
            if nd.op_type == "Abs" and ins[0] in sub_zero_when:
                sub_zero_when[o0] = sub_zero_when[ins[0]]
            if nd.op_type == "Greater" and ins[0] in sub_zero_when and ins[1] in strictly_positive:
                sub_zero_when[o0] = sub_zero_when[ins[0]]
            if nd.op_type == "Clip" and len(nd.input) >= 2 and nd.input[1] in strictly_positive:
                strictly_positive.add(o0)
            elif nd.op_type == "Max" and any(x in strictly_positive for x in ins):
                strictly_positive.add(o0)
            elif nd.op_type == "Sqrt" and ins[0] in strictly_positive:
                strictly_positive.add(o0)

        kept.append(nd)

    out_names_set = {o.name for o in g.output}
    active_nodes = [nd for nd in kept if not all(o in inits for o in nd.output if o)]
    produced = {o for nd in active_nodes for o in nd.output if o}
    for onm in [o.name for o in g.output]:
        if onm not in produced and onm in inits:
            cnm = onm + "__zconst"
            inits[cnm] = inits[onm]
            active_nodes.append(helper.make_node("Identity", [cnm], [onm]))
            produced.add(onm)

    prod_map = {o: nd for nd in active_nodes for o in nd.output if o}
    needed = set(out_names_set)
    stack = list(out_names_set)
    live_ids = set()
    while stack:
        t = stack.pop()
        if t in prod_map:
            nd = prod_map[t]
            if id(nd) not in live_ids:
                live_ids.add(id(nd))
                for inp in nd.input:
                    if inp and inp not in needed:
                        needed.add(inp)
                        stack.append(inp)

    final_nodes = [nd for nd in active_nodes if id(nd) in live_ids]
    # O(N) Identity compaction before onnxslim so onnxslim cannot drop a graph output producer
    # when a multi-consumer tensor feeds a graph output through Identity.
    input_names = {v.name for v in g.input if v.name not in zero_inputs}
    protected_src = input_names | set(inits.keys()) | out_names_set
    fwd: dict[str, str] = {}
    step1_nodes: list[onnx.NodeProto] = []
    for nd in final_nodes:
        nd.input[:] = [fwd.get(x, x) for x in nd.input]
        if nd.op_type == "Identity" and len(nd.input) == 1 and len(nd.output) == 1:
            src, dst = nd.input[0], nd.output[0]
            if dst not in out_names_set:
                fwd[dst] = src
                continue
        step1_nodes.append(nd)

    rename_src: dict[str, str] = {}
    step2_nodes: list[onnx.NodeProto] = []
    for nd in step1_nodes:
        if nd.op_type == "Identity" and len(nd.input) == 1 and len(nd.output) == 1:
            src, dst = nd.input[0], nd.output[0]
            src_r = rename_src.get(src, src)
            if dst in out_names_set and src_r not in protected_src:
                rename_src[src] = dst
                protected_src.add(dst)
                continue
        step2_nodes.append(nd)
    if rename_src:
        for nd in step2_nodes:
            nd.input[:] = [rename_src.get(x, x) for x in nd.input]
            nd.output[:] = [rename_src.get(x, x) for x in nd.output]
    final_nodes = step2_nodes

    produced_final = {o for nd in final_nodes for o in nd.output if o}
    needed_final = {x for nd in final_nodes for x in nd.input if x} | out_names_set
    final_inits = [
        numpy_helper.from_array(arr, name=nm)
        for nm, arr in inits.items()
        if nm in needed_final and nm not in input_names and nm not in produced_final
    ]
    del g.input[:]
    g.input.extend([v for v in core_model.graph.input if v.name in input_names])
    del g.node[:]
    g.node.extend(final_nodes)
    del g.initializer[:]
    g.initializer.extend(final_inits)
    del g.value_info[:]
    m = onnxslim.slim(m)
    mm_count = sum(1 for nd in m.graph.node if nd.op_type == "MatMul")
    if len(m.graph.node) > 2500 or mm_count > 12:
        raise ValueError(f"RTAEC zero-far branch failed to collapse: nodes={len(m.graph.node)}, matmul={mm_count}")
    return m.graph


def _apply_far_boundary_and_zero_far_fastpath(
    source: onnx.ModelProto,
    *,
    far_end_f32: bool,
    enable_zero_far_fastpath: bool,
) -> onnx.ModelProto:
    """Apply in-graph FLOAT32 far_end_audio sanitization and hoisted If(has_far) zero-far fast-path."""
    model = copy.deepcopy(source)
    reference = model.graph.input[1]
    name = reference.name
    properties = {entry.key: entry.value for entry in model.metadata_props}
    if properties.get("rtaec_zero_far_fastpath") == "1" and enable_zero_far_fastpath:
        if far_end_f32 and reference.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise ValueError("Adapted RTAEC zero-far fastpath graph must expose FLOAT far_end_audio")
        return model
    internal_dtype = reference.type.tensor_type.elem_type
    if internal_dtype not in (TensorProto.FLOAT16, TensorProto.FLOAT):
        raise ValueError(f"Unsupported RTAEC internal far_end_audio dtype: {internal_dtype}")
    internal_tag = "F16" if internal_dtype == TensorProto.FLOAT16 else "F32"

    prefix = name + "_android_boundary_"
    far_internal = prefix + ("f16" if internal_dtype == TensorProto.FLOAT16 else "f32")

    for node in model.graph.node:
        node.input[:] = [far_internal if value == name else value for value in node.input]
    if far_end_f32:
        reference.type.tensor_type.elem_type = TensorProto.FLOAT
    boundary_dtype = reference.type.tensor_type.elem_type
    boundary_np = helper.tensor_dtype_to_np_dtype(boundary_dtype)
    internal_np = helper.tensor_dtype_to_np_dtype(internal_dtype)

    sanitize_inits = [
        helper.make_tensor(prefix + "zero", boundary_dtype, [], [0.0]),
        helper.make_tensor(prefix + "min", boundary_dtype, [], [-1.0]),
        helper.make_tensor(prefix + "max", boundary_dtype, [], [1.0]),
        numpy_helper.from_array(np.array(np.inf, dtype=boundary_np), name=prefix + "pos_inf"),
    ]
    unit_name = prefix + "unit" if boundary_dtype != internal_dtype else far_internal
    sanitize_nodes = [
        helper.make_node("Abs", [name], [prefix + "abs"]),
        helper.make_node("Less", [prefix + "abs", prefix + "pos_inf"], [prefix + "is_finite"]),
        helper.make_node("Where", [prefix + "is_finite", name, prefix + "zero"], [prefix + "finite"]),
        helper.make_node("Clip", [prefix + "finite", prefix + "min", prefix + "max"], [unit_name]),
    ]
    if boundary_dtype != internal_dtype:
        sanitize_nodes.append(helper.make_node("Cast", [unit_name], [far_internal], to=internal_dtype))

    updated_props = dict(properties)
    if far_end_f32:
        updated_props["input_audio_dtype." + name] = "F32"
        updated_props["reference_internal_dtype"] = internal_tag

    if not enable_zero_far_fastpath:
        for init in sanitize_inits:
            model.graph.initializer.append(init)
        for offset, node in enumerate(sanitize_nodes):
            node.name = prefix + f"{offset}_{node.op_type}"
            model.graph.node.insert(offset, node)
        del model.graph.value_info[:]
        helper.set_model_props(model, updated_props)
        return model

    core_model = copy.deepcopy(model)
    core_model.graph.input[1].name = far_internal
    core_model.graph.input[1].type.tensor_type.elem_type = internal_dtype

    else_g = _specialize_rtaec_zero_far(core_model, far_internal)
    then_g = copy.deepcopy(core_model.graph)
    then_g.name = "rtaec_active_echo"
    else_g.name = "rtaec_zero_far"
    del then_g.input[:]
    del else_g.input[:]

    # Deduplicate and hoist shared initializers across active and silent branches into the outer graph.
    outer_inits: dict[str, onnx.TensorProto] = {}
    by_digest: dict[tuple[int, tuple[int, ...], bytes], str] = {}
    for sg in (then_g, else_g):
        remap: dict[str, str] = {}
        for t in sg.initializer:
            arr = numpy_helper.to_array(t)
            key = (t.data_type, tuple(t.dims), hashlib.sha256(arr.tobytes()).digest())
            if key not in by_digest:
                hname = f"rtaec_sh_{len(by_digest):04d}"
                by_digest[key] = hname
                outer_inits[hname] = numpy_helper.from_array(arr, name=hname)
            remap[t.name] = by_digest[key]
        del sg.initializer[:]
        for nd in sg.node:
            nd.input[:] = [remap.get(x, x) for x in nd.input]
        for v in sg.output:
            v.name = remap.get(v.name, v.name)

    orig_outs = [copy.deepcopy(v) for v in model.graph.output]
    for pfx, sg in (("th_", then_g), ("el_", else_g)):
        in_names = {v.name for v in model.graph.input} | {far_internal} | set(outer_inits)
        t_map: dict[str, str] = {}
        for nd in sg.node:
            for o in nd.output:
                if o and o not in in_names:
                    t_map[o] = pfx + o
        for nd in sg.node:
            nd.input[:] = [t_map.get(x, x) for x in nd.input]
            nd.output[:] = [t_map.get(x, x) for x in nd.output]
        for idx, v in enumerate(sg.output):
            if v.name in t_map:
                v.name = t_map[v.name]
            else:
                # Newer onnxslim releases eliminate pass-through Identity(outer_input/init -> out);
                # re-materialize a zero-cost Identity so every If subgraph output is locally produced.
                src_name = v.name
                dst_name = pfx + orig_outs[idx].name
                sg.node.append(helper.make_node("Identity", [src_name], [dst_name], name=f"{pfx}pass_{idx}"))
                v.name = dst_name
        del sg.value_info[:]

    zero_const_name = prefix + ("f16_zero" if internal_dtype == TensorProto.FLOAT16 else "f32_zero")
    init_list = list(outer_inits.values()) + sanitize_inits + [
        numpy_helper.from_array(np.array(0.0, dtype=internal_np), name=zero_const_name),
    ]

    # Zero-allocation L1/L2 ReduceMax + ReduceMin gate across far_end_audio and all present far caches.
    input_dtype_map = {v.name: v.type.tensor_type.elem_type for v in model.graph.input}
    gate_tensors = [("f", far_internal, internal_dtype)]
    if "in_far_wav_cache" in input_dtype_map:
        gate_tensors.append(("w", "in_far_wav_cache", input_dtype_map["in_far_wav_cache"]))
    if "in_far_phat_cache" in input_dtype_map:
        gate_tensors.append(("p", "in_far_phat_cache", input_dtype_map["in_far_phat_cache"]))

    gate_nodes: list[onnx.NodeProto] = []
    hi_names: list[str] = []
    lo_names: list[str] = []
    for tag, tensor_name, t_dtype in gate_tensors:
        hi = prefix + f"{tag}_hi"
        lo = prefix + f"{tag}_lo"
        gate_nodes.append(helper.make_node("ReduceMax", [tensor_name], [hi], keepdims=0))
        gate_nodes.append(helper.make_node("ReduceMin", [tensor_name], [lo], keepdims=0))
        if t_dtype != internal_dtype:
            hi_c, lo_c = hi + "_c", lo + "_c"
            gate_nodes.append(helper.make_node("Cast", [hi], [hi_c], to=internal_dtype))
            gate_nodes.append(helper.make_node("Cast", [lo], [lo_c], to=internal_dtype))
            hi, lo = hi_c, lo_c
        hi_names.append(hi)
        lo_names.append(lo)

    if len(hi_names) > 1:
        gate_nodes.append(helper.make_node("Max", hi_names, [prefix + "all_hi"]))
        gate_nodes.append(helper.make_node("Min", lo_names, [prefix + "all_lo"]))
        all_hi, all_lo = prefix + "all_hi", prefix + "all_lo"
    else:
        all_hi, all_lo = hi_names[0], lo_names[0]

    gate_nodes.extend([
        helper.make_node("Greater", [all_hi, zero_const_name], [prefix + "has_pos"]),
        helper.make_node("Less", [all_lo, zero_const_name], [prefix + "has_neg"]),
        helper.make_node("Or", [prefix + "has_pos", prefix + "has_neg"], [prefix + "has_far"]),
        helper.make_node(
            "If",
            [prefix + "has_far"],
            [v.name for v in orig_outs],
            then_branch=then_g,
            else_branch=else_g,
            name=prefix + "dispatch_if",
        ),
    ])

    outer_nodes = sanitize_nodes + gate_nodes
    model.graph.CopyFrom(
        helper.make_graph(
            outer_nodes,
            "rtaec_hybrid_graph",
            [copy.deepcopy(v) for v in model.graph.input],
            orig_outs,
            init_list,
        )
    )
    updated_props["rtaec_zero_far_fastpath"] = "1"
    helper.set_model_props(model, updated_props)
    return model


def _verify_optimized_rtaec(stage1_model: onnx.ModelProto, adapted_model: onnx.ModelProto) -> dict[str, object]:
    """Validate ONNX checker, structural fast-path bounds, hysteresis reset, and 12-block ORT parity."""
    onnx.checker.check_model(adapted_model)
    props = {e.key: e.value for e in adapted_model.metadata_props}
    inputs = [i.name for i in adapted_model.graph.input]
    outputs = [o.name for o in adapted_model.graph.output]
    has_tde_pending = "in_tde_pending" in inputs
    if has_tde_pending:
        if inputs[-1] != "in_tde_pending" or outputs[-1] != "out_tde_pending" or len(inputs) != len(outputs) + 1:
            raise ValueError("tde_pending must be the final in/out state pair in RTAEC")
        if not props.get("tde_switch_confirm"):
            raise ValueError("Missing tde_switch_confirm metadata for tde_pending state")

    summary: dict[str, object] = {
        "inputs": len(inputs),
        "outputs": len(outputs),
        "near_dtype": TensorProto.DataType.Name(adapted_model.graph.input[0].type.tensor_type.elem_type),
        "far_dtype": TensorProto.DataType.Name(adapted_model.graph.input[1].type.tensor_type.elem_type),
        "out_dtype": TensorProto.DataType.Name(adapted_model.graph.output[0].type.tensor_type.elem_type),
        "zero_far_fastpath": props.get("rtaec_zero_far_fastpath") == "1",
        "tde_switch_confirm": props.get("tde_switch_confirm", ""),
    }

    if summary["zero_far_fastpath"]:
        ifn = next((n for n in adapted_model.graph.node if n.op_type == "If"), None)
        if ifn is None:
            raise ValueError("Expected top-level If dispatch node for rtaec_zero_far_fastpath")
        then_g = next(a.g for a in ifn.attribute if a.name == "then_branch")
        else_g = next(a.g for a in ifn.attribute if a.name == "else_branch")
        then_mm = sum(1 for n in then_g.node if n.op_type == "MatMul")
        else_mm = sum(1 for n in else_g.node if n.op_type == "MatMul")
        if len(else_g.node) > 2500 or else_mm > 12:
            raise ValueError(f"Zero-far branch exceeds bounds: nodes={len(else_g.node)}, matmul={else_mm}")
        summary["then_nodes"] = len(then_g.node)
        summary["then_matmuls"] = then_mm
        summary["else_nodes"] = len(else_g.node)
        summary["else_matmuls"] = else_mm

    so = _make_rtaec_session_options(threads=1)
    baseline = ort.InferenceSession(stage1_model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    adapted = ort.InferenceSession(adapted_model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    src_inputs = baseline.get_inputs()
    far_name = src_inputs[1].name
    near_np = np.float16 if src_inputs[0].type == "tensor(float16)" else np.float32
    far_src_np = np.float16 if src_inputs[1].type == "tensor(float16)" else np.float32
    far_adp_np = np.float16 if adapted.get_inputs()[1].type == "tensor(float16)" else np.float32

    states_base = {
        v.name: np.zeros(
            [d if isinstance(d, int) else 1 for d in v.shape],
            dtype=np.float16 if v.type == "tensor(float16)" else np.float32,
        )
        for v in src_inputs[2:]
    }
    states_adp = copy.deepcopy(states_base)
    rng = np.random.default_rng(20261116)
    output_names = [v.name for v in baseline.get_outputs()]
    max_abs_diff = 0.0

    # Verify silent-branch resets transient tde_pending even if caller passes a stale non-zero pending value.
    if has_tde_pending and summary["zero_far_fastpath"]:
        silent_states = copy.deepcopy(states_adp)
        silent_states["in_tde_pending"] = np.array([23.0], dtype=silent_states["in_tde_pending"].dtype)
        silent_out = adapted.run(
            None,
            {
                **silent_states,
                src_inputs[0].name: rng.uniform(-0.2, 0.2, src_inputs[0].shape).astype(near_np),
                far_name: np.zeros(src_inputs[0].shape, dtype=far_adp_np),
            },
        )
        if float(silent_out[-1].reshape(-1)[0]) != 0.0:
            raise ValueError(f"Zero-far branch failed to reset out_tde_pending: got {silent_out[-1]}")

    for step in range(12):
        shape = src_inputs[0].shape
        near = rng.uniform(-0.5, 0.5, shape).astype(near_np)
        if step in (0, 1) or step >= 5:
            far = np.zeros(shape, dtype=np.float32)
            if step == 1:
                far.reshape(-1)[:3] = [np.nan, np.inf, -np.inf]
        else:
            far = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
            if step == 3:
                far.reshape(-1)[:3] = [np.nan, np.inf, -np.inf]
        sanitized = np.clip(np.where(np.isfinite(far), far, np.float32(0.0)), -1.0, 1.0).astype(far_src_np)
        expected = baseline.run(None, {**states_base, src_inputs[0].name: near, far_name: sanitized})
        far_feed = far.astype(far_adp_np) if far_adp_np == np.float32 else sanitized
        actual = adapted.run(None, {**states_adp, src_inputs[0].name: near, far_name: far_feed})
        for out_name, left, right in zip(output_names, expected, actual):
            if not np.all(np.isfinite(right.astype(np.float32))):
                raise ValueError(f"Optimized RTAEC produced non-finite {out_name} at step {step}")
            diff = float(np.max(np.abs(left.astype(np.float32) - right.astype(np.float32))))
            max_abs_diff = max(max_abs_diff, diff)
            if left.dtype == np.float16:
                tol = np.maximum(np.abs(np.spacing(left)).astype(np.float32), np.float32(2.0 ** -11))
            else:
                tol = np.float32(1e-5)
            if not np.all(np.abs(left.astype(np.float32) - right.astype(np.float32)) <= tol):
                raise ValueError(f"Optimized RTAEC diverged on {out_name} at step {step}: max_diff={diff}")
        states_base = {v.name: expected[idx + 1] for idx, v in enumerate(src_inputs[2:])}
        states_adp = {v.name: actual[idx + 1] for idx, v in enumerate(src_inputs[2:])}

    summary["max_abs_diff"] = round(max_abs_diff, 7)
    return summary


if __name__ == "__main__":
    run_optimizer(CONFIG)
    opt_model_path = Path(OPTIMIZED_FOLDER_PATH) / "RTAEC.onnx"
    stage1_model = onnx.load(str(opt_model_path), load_external_data=False)
    if ENABLE_FP16 and not KEEP_IO_TYPES:
        _stamp_fp16_io_metadata(stage1_model)

    if FAR_END_AUDIO_F32 or ENABLE_ZERO_FAR_FASTPATH:
        print(
            "  Applying Stage-2 RTAEC graph adaptation "
            f"(far_end_f32={FAR_END_AUDIO_F32}, zero_far_fastpath={ENABLE_ZERO_FAR_FASTPATH})..."
        )
        final_model = _apply_far_boundary_and_zero_far_fastpath(
            stage1_model,
            far_end_f32=FAR_END_AUDIO_F32,
            enable_zero_far_fastpath=ENABLE_ZERO_FAR_FASTPATH,
        )
    else:
        final_model = stage1_model

    if VERIFY_OPTIMIZED_MODEL:
        verify_summary = _verify_optimized_rtaec(stage1_model, final_model)
        print(f"  Verified optimized RTAEC: {verify_summary}")

    _atomic_save_onnx(final_model, opt_model_path)
    print(f"  Saved final optimized model: {opt_model_path} ({opt_model_path.stat().st_size:,} bytes)")
