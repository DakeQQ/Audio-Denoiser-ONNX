#!/usr/bin/env python3
"""Comprehensive multi-genre quality, latency-adaptation, RTF, and memory benchmark for RTAEC."""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort
from pystoi import stoi
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_DIR = SCRIPT_DIR / "benchmarks"
SR = 16000
OVERLAP_RATIO = 0.25

_ELEM_BYTES = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.INT64: 8,
    onnx.TensorProto.INT32: 4,
    onnx.TensorProto.INT16: 2,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT8: 1,
    onnx.TensorProto.BOOL: 1,
    onnx.TensorProto.DOUBLE: 8,
}

_ORT_TYPE_TO_NP = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(bool)": np.bool_,
}


def _np_dtype_from_ort(meta) -> np.dtype:
    try:
        return np.dtype(_ORT_TYPE_TO_NP[meta.type])
    except KeyError as exc:
        raise TypeError(f"Unsupported ORT tensor type {meta.type!r} for {meta.name!r}") from exc


def align_to_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _make_ort_session(model_path: str | Path, threads: int = 2, spinning: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 4
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.set_denormal_as_zero", "1")
    opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if spinning else "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.add_session_config_entry("session.enable_quant_qdq_cleanup", "1")
    opts.add_session_config_entry("session.qdq_matmulnbits_accuracy_level", "4")
    opts.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
    opts.add_session_config_entry("session.graph_optimizations_loop_level", "2")
    opts.add_session_config_entry("optimization.enable_gelu_approximation", "1")
    opts.add_session_config_entry("optimization.minimal_build_optimizations", "")
    opts.add_session_config_entry("optimization.enable_cast_chain_elimination", "1")
    disabled = ["MatMulAddFusion", "NchwcTransformer", "NhwcTransformer", "ConvAddActivationFusion"]
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
        disabled_optimizers=disabled,
    )


def _analyze_graph_block(
    graph: onnx.GraphProto,
    inherited_shapes: dict[str, tuple[tuple[int, ...], int]],
) -> dict:
    """Compute node/MatMul/MAC/memory estimates for a single GraphProto (top-level or If subgraph)."""
    shapes = dict(inherited_shapes)
    g = graph

    def record_vi(vi):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            return
        et = tt.elem_type
        bpe = _ELEM_BYTES.get(et, 4)
        dims = []
        for d in tt.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(int(d.dim_value))
            elif d.HasField("dim_param") and d.dim_param == "new_len":
                dims.append(18000)
            else:
                dims.append(1)
        shapes[vi.name] = (tuple(dims), bpe)

    for node in g.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    t = attr.t
                    bpe = _ELEM_BYTES.get(t.data_type, 4)
                    shapes[node.output[0]] = (tuple(int(x) for x in t.dims), bpe)

    for vi in list(g.input) + list(g.output) + list(g.value_info):
        record_vi(vi)
    for init in g.initializer:
        bpe = _ELEM_BYTES.get(init.data_type, 4)
        shapes[init.name] = (tuple(int(x) for x in init.dims), bpe)

    total_read_bytes = 0
    total_write_bytes = 0
    matmul_macs = 0
    max_single_tensor_bytes = 0
    zero_cost_ops = {"Reshape", "Unsqueeze", "Squeeze", "Identity", "Shape", "Constant"}

    for node in g.node:
        if node.op_type in zero_cost_ops:
            continue
        for inp in node.input:
            if inp in shapes:
                dims, bpe = shapes[inp]
                total_read_bytes += int(math.prod(dims)) * bpe
        for out in node.output:
            if out in shapes:
                dims, bpe = shapes[out]
                sz = int(math.prod(dims)) * bpe
                total_write_bytes += sz
                max_single_tensor_bytes = max(max_single_tensor_bytes, sz)
        if node.op_type == "MatMul" and len(node.input) == 2:
            if node.input[0] in shapes and node.input[1] in shapes:
                d0, _ = shapes[node.input[0]]
                d1, _ = shapes[node.input[1]]
                if len(d0) >= 2 and len(d1) >= 2:
                    batch = int(math.prod(d0[:-2])) if len(d0) > 2 else 1
                    m, k = d0[-2], d0[-1]
                    n = d1[-1]
                    matmul_macs += batch * m * k * n
        elif node.op_type in ("Conv", "ConvTranspose") and len(node.input) >= 2:
            if node.input[0] in shapes and node.input[1] in shapes and node.output[0] in shapes:
                dw, _ = shapes[node.input[1]]
                do, _ = shapes[node.output[0]]
                if len(dw) >= 3 and len(do) >= 3:
                    out_elems = int(math.prod(do))
                    k_elems = int(math.prod(dw[1:]))
                    matmul_macs += out_elems * k_elems

    ops = Counter(n.op_type for n in g.node)
    return {
        "nodes": len(g.node),
        "matmuls": int(ops.get("MatMul", 0)),
        "est_macs_m": round(matmul_macs / 1e6, 2),
        "est_mem_read_mb": round(total_read_bytes / (1024.0 * 1024.0), 2),
        "est_mem_write_mb": round(total_write_bytes / (1024.0 * 1024.0), 2),
        "est_mem_bw_mb": round((total_read_bytes + total_write_bytes) / (1024.0 * 1024.0), 2),
        "max_tensor_kb": round(max_single_tensor_bytes / 1024.0, 2),
        "top_ops": dict(ops.most_common(10)),
        "shapes": shapes,
    }


def _infer_subgraph_shapes(
    parent_model: onnx.ModelProto,
    subgraph: onnx.GraphProto,
) -> onnx.GraphProto:
    """Run ONNX shape inference on an If subgraph by supplying referenced outer inputs/initializers."""
    outer_g = parent_model.graph
    outer_vi = {v.name: v for v in (*outer_g.input, *outer_g.output, *outer_g.value_info)}
    outer_init = {t.name: t for t in outer_g.initializer}
    local_defs = {o for n in subgraph.node for o in n.output if o} | {t.name for t in subgraph.initializer} | {v.name for v in subgraph.input}
    ext_refs: list[str] = []
    seen: set[str] = set()
    for n in subgraph.node:
        for inp in n.input:
            if inp and inp not in local_defs and inp not in seen:
                seen.add(inp)
                ext_refs.append(inp)

    sg = onnx.GraphProto()
    sg.CopyFrom(subgraph)
    for name in ext_refs:
        if name in outer_init:
            sg.initializer.add().CopyFrom(outer_init[name])
        elif name in outer_vi:
            sg.input.add().CopyFrom(outer_vi[name])
    tmp_model = onnx.ModelProto()
    tmp_model.ir_version = parent_model.ir_version
    tmp_model.opset_import.extend(parent_model.opset_import)
    tmp_model.graph.CopyFrom(sg)
    try:
        tmp_model = shape_inference.infer_shapes(tmp_model, data_prop=True)
    except Exception:
        pass
    return tmp_model.graph


def analyze_onnx_resources(model_path: str | Path) -> dict:
    """Static graph inspection: disk size, initializer footprint, peak activation, and memory traffic."""
    model_path = Path(model_path)
    model = onnx.load(str(model_path))
    try:
        model = shape_inference.infer_shapes(model, data_prop=True)
    except Exception:
        pass
    g = model.graph

    def _init_bytes(graph: onnx.GraphProto) -> int:
        total = 0
        for init in graph.initializer:
            bpe = _ELEM_BYTES.get(init.data_type, 4)
            total += int(math.prod(init.dims)) * bpe if init.dims else bpe
        return total

    init_bytes = _init_bytes(g)

    outer = _analyze_graph_block(g, {})
    if_node = next((n for n in g.node if n.op_type == "If"), None)
    zero_far_stats = None
    if if_node is not None:
        then_g = next((a.g for a in if_node.attribute if a.name == "then_branch"), None)
        else_g = next((a.g for a in if_node.attribute if a.name == "else_branch"), None)
        if then_g is not None:
            init_bytes += _init_bytes(then_g)
            active = _analyze_graph_block(_infer_subgraph_shapes(model, then_g), outer["shapes"])
        else:
            active = outer
        if else_g is not None:
            init_bytes += _init_bytes(else_g)
            el = _analyze_graph_block(_infer_subgraph_shapes(model, else_g), outer["shapes"])
            zero_far_stats = {
                "nodes": el["nodes"],
                "matmuls": el["matmuls"],
                "est_macs_m": el["est_macs_m"],
                "est_mem_bw_mb": el["est_mem_bw_mb"],
            }
    else:
        active = outer

    in_len = int(g.input[0].type.tensor_type.shape.dim[-1].dim_value or SR)
    is_stateful = len(g.input) >= 3 and g.input[2].name.startswith("in_")
    step_samples = in_len if is_stateful else max(160, align_to_multiple(int(round(in_len * (1.0 - OVERLAP_RATIO))), 160))
    steps_per_sec = float(SR) / float(step_samples)
    bw_mb = active["est_mem_bw_mb"]
    info = {
        "file_kb": round(model_path.stat().st_size / 1024.0, 2),
        "init_kb": round(init_bytes / 1024.0, 2),
        "nodes": active["nodes"],
        "outer_nodes": outer["nodes"] if if_node is not None else active["nodes"],
        "matmuls": active["matmuls"],
        "step_ms": round(1000.0 * step_samples / SR, 1),
        "est_macs_m": active["est_macs_m"],
        "est_macs_m_per_sec": round(active["est_macs_m"] * steps_per_sec, 2),
        "est_mem_read_mb": active["est_mem_read_mb"],
        "est_mem_write_mb": active["est_mem_write_mb"],
        "est_mem_bw_mb": bw_mb,
        "est_mem_bw_mb_per_sec": round(bw_mb * steps_per_sec, 2),
        "max_tensor_kb": active["max_tensor_kb"],
        "top_ops": active["top_ops"],
    }
    if zero_far_stats is not None:
        info["zero_far_branch"] = zero_far_stats
    return info


class StreamingRunner:
    """Zero-copy IOBinding runner supporting both stateful streaming RTAEC and legacy overlap RTAEC."""

    def __init__(self, session: ort.InferenceSession, disable_sync: bool = False):
        self.session = session
        ins = session.get_inputs()
        outs = session.get_outputs()
        self.L = int(ins[0].shape[-1])
        self.hop = 160
        self.near_dtype = _np_dtype_from_ort(ins[0])
        self.far_dtype = _np_dtype_from_ort(ins[1])
        self.out_dtype = _np_dtype_from_ort(outs[0])
        self.run_opts = ort.RunOptions()
        self.run_opts.log_severity_level = 4
        if disable_sync:
            self.run_opts.add_run_config_entry("disable_synchronize_execution_providers", "1")
        self.stateful = len(ins) >= 3 and len(ins) == len(outs) + 1 and ins[2].name.startswith("in_")

        if self.stateful:
            meta_map = session.get_modelmeta().custom_metadata_map
            self.S = self.L
            self.lookahead = int(meta_map.get("output_delay_samples", meta_map.get("lookahead_samples", "352")))
            self.near_buf = np.zeros((1, 1, self.L), dtype=self.near_dtype)
            self.far_buf = np.zeros((1, 1, self.L), dtype=self.far_dtype)
            self.out_step = np.zeros((1, 1, self.L), dtype=self.out_dtype)
            self._near_1d = self.near_buf[0, 0]
            self._far_1d = self.far_buf[0, 0]
            self._out_1d = self.out_step[0, 0]
            self._far_nonzero = False
            near_ort = ort.OrtValue.ortvalue_from_numpy(self.near_buf)
            far_ort = ort.OrtValue.ortvalue_from_numpy(self.far_buf)
            out_ort = ort.OrtValue.ortvalue_from_numpy(self.out_step)

            state_metas = ins[2:]
            out_state_metas = outs[1:]
            self.state_banks = (
                [np.zeros(tuple(int(d) for d in m.shape), dtype=_np_dtype_from_ort(m)) for m in state_metas],
                [np.zeros(tuple(int(d) for d in m.shape), dtype=_np_dtype_from_ort(m)) for m in state_metas],
            )
            ort_banks = (
                [ort.OrtValue.ortvalue_from_numpy(a) for a in self.state_banks[0]],
                [ort.OrtValue.ortvalue_from_numpy(a) for a in self.state_banks[1]],
            )
            self._ort_refs = (near_ort, far_ort, out_ort, ort_banks)
            bindings = []
            for parity in range(2):
                b = self.session.io_binding()
                b.bind_ortvalue_input(ins[0].name, near_ort)
                b.bind_ortvalue_input(ins[1].name, far_ort)
                for m_in, s_ort in zip(state_metas, ort_banks[parity]):
                    b.bind_ortvalue_input(m_in.name, s_ort)
                b.bind_ortvalue_output(outs[0].name, out_ort)
                for m_out, s_ort in zip(out_state_metas, ort_banks[1 - parity]):
                    b.bind_ortvalue_output(m_out.name, s_ort)
                bindings.append(b)
            self.state_bindings = (bindings[0], bindings[1])
        else:
            self.S = min(
                max(self.hop, align_to_multiple(int(round(self.L * (1.0 - OVERLAP_RATIO))), self.hop)),
                self.L - self.hop,
            )
            self.lookahead = 0
            win_dtype = _np_dtype_from_ort(outs[1])
            self.near_buf = np.zeros((1, 1, self.L), dtype=self.near_dtype)
            self.far_buf = np.zeros((1, 1, self.L), dtype=self.far_dtype)
            self.windows = (np.zeros((1, 1, self.L), dtype=win_dtype), np.zeros((1, 1, self.L), dtype=win_dtype))
            self.out_first = np.zeros((1, 1, self.L), dtype=self.out_dtype)
            self.out_step = np.zeros((1, 1, self.S), dtype=self.out_dtype)
            self.ratio_0 = np.zeros(1, dtype=np.float32)
            self.ratio_r = np.full(1, OVERLAP_RATIO, dtype=np.float32)
            self.off_0 = np.zeros(1, dtype=np.int64)
            self.off_s = np.full(1, self.S, dtype=np.int64)

            self.bind_first = self._bind(0, self.ratio_0, self.off_0, self.out_first)
            self.bind_even = self._bind(0, self.ratio_r, self.off_s, self.out_step)
            self.bind_odd = self._bind(1, self.ratio_r, self.off_s, self.out_step)

    def _bind(self, idx: int, ratio: np.ndarray, offset: np.ndarray, out_arr: np.ndarray):
        b = self.session.io_binding()
        ins = self.session.get_inputs()
        outs = self.session.get_outputs()
        for meta, arr in zip(ins, (self.near_buf, self.far_buf, self.windows[1 - idx], ratio, offset)):
            b.bind_ortvalue_input(meta.name, ort.OrtValue.ortvalue_from_numpy(arr))
        b.bind_ortvalue_output(outs[0].name, ort.OrtValue.ortvalue_from_numpy(out_arr))
        b.bind_ortvalue_output(outs[1].name, ort.OrtValue.ortvalue_from_numpy(self.windows[idx]))
        return b

    def process_stream(self, mic: np.ndarray, far: np.ndarray | None) -> tuple[np.ndarray, float, int]:
        orig_len = len(mic) if far is None else min(len(mic), len(far))
        if self.stateful:
            total_in = orig_len + self.lookahead
            num_win = max(1, int(math.ceil(total_in / self.L)))
            pad_len = num_win * self.L - orig_len
            mic_pad = np.pad(mic[:orig_len].astype(self.near_dtype, copy=False), (0, pad_len))
            far_pad = None if far is None else np.pad(far[:orig_len].astype(self.far_dtype, copy=False), (0, pad_len))
            raw_out = np.empty(num_win * self.L, dtype=self.out_dtype)
            for arr in self.state_banks[0]:
                arr.fill(0)
            if far_pad is None and self._far_nonzero:
                self._far_1d.fill(0)
                self._far_nonzero = False
            parity = 0
            t0 = time.perf_counter()
            for k in range(num_win):
                s = k * self.L
                np.copyto(self._near_1d, mic_pad[s:s + self.L])
                if far_pad is not None:
                    np.copyto(self._far_1d, far_pad[s:s + self.L])
                    self._far_nonzero = True
                self.session.run_with_iobinding(self.state_bindings[parity], self.run_opts)
                parity ^= 1
                raw_out[s:s + self.L] = self._out_1d
            elapsed = time.perf_counter() - t0
            return raw_out[self.lookahead:self.lookahead + orig_len].astype(np.float32), elapsed, num_win

        num_win = 1 if orig_len <= self.L else int(math.ceil((orig_len - self.L) / self.S)) + 1
        aligned_len = (num_win - 1) * self.S + self.L
        mic_pad = np.pad(mic[:orig_len].astype(self.near_dtype, copy=False), (0, max(0, aligned_len - orig_len)))
        far_src = np.zeros(orig_len, dtype=self.far_dtype) if far is None else far[:orig_len].astype(self.far_dtype, copy=False)
        far_pad = np.pad(far_src, (0, max(0, aligned_len - orig_len)))
        out = np.zeros(aligned_len, dtype=self.out_dtype)
        self.windows[0].fill(0)
        self.windows[1].fill(0)

        t0 = time.perf_counter()
        for k in range(num_win):
            s = k * self.S
            np.copyto(self.near_buf[0, 0], mic_pad[s:s + self.L])
            np.copyto(self.far_buf[0, 0], far_pad[s:s + self.L])
            if k == 0:
                self.session.run_with_iobinding(self.bind_first, self.run_opts)
                out[:self.L] = self.out_first[0, 0]
            else:
                binding = self.bind_even if (k % 2 == 0) else self.bind_odd
                self.session.run_with_iobinding(binding, self.run_opts)
                out[s:s + self.S] = self.out_step[0, 0]
                if k == num_win - 1:
                    out[s + self.S:s + self.L] = self.windows[k % 2][0, 0, self.S:]
        elapsed = time.perf_counter() - t0
        return out[:orig_len].astype(np.float32), elapsed, num_win


def _erle_db(echo: np.ndarray, residual: np.ndarray) -> float:
    e_pow = float(np.sum(np.square(echo.astype(np.float64)))) + 1e-12
    r_pow = float(np.sum(np.square(residual.astype(np.float64)))) + 1e-12
    return 10.0 * math.log10(e_pow / r_pow)


def _si_sdr_db(est: np.ndarray, ref: np.ndarray) -> float:
    e = est.astype(np.float64) - np.mean(est)
    r = ref.astype(np.float64) - np.mean(ref)
    alpha = float(np.dot(e, r)) / (float(np.dot(r, r)) + 1e-12)
    target = alpha * r
    noise = e - target
    return 10.0 * math.log10((float(np.dot(target, target)) + 1e-12) / (float(np.dot(noise, noise)) + 1e-12))


def _lsd_db(est: np.ndarray, ref: np.ndarray, mask_samples: np.ndarray | None = None) -> float:
    if mask_samples is not None and np.any(mask_samples):
        est = est[mask_samples]
        ref = ref[mask_samples]
    if len(ref) < 512:
        return 0.0
    win = np.hanning(512)
    n_frames = (len(ref) - 512) // 160 + 1
    if n_frames <= 0:
        return 0.0
    diffs = []
    for i in range(n_frames):
        s = i * 160
        r_seg = ref[s:s + 512]
        if float(np.mean(r_seg * r_seg)) < 1e-5:
            continue
        pr = np.square(np.abs(np.fft.rfft(r_seg * win))) + 1e-8
        pe = np.square(np.abs(np.fft.rfft(est[s:s + 512] * win))) + 1e-8
        diffs.append(math.sqrt(float(np.mean(np.square(10.0 * np.log10(pr / pe))))))
    return float(np.mean(diffs)) if diffs else 0.0


def _blind_coherence_suppression_db(far: np.ndarray, mic: np.ndarray, out: np.ndarray) -> float:
    """Measure non-intrusive far-end echo suppression on far-active, low-nearend frames."""
    frame = 1600  # 100 ms blocks
    n = (len(mic) - frame) // frame
    mic_e, out_e = 0.0, 0.0
    # Find max xcorr lag roughly up to 500 ms
    max_lag = 8000
    f_norm = far - np.mean(far)
    m_norm = mic - np.mean(mic)
    corr = np.correlate(m_norm[:min(len(m_norm), 64000)], f_norm[:min(len(f_norm), 64000)], mode="full")
    mid = min(len(m_norm), 64000) - 1
    lag = int(np.argmax(np.abs(corr[mid:mid + max_lag])))
    far_shifted = np.pad(far, (lag, 0))[:len(mic)]
    for i in range(n):
        s = i * frame
        f_blk = far_shifted[s:s + frame]
        m_blk = mic[s:s + frame]
        o_blk = out[s:s + frame]
        pf = float(np.mean(f_blk * f_blk))
        pm = float(np.mean(m_blk * m_blk))
        if pf > 1e-4 and pm > 1e-5:
            mic_e += float(np.sum(m_blk * m_blk))
            out_e += float(np.sum(o_blk * o_blk))
    return 10.0 * math.log10((mic_e + 1e-12) / (out_e + 1e-12))


def evaluate_case(runner: StreamingRunner, case: dict) -> dict:
    cdir = BENCH_DIR / case["id"]
    far, _ = sf.read(str(cdir / "far.wav"), dtype="float32")
    echo, _ = sf.read(str(cdir / "echo.wav"), dtype="float32")
    near, _ = sf.read(str(cdir / "near_clean.wav"), dtype="float32")
    mic, _ = sf.read(str(cdir / "mic.wav"), dtype="float32")

    out, elapsed, num_win = runner.process_stream(mic, far)
    res = {
        "id": case["id"],
        "category": case["category"],
        "regime": case["regime"],
        "rtf": round(elapsed / (len(out) / SR), 5),
        "ms_per_win": round(1000.0 * elapsed / max(1, num_win), 2),
    }

    if not case["has_ground_truth"]:
        res["blind_supp_db"] = round(_blind_coherence_suppression_db(far, mic, out), 2)
        return res

    near_energy = float(np.mean(near * near))
    if near_energy < 1e-8:
        # Pure echo-only case
        res["erle_db"] = round(_erle_db(echo, out), 2)
        # Also steady-state ERLE after first 0.5 s
        skip = int(0.5 * SR)
        res["steady_erle_db"] = round(_erle_db(echo[skip:], out[skip:]), 2)
    else:
        # Double-talk / barge-in case!
        # Active near-end mask (20 ms frames where near_clean RMS > -42 dBFS)
        hop = 320
        n_frames = len(near) // hop
        near_active = np.zeros(len(near), dtype=bool)
        echo_only = np.zeros(len(near), dtype=bool)
        for i in range(n_frames):
            s = i * hop
            pn = float(np.mean(near[s:s + hop] ** 2))
            pe = float(np.mean(echo[s:s + hop] ** 2))
            if pn > 4e-5:
                near_active[s:s + hop] = True
            elif pn < 1e-7 and pe > 4e-5:
                echo_only[s:s + hop] = True

        dt_est = out[near_active] if np.any(near_active) else out
        dt_ref = near[near_active] if np.any(near_active) else near
        dt_mic = mic[near_active] if np.any(near_active) else mic

        sisdr_out = _si_sdr_db(dt_est, dt_ref)
        sisdr_in = _si_sdr_db(dt_mic, dt_ref)
        res["dt_sisdr_db"] = round(sisdr_out, 2)
        res["dt_gain_db"] = round(sisdr_out - sisdr_in, 2)
        try:
            res["dt_estoi"] = round(float(stoi(dt_ref, dt_est, SR, extended=True)), 4)
        except Exception:
            res["dt_estoi"] = 0.0
        res["dt_lsd_db"] = round(_lsd_db(out, near, near_active), 2)
        if np.sum(echo_only) > SR // 2:
            res["st_erle_db"] = round(_erle_db(echo[echo_only], out[echo_only]), 2)
    return res


def benchmark_interleaved_timing(
    model_a: Path,
    model_b: Path | None,
    threads: int = 2,
    rounds: int = 16,
    silent_far: bool = False,
) -> dict:
    sess_a = _make_ort_session(model_a, threads=threads)
    run_a = StreamingRunner(sess_a, disable_sync=(threads == 1))
    sess_b = _make_ort_session(model_b, threads=threads) if model_b else None
    run_b = StreamingRunner(sess_b, disable_sync=(threads == 1)) if sess_b else None

    rng = np.random.default_rng(1234)
    mic = (0.08 * rng.standard_normal(SR * 6)).astype(np.float32)
    far = None if silent_far else (0.08 * rng.standard_normal(SR * 6)).astype(np.float32)

    # Warmup
    for _ in range(3):
        run_a.process_stream(mic[:24000], None if far is None else far[:24000])
        if run_b:
            run_b.process_stream(mic[:24000], None if far is None else far[:24000])

    times_a, times_b = [], []
    for r in range(rounds):
        if r % 2 == 0:
            _, ta, nwa = run_a.process_stream(mic, far)
            times_a.append(1000.0 * ta / nwa)
            if run_b:
                _, tb, nwb = run_b.process_stream(mic, far)
                times_b.append(1000.0 * tb / nwb)
        else:
            if run_b:
                _, tb, nwb = run_b.process_stream(mic, far)
                times_b.append(1000.0 * tb / nwb)
            _, ta, nwa = run_a.process_stream(mic, far)
            times_a.append(1000.0 * ta / nwa)

    med_a = float(np.median(times_a))
    win_ms_a = 1000.0 * run_a.L / SR
    step_ms_a = 1000.0 * run_a.S / SR
    out = {
        "threads": threads,
        "silent_far": silent_far,
        "a_median_ms_per_win": round(med_a, 2),
        "a_window_rtf": round(med_a / win_ms_a, 5),
        "a_stream_rtf_ov25": round(med_a / step_ms_a, 5),
    }
    if times_b and run_b is not None:
        med_b = float(np.median(times_b))
        win_ms_b = 1000.0 * run_b.L / SR
        step_ms_b = 1000.0 * run_b.S / SR
        rtf_ratios = [(b / step_ms_b) / (a / step_ms_a) for a, b in zip(times_a, times_b)]
        out.update({
            "b_median_ms_per_win": round(med_b, 2),
            "b_window_rtf": round(med_b / win_ms_b, 5),
            "b_stream_rtf_ov25": round(med_b / step_ms_b, 5),
            "b_over_a_ratio_median": round(float(np.median(rtf_ratios)), 4),
        })
    return out


def run_benchmark(model_path: Path, compare_path: Path | None = None, json_out: Path | None = None):
    manifest = json.loads((BENCH_DIR / "manifest.json").read_text())
    cases = manifest["cases"]

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res_a = analyze_onnx_resources(model_path)
    sess_a = _make_ort_session(model_path, threads=1)
    runner_a = StreamingRunner(sess_a, disable_sync=True)
    # Warmup once to trigger ORT arena allocation
    runner_a.process_stream(np.zeros(24000, dtype=np.float32), np.zeros(24000, dtype=np.float32))
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res_a["rss_delta_mb"] = round(max(0, rss_after - rss_before) / 1024.0, 2)

    results_a = [evaluate_case(runner_a, c) for c in cases]
    timing_1t_active = benchmark_interleaved_timing(model_path, compare_path, threads=1, rounds=10, silent_far=False)
    timing_1t_silent = benchmark_interleaved_timing(model_path, compare_path, threads=1, rounds=10, silent_far=True)
    timing_2t = benchmark_interleaved_timing(model_path, compare_path, threads=2, rounds=10, silent_far=False)

    echo_erles = [r["erle_db"] for r in results_a if "erle_db" in r]
    st_erles = [r["st_erle_db"] for r in results_a if "st_erle_db" in r]
    dt_sisdrs = [r["dt_sisdr_db"] for r in results_a if "dt_sisdr_db" in r]
    dt_gains = [r["dt_gain_db"] for r in results_a if "dt_gain_db" in r]
    dt_estois = [r["dt_estoi"] for r in results_a if "dt_estoi" in r]
    dt_lsds = [r["dt_lsd_db"] for r in results_a if "dt_lsd_db" in r]

    summary_a = {
        "mean_echo_only_erle_db": round(float(np.mean(echo_erles)), 2),
        "mean_bargein_st_erle_db": round(float(np.mean(st_erles)), 2),
        "mean_dt_sisdr_db": round(float(np.mean(dt_sisdrs)), 2),
        "mean_dt_gain_db": round(float(np.mean(dt_gains)), 2),
        "mean_dt_estoi": round(float(np.mean(dt_estois)), 4),
        "mean_dt_lsd_db": round(float(np.mean(dt_lsds)), 2),
    }

    silent_speedup = round(timing_1t_active["a_median_ms_per_win"] / max(1e-6, timing_1t_silent["a_median_ms_per_win"]), 2)
    print(f"\n=== RTAEC Benchmark Report: {model_path} ===")
    zf_str = ""
    if "zero_far_branch" in res_a:
        zf = res_a["zero_far_branch"]
        zf_str = f" | zero_far={zf['nodes']} nodes/{zf['matmuls']} MatMuls"
    print(
        f"Resources  : file={res_a['file_kb']} KB | inits={res_a['init_kb']} KB | "
        f"active={res_a['nodes']} nodes/{res_a['matmuls']} MatMuls{zf_str} | "
        f"MACs={res_a['est_macs_m']}M | MemBW={res_a['est_mem_bw_mb']} MB/win"
    )
    print(
        f"Timing 1T  : active={timing_1t_active['a_median_ms_per_win']} ms/win (RTF={timing_1t_active['a_window_rtf']}) | "
        f"silent={timing_1t_silent['a_median_ms_per_win']} ms/win (RTF={timing_1t_silent['a_window_rtf']}, {silent_speedup}x faster)"
        + (
            f"  [vs B active={timing_1t_active['b_median_ms_per_win']} ms ({timing_1t_active['b_over_a_ratio_median']}x), "
            f"silent={timing_1t_silent['b_median_ms_per_win']} ms ({timing_1t_silent['b_over_a_ratio_median']}x)]"
            if compare_path else ""
        )
    )
    print(
        f"Timing 2T  : active={timing_2t['a_median_ms_per_win']} ms/win (RTF={timing_2t['a_window_rtf']})"
        + (f"  [vs B: {timing_2t['b_median_ms_per_win']} ms/win, ratio={timing_2t['b_over_a_ratio_median']}x]" if compare_path else "")
    )
    print("\nPer-Case Metrics:")
    for r in results_a:
        metrics_str = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("id", "category", "regime", "rtf", "ms_per_win"))
        print(f"  {r['id']:<34} [{r['category']:<14}] : {metrics_str}")
    print("\nAggregate Quality Summary:", summary_a)

    payload = {
        "model": str(model_path),
        "resources": res_a,
        "timing_1_thread_active": timing_1t_active,
        "timing_1_thread_silent": timing_1t_silent,
        "timing_1_thread_silent_speedup": silent_speedup,
        "timing_2_threads": timing_2t,
        "summary": summary_a,
        "cases": results_a,
    }
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Run RTAEC multi-genre benchmark & resource profiler.")
    parser.add_argument("model", nargs="?", default=str(SCRIPT_DIR / "RTAEC_Optimized" / "RTAEC.onnx"))
    parser.add_argument("--compare", default=None, help="Optional second ONNX model for interleaved A/B timing.")
    parser.add_argument("--json-out", default=None, help="Optional JSON output path.")
    args = parser.parse_args()
    run_benchmark(
        Path(args.model),
        Path(args.compare) if args.compare else None,
        Path(args.json_out) if args.json_out else None,
    )


if __name__ == "__main__":
    main()
