import io
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxslim
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from STFT_Process import STFT_Process

for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "audio_onnx_metadata.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from audio_onnx_metadata import (
    build_audio_metadata_from_globals,
    build_model_metadata,
)
from aec_delay_align import DynamicDelayAlign, SubHopWaveformAligner, _crossfade_profile, _segment_bounds


# User settings.
onnx_model_A           = str(Path(__file__).resolve().parent / "RTAEC_ONNX" / "RTAEC.onnx") # The exported onnx model path.
IN_SAMPLE_RATE        = 16000                         # [8000, 16000, 22500, 24000, 44000, 48000]; It accepts various sample rates as input.
OUT_SAMPLE_RATE       = 16000                         # [8000, 16000, 22500, 24000, 44000, 48000]; It accepts various sample rates as input.
INPUT_AUDIO_LENGTH    = 3200                          # Causal streaming chunk length (samples at IN_SAMPLE_RATE): integer multiple of hop (default 20 hops = 200 ms @ 16 kHz).
IN_AUDIO_DTYPE        = 'F32'                         # ['F16', 'F32', 'INT16'] dtype of the ONNX model's input audio tensor.
OUT_AUDIO_DTYPE       = 'F32'                         # ['F16', 'F32', 'INT16'] dtype of the ONNX model's output audio tensor.
BATCH_WINDOW_SECONDS  = 1.5                           # Legacy block-mode window size preserved for downstream DFSMN_AEC imports.
USE_BATCH_FOLD        = False                         # Legacy block-mode batch folding flag.

# Fixed RTAEC model and ONNX export parameters.
DYNAMIC_AXES          = False
OPSET                 = 20
MODEL_SAMPLE_RATE     = 16000
WINDOW_TYPE           = 'hann'
NFFT                  = 512
WINDOW_LENGTH         = 512
HOP_LENGTH            = 160
OVERLAP_LENGTH        = NFFT - HOP_LENGTH             # 352 samples (22.0 ms causal STFT+ISTFT COLA lookahead).
NUM_LAGS              = 96                            # 10 ms grid covering bulk delays from 0 through 950 ms.
NUM_TAPS              = 20                            # Convolutive linear filter taps after bulk-delay alignment (200 ms).
SEG_TAPS              = 9                             # Legacy Stage-2 segment taps (preserved for DFSMN_AEC imports).
NUM_PRE_TAPS          = 2                             # Non-causal pre-echo taps around the aligned direct path.
NUM_SEGMENTS          = 8                             # Legacy block segments (preserved for DFSMN_AEC imports).
SEGMENT_OVERLAP       = 12
SEGMENT_CROSSFADE     = 10
GLOBAL_CG_SCHEDULE    = (8, 4)                        # Legacy block CG schedule.
SEGMENT_CG_SCHEDULE   = (3,)                          # Legacy segment CG schedule.
STREAM_CG_SCHEDULE    = (6, 4)                        # Stateful streaming two-pass foreground/background IRLS-RLS-CG schedule.
DIAG_LOAD_DB          = -42.0                         # Base ridge relative to the mean autocorrelation diagonal.
ROBUST_C              = 0.7                           # Geman-McClure scale; smaller downweights near-end speech harder.
IRLS_BAND_SMOOTH      = 4                             # Frequency smoothing radius for the robust weights.
IRLS_SCALE_MODE       = 'geometric'                   # ['geometric', 'mean'] Robust scale statistic.
DTD_SOLVER_THRESHOLD  = 1.5                           # Residual/echo power ratio above which a frame is downweighted in solves.
DTD_RES_THRESHOLD     = 0.28                          # Early post-filter double-talk threshold protecting near-end onsets.
DTD_HOLD              = 6                             # Causal hold (frames) after a double-talk trigger.
DTD_FLOOR             = 0.15
DTD_FREEZE_LO         = 0.0
DTD_FREEZE_HI         = 0.35
TDE_BAND_LO           = 2                             # Lowest STFT bin used for GCC-PHAT delay estimation (62.5 Hz).
TDE_BAND_HI           = 154                           # Highest STFT bin used for GCC-PHAT & sub-sample IDFT (4812.5 Hz).
TDE_COARSE_BANDS      = 48                            # Nyquist-exact coarse analytic band count (62.5..1562.5 Hz; null at 21.3 samples).
TDE_SUB_GRID          = 16                            # Sub-hop coarse analytic envelope grid (10 samples/bin @ 16 kHz).
TDE_SMOOTH            = 3                             # Lag smoothing width on the GCC-PHAT surface.
TDE_PRIOR_WEIGHT      = 0.35
TDE_PRIOR_SIGMA       = 6.0
TDE_COARSE_FLOOR_RATIO = 1.8
TDE_COARSE_SECOND_RATIO = 1.1
TDE_REFINED_FLOOR_RATIO = 2.5
TDE_REFINED_SECOND_RATIO = 1.5
TDE_PEAK_EXCLUSION    = 2
TDE_REFINED_RADIUS    = 2
TDE_BACKFILL          = True
TDE_MIC_ACTIVITY_RATIO = 1e-4                         # Minimum mic/far-end energy (-40 dB) for delay tracking.
TDE_SWITCH_CONFIRM    = True                          # Require 2-subblock confirmation for large established lag jumps.
TDE_SWITCH_CONFIRM_MATCH = 1                          # +-hop match tolerance against previous subblock proposal.
TDE_SWITCH_CONFIRM_SMALL = 6                          # Small refinements (<= hops) commit immediately.
TDE_SWITCH_CONFIRM_ESTABLISHED = 100.0                # Stability counter threshold (tde_state[4]) for established lock.
PATH_DRIFT_LO         = 0.05
PATH_DRIFT_HI         = 0.24
PATH_DRIFT_CLEAN_LO   = 0.80
PATH_DRIFT_CLEAN_HI   = 0.88
PATH_SELECT_MARGIN    = 0.25

AUTO_DELAY_ALIGN      = True                          # Auto-align bulk + sub-sample fractional latency between near & far.
TARGET_TDE_LAG        = 0                             # Target latency offset (frames); 0 directly aligns direct-path delay.
NONLINEAR_BASIS       = False                         # Hammerstein x|x| basis for loudspeaker distortion.
REVERB_DECAY          = 0.85                          # Fallback late-reverb tail decay per frame in the post-filter.
ADAPTIVE_REVERB_DECAY = True                          # Fit decay & integrated tail response to adaptive filter tail.
REVERB_DECAY_MIN      = 0.60                          # Clamp range for the fitted per-frame power decay.
REVERB_DECAY_MAX      = 0.95
REVERB_FIT_OFFSET     = 6                             # Taps after the direct path skipped by the fit (early reflections).
REVERB_GAIN           = 0.35                          # Fallback weight of the modelled late tail when adaptive tail is off.
RES_EST_WEIGHT        = 0.19                          # Single-talk nonlinear harmonic guard weight (gated off in double-talk).
RES_COH_WEIGHT        = 0.80                          # Complex coherence residual weight in residual echo power estimate.
RES_MIN_GAIN_DB       = -24.0                         # Deepest post-filter attenuation when echo is confidently present.
GAIN_MAX_INC_DB       = 3.0                           # Fastest the post-filter gain may rise, per frame.
GAIN_LIMIT_SPAN       = 8                             # Frames of gain history the rate limit is enforced over (power of 2).

# Regression guards.
MIN_SYNTHETIC_ERLE_DB = 44.0
MIN_DYNAMIC_ERLE_DB   = 27.0
MIN_REVERB_ERLE_DB    = 34.0
MIN_LONG_REVERB_ERLE_DB = 35.0
MIN_LINEAR_ERLE_DB    = 38.0
MIN_LINEAR_DYNAMIC_ERLE_DB = 18.8
MIN_FRACTIONAL_ERLE_DB = 50.0
MIN_FRACTIONAL_LINEAR_ERLE_DB = 40.0
MIN_NEAR_SISDR_DB     = 45.0
MIN_DOUBLE_TALK_GAIN_DB = 6.0
MIN_DOUBLE_TALK_KEEP_DB = 4.5
MIN_GAIN_STEP_ERLE_DB = 17.0
INV_INT16             = float(1.0 / 32768.0)
LEVEL_TARGET          = 1.0 / 32.0                    # Normalised spectral level: STFT power <= 64 (float16-safe).
INV_LEVEL_TARGET      = 1.0 / LEVEL_TARGET
PEAK_FLOOR            = 1e-4                          # Silence floor for the peak (-80 dBFS); bounds the gain.
BIN_FLOOR_RATIO       = 1e-3                          # Render-power floor per bin, relative to the average bin.
CG_EPS                = 1e-4                          # Smallest CG curvature/residual denominator (normalised system).
CG_CURVATURE_FLOOR    = 1e-3                          # Lowest CG curvature per unit step, relative to the unit diagonal.
FILTER_LIMIT          = 64.0                          # |coefficient| bound: +36 dB echo-path gain.
ROBUST_EPS            = 10.0 ** (DIAG_LOAD_DB / 10.0) # Robust-scale floor relative to the bin's mic power.
POWER_EPS             = 1e-4                          # Normalised-power floor; above the float16 normal minimum.

# Streaming chunk dimensions (zero-redundancy hop-aligned causal step).
INPUT_HOP_LENGTH      = max(1, int(round(HOP_LENGTH * IN_SAMPLE_RATE / MODEL_SAMPLE_RATE)))
OUTPUT_HOP_LENGTH     = max(1, int(round(HOP_LENGTH * OUT_SAMPLE_RATE / MODEL_SAMPLE_RATE)))
STREAM_CHUNK_HOPS     = max(1, int(round(INPUT_AUDIO_LENGTH / INPUT_HOP_LENGTH)))
STREAM_INPUT_LENGTH   = STREAM_CHUNK_HOPS * INPUT_HOP_LENGTH
STREAM_MODEL_LENGTH   = STREAM_CHUNK_HOPS * HOP_LENGTH
STREAM_OUTPUT_LENGTH  = STREAM_CHUNK_HOPS * OUTPUT_HOP_LENGTH
OUTPUT_LOOKAHEAD_SAMPLES = int(round(OVERLAP_LENGTH * OUT_SAMPLE_RATE / MODEL_SAMPLE_RATE))

# Legacy block-mode derived dimensions preserved for downstream DFSMN_AEC imports.
LEGACY_BLOCK_LENGTH   = int(round(BATCH_WINDOW_SECONDS * IN_SAMPLE_RATE))
FOLD_WINDOW_LENGTH    = ((int(BATCH_WINDOW_SECONDS * MODEL_SAMPLE_RATE) + HOP_LENGTH - 1) // HOP_LENGTH) * HOP_LENGTH
FOLD_INPUT_LENGTH     = max(1, int(round(FOLD_WINDOW_LENGTH * IN_SAMPLE_RATE / MODEL_SAMPLE_RATE)))
FOLD_OUTPUT_LENGTH    = max(1, int(round(FOLD_WINDOW_LENGTH * OUT_SAMPLE_RATE / MODEL_SAMPLE_RATE)))
EXPORT_AUDIO_LENGTH   = STREAM_INPUT_LENGTH
STATIC_MODEL_BATCH    = 1
MODEL_AUDIO_LENGTH    = FOLD_WINDOW_LENGTH
OUTPUT_AUDIO_LENGTH   = STREAM_OUTPUT_LENGTH
STATIC_SIGNAL_LENGTH  = (MODEL_AUDIO_LENGTH + 2 * (NFFT // 2) - NFFT) // HOP_LENGTH + 1
MAX_SIGNAL_LENGTH     = STATIC_SIGNAL_LENGTH
MIN_SEGMENT_FRAMES    = 18
BLOCK_SEGMENTS        = max(1, min(NUM_SEGMENTS, STATIC_SIGNAL_LENGTH // MIN_SEGMENT_FRAMES))
BLOCK_LAGS            = max(1, min(NUM_LAGS, STATIC_SIGNAL_LENGTH // 2))
BLOCK_TAPS            = max(NUM_PRE_TAPS + 4, min(NUM_TAPS, STATIC_SIGNAL_LENGTH // 4))
BLOCK_SEG_TAPS        = max(NUM_PRE_TAPS + 4, min(SEG_TAPS, BLOCK_TAPS))
GUARD_CALIBRATION_FRAMES = 201
if DYNAMIC_AXES:
    raise ValueError("The optimized RTAEC exporter requires a static streaming chunk profile; export fixed chunk profiles instead.")


class ResidualEchoSuppressor(nn.Module):
    """
    Dual-regime WebRTC-AEC3-inspired post-filter combining:
      1. Causal valid-reference gating (`valid_mask`) so blind pre-delay prefix frames do
         not corrupt double-talk or residual statistics.
      2. Per-bin `SubbandErleEstimator` (`erle_inv[k]`) blended with a sharp single-talk
         nonlinear harmonic guard (`st_gate`), giving 44+ dB echo-only suppression without
         over-subtracting near-end voice during double-talk.
      3. Tail-anchored `ReverbFrequencyResponse` starting strictly after the linear FIR
         span (`tail_offset`) with explicit non-negative padding (FP16 ORT fusion safe).
      4. Dual-regime `Sqrt`-Wiener double-talk gain law + 3-bin frequency smoothing +
         log-step asymmetric release slew limiter.
    """
    def __init__(self, freq_bins=257, t_smooth=6, min_gain_db=RES_MIN_GAIN_DB,
                 reverb_decay=REVERB_DECAY, reverb_gain=REVERB_GAIN,
                 dtd_hold=DTD_HOLD, signal_length=STATIC_SIGNAL_LENGTH,
                 res_est_weight=RES_EST_WEIGHT, res_coh_weight=RES_COH_WEIGHT,
                 tail_offset=14):
        super().__init__()
        self.model_batch = STATIC_MODEL_BATCH
        self.freq_bins = freq_bins
        self.signal_length = signal_length
        self.tail_offset = max(1, min(int(tail_offset), max(1, signal_length - 2)))
        self.min_gain = 10.0 ** (min_gain_db / 20.0)
        self.one_minus_min_gain = 1.0 - self.min_gain
        self.c_dtd = 0.87 * self.one_minus_min_gain
        self.reverb_decay = reverb_decay
        self.reverb_gain = reverb_gain
        self.dtd_hold = dtd_hold
        self.res_est_weight = res_est_weight
        self.res_coh_weight = res_coh_weight
        self.far_gate_scale = float(1e5 ** 0.5 * INV_LEVEL_TARGET)
        self.t_smooth = t_smooth
        self.register_buffer(
            'time_kernel',
            torch.full((5, 1, 1, t_smooth), 1.0 / t_smooth, dtype=torch.float32),
        )
        self.register_buffer(
            'freq_diff_kernel',
            torch.tensor([0.13, -0.26, 0.13], dtype=torch.float32).reshape(1, 1, 3, 1),
        )
        tail_length = min(signal_length, 44)
        exps = [float(tail_length - i) for i in range(tail_length)]
        self.register_buffer('reverb_exponent', torch.tensor(exps, dtype=torch.float32).reshape(1, 1, tail_length))
        self.tail_length = tail_length

        erle_inv_min = torch.full((1, 1, freq_bins, 1), 1.0 / 400.0, dtype=torch.float32)
        erle_inv_min[:, :, freq_bins // 2:, :] = 1.0 / 100.0
        self.register_buffer('erle_inv_min', erle_inv_min)

        self.gain_limit_span = min(GAIN_LIMIT_SPAN, signal_length)
        if self.gain_limit_span & (self.gain_limit_span - 1):
            raise ValueError(f"GAIN_LIMIT_SPAN must be a power of two, got {self.gain_limit_span}")
        self.max_inc = 10.0 ** (GAIN_MAX_INC_DB / 20.0)

    def _late_reverb(self, echo_power, decay, tail_resp):
        """Tail-anchored causal exponential reverb using strictly non-negative Conv padding."""
        batch = self.model_batch
        rows = batch * self.freq_bins
        kernel = torch.exp(self.reverb_exponent * torch.log(decay.reshape(batch, 1, 1))) * (1.0 - decay.reshape(batch, 1, 1))
        weighted = (echo_power * tail_resp).reshape(batch, self.freq_bins, self.signal_length)
        shifted = F.pad(weighted[:, :, :-self.tail_offset], (self.tail_offset + self.tail_length - 1, 0))
        if batch == 1:
            out = F.conv1d(shifted.reshape(rows, 1, -1), kernel)
        else:
            parts = [
                F.conv1d(shifted[b].reshape(self.freq_bins, 1, -1), kernel[b:b + 1])
                for b in range(batch)
            ]
            out = torch.stack(parts, dim=0)
        return out.reshape_as(echo_power)

    def _rate_limit(self, gain):
        """Asymmetric per-bin release slew limit using non-negative Pad + Slice."""
        shift, scale = 1, self.max_inc
        while shift < self.gain_limit_span:
            padded = F.pad(gain, (shift, 0), value=1.0)[..., :self.signal_length]
            gain = torch.minimum(gain, padded * scale)
            shift, scale = 2 * shift, scale * scale
        return gain

    def forward(self, linear_res, echo_est, aligned_far, reverb_decay, tail_resp, valid_mask, far_peak):
        batch = linear_res.shape[0]
        e_r, e_i = linear_res.split(1, dim=1)
        d_r, d_i = echo_est.split(1, dim=1)
        f_r, f_i = aligned_far.split(1, dim=1)

        p_res = e_r * e_r + e_i * e_i
        p_est = d_r * d_r + d_i * d_i
        p_far = f_r * f_r + f_i * f_i
        cross_re = e_r * d_r + e_i * d_i
        cross_im = e_i * d_r - e_r * d_i

        stats = torch.cat([p_res, p_est, p_far, cross_re, cross_im], dim=1)
        smoothed = F.conv2d(F.pad(stats, (self.t_smooth - 1, 0)), self.time_kernel, groups=5)
        p_res_s, p_est_s, p_far_s, cross_re_s, cross_im_s = smoothed.split(1, dim=1)

        res_frame_energy = p_res_s.mean(dim=2, keepdim=True)
        est_frame_energy = p_est_s.mean(dim=2, keepdim=True)

        far_gain = torch.clamp(far_peak.reshape(batch, 1, 1, 1) * self.far_gate_scale, max=1e4)
        far_level = torch.clamp(torch.clamp(torch.sqrt(p_far_s), max=6.0) * far_gain, max=2.0)
        far_active = torch.clamp(far_level * far_level - 0.1, min=0.0, max=1.0) * valid_mask

        trigger = ((res_frame_energy > DTD_RES_THRESHOLD * est_frame_energy) & (valid_mask > 0.5)).to(linear_res.dtype)
        if self.dtd_hold > 1:
            trigger = F.max_pool1d(
                F.pad(trigger.reshape(batch, 1, -1), (self.dtd_hold - 1, 0)),
                self.dtd_hold, stride=1,
            ).reshape_as(trigger)
        dtd_ratio = res_frame_energy * torch.reciprocal(torch.clamp(est_frame_energy, min=POWER_EPS))
        dtd = torch.clamp((dtd_ratio - 0.40) * (1.0 / 1.45), min=0.0, max=1.0)
        dtd = torch.maximum(dtd, trigger * 0.52)

        # SubbandErleEstimator over causally valid clean echo-only frames.
        clean_w = valid_mask * (1.0 - trigger) * (est_frame_energy > POWER_EPS * 2.0).to(linear_res.dtype)
        nd_erle = torch.cat([(p_res_s * clean_w).sum(dim=-1, keepdim=True), (p_est_s * clean_w).sum(dim=-1, keepdim=True)], dim=1)
        has_clean = clean_w.sum(dim=-1, keepdim=True) > 3.0
        num_sm, den_sm = F.avg_pool2d(nd_erle, (9, 1), stride=1, padding=(4, 0), count_include_pad=False).split(1, dim=1)
        raw_erle_inv = num_sm * torch.reciprocal(torch.clamp(den_sm, min=POWER_EPS))
        erle_inv = torch.where(has_clean, raw_erle_inv, 0.10)
        erle_inv = torch.maximum(torch.clamp(erle_inv, max=0.50), self.erle_inv_min)

        st_gate = torch.clamp(1.0 - 2.2 * dtd, min=0.0)
        eff_est_weight = torch.maximum(erle_inv, self.res_est_weight * (st_gate * st_gate))

        inv_re, inv_es = torch.rsqrt(
            torch.cat([torch.clamp(p_res_s, min=POWER_EPS), torch.clamp(p_est_s, min=POWER_EPS)], dim=1)
        ).split(1, dim=1)
        inv_norm = inv_re * inv_es
        coh_re, coh_im = cross_re_s * inv_norm, cross_im_s * inv_norm
        coh = torch.clamp(coh_re * coh_re + coh_im * coh_im, min=0.0, max=1.0)
        late = self._late_reverb(p_est_s, reverb_decay, tail_resp)
        res_echo_pow = ((eff_est_weight * p_est_s + self.res_coh_weight * coh * p_res_s + late)
                        * far_active * (1.0 - 0.75 * dtd))

        floor = torch.clamp(
            1.0 - self.one_minus_min_gain * far_active + self.c_dtd * dtd,
            min=self.min_gain, max=1.0,
        )
        g_sub = torch.clamp(
            (p_res_s - res_echo_pow) * torch.reciprocal(torch.clamp(p_res_s, min=POWER_EPS)),
            min=self.min_gain * self.min_gain,
            max=1.0,
        )
        dt_blend = torch.clamp(1.8 * dtd, min=0.0, max=1.0)
        g_raw = g_sub + dt_blend * (torch.sqrt(g_sub) - g_sub)
        gain = torch.maximum(g_raw, floor)
        gain = gain + dt_blend * F.conv2d(F.pad(gain, (0, 0, 1, 1), mode="replicate"), self.freq_diff_kernel)
        gain = torch.maximum(self._rate_limit(gain), floor)
        return linear_res * gain


class RTAECModel(nn.Module):
    """
    Asymmetric decomposed two-stage frequency-domain convolutive AEC.

    Stage 1 solves a full `num_taps` (160 ms) block-Wiener filter over causally valid
    anchor-lag frames, preventing multi-lag Gram dilution when a delay jump occurs mid-block.
    Stage 2 runs 8 L2-cache-resident per-segment early-path solves (`seg_taps = 10`, 100 ms)
    warm-started from the carried acoustic filter while preserving Stage 1's late room taps
    on anchor segments and masking cross-jump frames at segment boundaries.
    """
    def __init__(self, custom_istft, num_lags=NUM_LAGS, num_taps=NUM_TAPS,
                 seg_taps=BLOCK_SEG_TAPS,
                 num_pre_taps=NUM_PRE_TAPS, num_segments=BLOCK_SEGMENTS,
                 segment_overlap=SEGMENT_OVERLAP, segment_crossfade=SEGMENT_CROSSFADE,
                 global_cg=GLOBAL_CG_SCHEDULE, segment_cg=SEGMENT_CG_SCHEDULE,
                 output_length=32000, auto_delay_align=AUTO_DELAY_ALIGN,
                 target_lag=TARGET_TDE_LAG, nonlinear_basis=NONLINEAR_BASIS,
                 reverb_gain=REVERB_GAIN, reverb_decay=REVERB_DECAY,
                 res_min_gain_db=RES_MIN_GAIN_DB):
        super().__init__()
        self.custom_istft = custom_istft
        self.num_lags = num_lags
        self.num_taps = num_taps
        self.seg_taps = min(int(seg_taps), int(num_taps))
        self.late_taps = self.num_taps - self.seg_taps
        self.num_pre_taps = num_pre_taps
        self.num_segments = num_segments
        self.global_cg = tuple(global_cg)
        self.segment_cg = tuple(segment_cg)
        self.output_length = output_length
        self.model_batch = STATIC_MODEL_BATCH
        self.signal_length = (int(output_length) + 2 * (NFFT // 2) - NFFT) // HOP_LENGTH + 1
        self.freq_bins = NFFT // 2 + 1
        self.ridge_scale = 10.0 ** (DIAG_LOAD_DB / 10.0)
        self.robust_c_sq = ROBUST_C * ROBUST_C
        self.band_smooth = IRLS_BAND_SMOOTH
        self.path_select_margin = PATH_SELECT_MARGIN
        self.auto_delay_align = auto_delay_align
        self.nonlinear_basis = nonlinear_basis
        self.num_channels = 2 if nonlinear_basis else 1
        self.w1 = self.num_taps * self.num_channels
        self.w2 = self.seg_taps * self.num_channels
        self.w_late = self.w1 - self.w2
        self.bounds = _segment_bounds(self.signal_length, num_segments, segment_overlap)
        self.pad_left = (num_lags - 1) + (num_taps - 1)
        self.pad_right = num_pre_taps
        self.pad_total = self.pad_left + self.pad_right

        if self.auto_delay_align:
            self.bulk_delay_align = DynamicDelayAlign(
                NFFT, HOP_LENGTH, MODEL_SAMPLE_RATE, self.signal_length,
                batch=STATIC_MODEL_BATCH, num_lags=num_lags, estimate_only=True,
                return_subhop=True,
                target_lag=target_lag, lo=TDE_BAND_LO, hi=min(self.freq_bins, TDE_BAND_HI),
                num_segments=num_segments, overlap=segment_overlap,
                prior_weight=TDE_PRIOR_WEIGHT, smooth=TDE_SMOOTH,
                prior_sigma=TDE_PRIOR_SIGMA,
                coarse_floor_ratio=TDE_COARSE_FLOOR_RATIO,
                coarse_second_ratio=TDE_COARSE_SECOND_RATIO,
                refined_floor_ratio=TDE_REFINED_FLOOR_RATIO,
                refined_second_ratio=TDE_REFINED_SECOND_RATIO,
                peak_exclusion=TDE_PEAK_EXCLUSION, refined_radius=TDE_REFINED_RADIUS,
                mic_activity_ratio=TDE_MIC_ACTIVITY_RATIO,
                level_target=LEVEL_TARGET,
                backfill=TDE_BACKFILL,
            )
        self.res_suppressor = ResidualEchoSuppressor(
            freq_bins=self.freq_bins, signal_length=self.signal_length,
            min_gain_db=res_min_gain_db,
            reverb_gain=reverb_gain, reverb_decay=reverb_decay,
            tail_offset=max(4, num_taps - num_pre_taps),
        )

        # Proportionate room-envelope ridge on the real (upper) half of [A_r; A_i].
        dist1 = torch.clamp(torch.arange(self.num_taps, dtype=torch.float32) - float(num_pre_taps + 2), min=0.0)
        tap_ridge1 = (self.ridge_scale * torch.exp(0.16 * dist1)).repeat(self.num_channels)
        self.register_buffer(
            'ridge_eye1',
            torch.cat([torch.diag(tap_ridge1), torch.zeros(self.w1, self.w1)], dim=0).unsqueeze(0),
        )
        self.register_buffer('ridge_vec1', tap_ridge1.reshape(1, self.w1, 1))
        self.register_buffer('diag_idx1', torch.arange(0, self.w1 * self.w1, self.w1 + 1, dtype=torch.int32))

        dist2 = dist1[:self.seg_taps]
        tap_ridge2 = (self.ridge_scale * torch.exp(0.16 * dist2)).repeat(self.num_channels)
        prior_ridge2 = ((self.ridge_scale * 3.5) * torch.exp(0.14 * dist2)).repeat(self.num_channels)
        self.register_buffer(
            'ridge_eye2',
            torch.cat([torch.diag(tap_ridge2), torch.zeros(self.w2, self.w2)], dim=0).unsqueeze(0),
        )
        self.register_buffer('ridge_vec2', tap_ridge2.reshape(1, self.w2, 1))
        self.register_buffer(
            'prior_eye2',
            torch.cat([torch.diag(prior_ridge2), torch.zeros(self.w2, self.w2)], dim=0).unsqueeze(0),
        )
        self.register_buffer('prior_vec2', prior_ridge2.reshape(1, self.w2, 1))
        self.register_buffer('diag_idx2', torch.arange(0, self.w2 * self.w2, self.w2 + 1, dtype=torch.int32))

        if self.nonlinear_basis:
            early_f_idx = torch.cat([
                torch.arange(0, self.seg_taps, dtype=torch.int32),
                torch.arange(self.num_taps, self.num_taps + self.seg_taps, dtype=torch.int32),
            ])
            late_f_idx = torch.cat([
                torch.arange(self.seg_taps, self.num_taps, dtype=torch.int32),
                torch.arange(self.num_taps + self.seg_taps, 2 * self.num_taps, dtype=torch.int32),
            ])
        else:
            early_f_idx = torch.arange(0, self.seg_taps, dtype=torch.int32)
            late_f_idx = torch.arange(self.seg_taps, self.num_taps, dtype=torch.int32)
        self.register_buffer('early_filt_idx', early_f_idx)
        if self.w_late > 0:
            self.register_buffer('late_filt_idx', late_f_idx)
            self.register_buffer('late_taps_idx', torch.cat([late_f_idx, late_f_idx + self.w1]))

        self.register_buffer('zero_filter', torch.zeros(self.freq_bins, self.w1, 2, dtype=torch.float32))
        self.register_buffer('complex_twist', torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32))
        self.register_buffer('default_lag', torch.zeros(STATIC_MODEL_BATCH, dtype=torch.int32))
        self.register_buffer('default_subhop', torch.zeros(STATIC_MODEL_BATCH, dtype=torch.float32))
        self.register_buffer(
            'rhs_mix_4x2',
            torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
        )
        self.register_buffer(
            'synth_mix',
            torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, -1.0, 1.0, 0.0]], dtype=torch.float32),
        )
        self.register_buffer('tap0_index', torch.tensor([0, self.w1], dtype=torch.int32))
        self.register_buffer('frame_axis', torch.arange(self.signal_length, dtype=torch.float32).reshape(1, 1, -1))
        self.register_buffer('fixed_decay', torch.full((1, 1, 1), reverb_decay, dtype=torch.float32))
        self.register_buffer('fixed_tail_resp', torch.full((1, 1, self.freq_bins, 1), reverb_gain, dtype=torch.float32))

        self.fit_start = min(num_pre_taps + REVERB_FIT_OFFSET, num_taps - 2)
        fit_axis = torch.arange(num_taps - self.fit_start, dtype=torch.float32)
        fit_axis = fit_axis - fit_axis.mean()
        self.register_buffer('decay_fit', (fit_axis / fit_axis.square().sum()).reshape(-1, 1))
        self.inv_freeze_range = float(1.0 / max(DTD_FREEZE_HI - DTD_FREEZE_LO, 1e-6))
        drift_range = max(PATH_DRIFT_HI - PATH_DRIFT_LO, 1e-6)
        self.drift_scale = float(1.0 / drift_range)
        self.drift_offset = float(PATH_DRIFT_LO / drift_range)
        self.drift_clean_scale = float(1.0 / max(PATH_DRIFT_CLEAN_HI - PATH_DRIFT_CLEAN_LO, 1e-6))

        tap_kernel1 = torch.zeros(num_taps, 1, num_taps, dtype=torch.float32)
        for k in range(num_taps):
            tap_kernel1[k, 0, num_taps - 1 - k] = 1.0
        self.register_buffer('tap_kernel1', tap_kernel1)

        tap_kernel2 = torch.zeros(self.seg_taps, 1, self.seg_taps, dtype=torch.float32)
        for k in range(self.seg_taps):
            tap_kernel2[k, 0, self.seg_taps - 1 - k] = 1.0
        self.register_buffer('tap_kernel2', tap_kernel2)

        self.register_buffer('tap_win1', torch.arange(-(num_taps - 1), self.signal_length, dtype=torch.int32))
        max_seg_span = max(end - start for start, end, _, _ in self.bounds)
        self.register_buffer('tap_win2', torch.arange(-(self.seg_taps - 1), max_seg_span, dtype=torch.int32))

        crossfade = _crossfade_profile(self.signal_length, num_segments, segment_crossfade)
        self.support_bounds = []
        for index, (start, end, _, _) in enumerate(self.bounds):
            nz = torch.nonzero(crossfade[index] > 0.0).reshape(-1)
            sup_st, sup_en = int(nz[0]), int(nz[-1]) + 1
            self.support_bounds.append((sup_st, sup_en, sup_st - start, sup_en - start))
            self.register_buffer(f'blend_{index}', crossfade[index, sup_st:sup_en].reshape(1, 1, sup_en - sup_st))

        selector = torch.zeros(self.signal_length, num_segments, dtype=torch.float32)
        for index, (_, _, core_start, core_end) in enumerate(self.bounds):
            selector[core_start:core_end, index] = 1.0
        self.register_buffer('core_selector', selector)

    def _reference_stack_one(self, far_one):
        if self.nonlinear_basis:
            real, imag = far_one.split(1, dim=1)
            magnitude = (real * real + imag * imag + 1e-12).sqrt()
            far_one = torch.cat([real, real * magnitude, imag, imag * magnitude], dim=1)
        far_one = far_one.reshape(2 * self.num_channels, self.freq_bins, self.signal_length)
        return F.pad(far_one.transpose(0, 1), (self.pad_left, self.pad_right))

    def _build_taps1(self, padded, lag):
        base = self.pad_total - lag.reshape(()).to(torch.int32)
        rows = 2 * self.num_channels * self.freq_bins
        idx = torch.clamp(base + self.tap_win1, 0, padded.shape[-1] - 1)
        line = torch.index_select(padded.reshape(rows, 1, -1), -1, idx)
        return F.conv1d(line, self.tap_kernel1).reshape(self.freq_bins, 2 * self.w1, self.signal_length)

    def _build_taps2(self, padded, lag, start, end):
        span = end - start
        base = self.pad_total + start - lag.reshape(()).to(torch.int32)
        rows = 2 * self.num_channels * self.freq_bins
        win = self.tap_win2[:span + self.seg_taps - 1]
        idx = torch.clamp(base + win, 0, padded.shape[-1] - 1)
        line = torch.index_select(padded.reshape(rows, 1, -1), -1, idx)
        return F.conv1d(line, self.tap_kernel2).reshape(self.freq_bins, 2 * self.w2, span)

    def _normal_equations(self, stacked_taps, mic, weight, width, ridge_eye, ridge_vec, diag_idx,
                          prior_filt=None, prior_gate=None):
        weighted = stacked_taps if weight is None else stacked_taps * weight
        gram = torch.matmul(weighted, stacked_taps.transpose(-1, -2))
        cross = torch.matmul(weighted, mic.transpose(-1, -2))
        top, bottom = gram.split(width, dim=1)
        rr, ri = top.split(width, dim=-1)
        ir, ii = bottom.split(width, dim=-1)
        matrix_r = rr + ii
        matrix_i = ir - ri
        cross_r, cross_i = cross.split(width, dim=1)
        rhs = torch.matmul(torch.cat([cross_r, cross_i], dim=-1), self.rhs_mix_4x2)
        diag = torch.index_select(
            matrix_r.reshape(self.freq_bins, width * width), -1, diag_idx
        ).reshape(self.freq_bins, width, 1)
        bin_power = diag.mean(dim=1, keepdim=True)
        inv = torch.reciprocal(bin_power + bin_power.mean() * BIN_FLOOR_RATIO + POWER_EPS)
        stacked = torch.cat([matrix_r, matrix_i], dim=1) * inv + ridge_eye
        rhs = rhs * inv
        ridge_tot = ridge_vec
        if prior_filt is not None and prior_gate is not None:
            stacked = stacked + prior_gate * self.prior_eye2
            rhs = rhs + prior_gate * (self.prior_vec2 * prior_filt)
            ridge_tot = ridge_tot + prior_gate * self.prior_vec2
        return stacked, rhs, torch.reciprocal(diag * inv + ridge_tot)

    def _conjugate_gradient(self, stacked, rhs, precond, sol, width, iterations, is_zero):
        def apply(direction):
            product = torch.matmul(stacked, direction)
            upper, lower = product.split(width, dim=1)
            return upper + torch.matmul(lower, self.complex_twist)

        res = rhs if is_zero else (rhs - apply(sol))
        z = res * precond
        direction = z
        rz = (res * z).sum(dim=(1, 2), keepdim=True)
        for it in range(iterations):
            curve = apply(direction)
            curvature = torch.maximum((direction * curve).sum(dim=(1, 2), keepdim=True),
                                      (direction * direction).sum(dim=(1, 2), keepdim=True) * CG_CURVATURE_FLOOR)
            step = rz / torch.clamp(curvature, min=CG_EPS)
            sol = torch.clamp(sol + step * direction, min=-FILTER_LIMIT, max=FILTER_LIMIT)
            if it == iterations - 1:
                break
            res = res - step * curve
            z = res * precond
            rz_next = (res * z).sum(dim=(1, 2), keepdim=True)
            direction = z + (rz_next / torch.clamp(rz, min=CG_EPS)) * direction
            rz = rz_next
        return sol

    def _synthesize_echo(self, filt, stacked_taps, width):
        m1, m2 = torch.matmul(filt, self.synth_mix).split(2, dim=-1)
        operator = torch.cat([m1, m2], dim=1).transpose(-1, -2)
        return torch.matmul(operator, stacked_taps)

    def _robust_weight(self, residual, valid_mask, bin_gain):
        span = residual.shape[-1]
        scaled = residual * bin_gain
        power = scaled.square().sum(dim=1, keepdim=True).reshape(1, 1, self.freq_bins, span)
        power = F.avg_pool2d(
            power, (2 * self.band_smooth + 1, 1), stride=1,
            padding=(self.band_smooth, 0), count_include_pad=False,
        ).reshape(self.freq_bins, 1, span)
        vm_count = torch.clamp(valid_mask.sum(), min=1.0)
        if IRLS_SCALE_MODE == 'geometric':
            scale = torch.exp((torch.log(power + ROBUST_EPS) * valid_mask).sum(dim=-1, keepdim=True) / vm_count)
        else:
            scale = (power * valid_mask).sum(dim=-1, keepdim=True) / vm_count
        scale = scale * self.robust_c_sq + ROBUST_EPS
        return (scale / (power + scale)) * valid_mask

    def _reverb_params(self, filt):
        """Estimate room power decay and bounded late-tail energy ratio."""
        taps = filt[:, :self.num_taps].clamp(min=-64.0, max=64.0)
        tap_pow = taps.square().sum(dim=-1)
        mean_tap = tap_pow.mean(dim=0, keepdim=True)
        slope = torch.matmul(torch.log(torch.clamp(mean_tap[:, self.fit_start:], min=POWER_EPS)), self.decay_fit)
        decay = torch.clamp(torch.exp(slope), REVERB_DECAY_MIN, REVERB_DECAY_MAX).reshape(1, 1, 1)

        direct_pow = torch.clamp(tap_pow[:, :min(6, self.num_taps)].sum(dim=1, keepdim=True), min=POWER_EPS)
        tail_pow = tap_pow[:, max(0, self.num_taps - 3):].mean(dim=1, keepdim=True) * 4.5
        avg_ratio = torch.clamp(tail_pow.sum() / direct_pow.sum(), 0.02, 0.36)
        bin_ratio = torch.clamp(torch.maximum(tail_pow / direct_pow, avg_ratio), 0.02, 0.38).reshape(1, 1, self.freq_bins, 1)
        tail_resp = F.avg_pool2d(bin_ratio, (5, 1), stride=1, padding=(2, 0), count_include_pad=False)
        return decay, tail_resp

    def _linear_stage_one(self, mix_one, far_one, seg_lags_vec):
        frames = self.signal_length
        padded = self._reference_stack_one(far_one)
        mic = mix_one.reshape(2, self.freq_bins, frames).transpose(0, 1)
        far_frame_pow = far_one.reshape(2, self.freq_bins, frames).square().sum(dim=(0, 1)).reshape(1, frames)
        far_seg_pow = torch.matmul(far_frame_pow, self.core_selector) + 1e-6  # (1, S)

        # Far-energy-weighted consensus anchor: silent far-end pause segments (lag 0) have ~0
        # render energy and can never hijack Stage 1 away from active echo segments!
        lag_compat = ((seg_lags_vec.unsqueeze(1) - seg_lags_vec.unsqueeze(0)).abs() <= 1).to(mix_one.dtype)
        seg_scores = torch.matmul(far_seg_pow, lag_compat).reshape(self.num_segments)
        anchor = seg_lags_vec[seg_scores.argmax()]

        active_seg = far_seg_pow.reshape(self.num_segments) > (0.05 * far_seg_pow.mean())
        min_active_lag = torch.where(active_seg, seg_lags_vec, anchor).amin()
        max_active_lag = torch.where(active_seg, seg_lags_vec, anchor).amax()
        block_moved = (max_active_lag != min_active_lag).to(mix_one.dtype).reshape(1, 1, 1)

        valid_post = torch.clamp(self.frame_axis - min_active_lag.float() + 1.0, 0.0, 1.0)
        valid_ramp = torch.clamp((self.frame_axis - anchor.float() + 1.0) * (1.0 / 6.0), 0.0, 1.0)

        anc_seg_w = ((seg_lags_vec - anchor).abs() < 4).to(mix_one.dtype).reshape(self.num_segments, 1)
        non_anc_seg_w = 1.0 - anc_seg_w
        tot_far_e = far_seg_pow.sum()
        anc_far_e = torch.matmul(far_seg_pow, anc_seg_w).reshape(())
        non_anc_far_e = torch.matmul(far_seg_pow, non_anc_seg_w).reshape(())
        non_anc_count = ((seg_lags_vec - anchor).abs() >= 4).to(torch.int32).sum()
        # Split Stage 1 ONLY on >=4-hop (40ms+) jumps where both sides carry real render energy!
        multi_jump = (non_anc_count >= 3) & (anc_far_e > 0.15 * tot_far_e) & (non_anc_far_e > 0.15 * tot_far_e)

        anc_frame_mask = torch.matmul(self.core_selector, anc_seg_w).reshape(1, 1, frames)
        valid_stage1 = torch.where(multi_jump, valid_ramp * anc_frame_mask, valid_ramp)
        s1_count = torch.clamp(valid_stage1.sum(), min=1.0)
        mic_valid_pow = (mic.square().sum(dim=1, keepdim=True) * valid_stage1).sum(dim=-1, keepdim=True) / s1_count
        bin_gain = torch.rsqrt(mic_valid_pow + POWER_EPS)

        stacked_taps = self._build_taps1(padded, anchor)
        anchor_far = torch.index_select(stacked_taps, 1, self.tap0_index)
        weight = valid_stage1
        filt = self.zero_filter
        is_zero = True
        last_round = len(self.global_cg) - 1
        for round_index, iterations in enumerate(self.global_cg):
            stacked, rhs, precond = self._normal_equations(
                stacked_taps, mic, weight, self.w1, self.ridge_eye1, self.ridge_vec1, self.diag_idx1
            )
            filt = self._conjugate_gradient(stacked, rhs, precond, filt, self.w1, iterations, is_zero)
            is_zero = False
            echo = self._synthesize_echo(filt, stacked_taps, self.w1)
            residual = mic - echo
            if round_index != last_round:
                weight = self._robust_weight(residual, valid_stage1, bin_gain)

        res_power = residual.square().sum(dim=1, keepdim=True).mean(dim=0, keepdim=True)
        echo_power = echo.square().sum(dim=1, keepdim=True).mean(dim=0, keepdim=True)
        dt_trig = ((res_power > DTD_SOLVER_THRESHOLD * echo_power) & (valid_stage1 > 0.5)).to(mix_one.dtype)
        if DTD_HOLD > 1:
            dt_trig = F.max_pool1d(F.pad(dt_trig, (DTD_HOLD - 1, 0)), DTD_HOLD, stride=1)
        dtd_mask = (1.0 - (1.0 - DTD_FLOOR) * dt_trig) * valid_post

        clean_share = torch.where(multi_jump, (dtd_mask * anc_frame_mask).sum(), dtd_mask.sum()) / s1_count
        res_core = torch.matmul((res_power * dtd_mask).reshape(1, frames), self.core_selector)
        echo_core = torch.matmul((echo_power * dtd_mask).reshape(1, frames), self.core_selector)
        core_valid = torch.matmul(valid_stage1.reshape(1, frames), self.core_selector) > 4.0
        seg_ratios = torch.where(core_valid, res_core / torch.clamp(echo_core, min=POWER_EPS), torch.zeros_like(res_core))
        drift = torch.clamp(seg_ratios.amax() * self.drift_scale - self.drift_offset, 0.0, 1.0)
        evidence = torch.clamp((clean_share - PATH_DRIFT_CLEAN_LO) * self.drift_clean_scale, 0.0, 1.0)
        echo_only_drift = (drift * evidence).reshape(1, 1, 1)
        track = torch.maximum(block_moved, echo_only_drift)

        if ADAPTIVE_REVERB_DECAY:
            reverb_decay, tail_resp = self._reverb_params(filt)
        else:
            reverb_decay, tail_resp = self.fixed_decay, self.fixed_tail_resp

        anchor_echo = echo
        filt_early = torch.index_select(filt, 1, self.early_filt_idx)
        if self.w_late > 0:
            filt_late = torch.index_select(filt, 1, self.late_filt_idx)
            late_taps_global = torch.index_select(stacked_taps, 1, self.late_taps_idx)
            anchor_late = self._synthesize_echo(filt_late, late_taps_global, self.w_late)
        else:
            anchor_late = None

        seg_compat_cols = torch.matmul(self.core_selector, lag_compat)  # (frames, S), zero extra constant
        echo_drift_jump = multi_jump | (
            (clean_share.reshape(()) > 0.72)
            & (((seg_lags_vec - anchor).abs() >= 2).to(torch.int32).sum() >= 2)
        )
        ej_gate = echo_drift_jump.reshape(1, 1, 1)

        carried_early = filt_early
        weighted_supports = []
        last_segment_round = len(self.segment_cg) - 1
        for index, (start, end, _, _) in enumerate(self.bounds):
            s_lag = seg_lags_vec[index]
            sup_st, sup_en, rel_st, rel_en = self.support_bounds[index]
            seg_mic = mic[..., start:end]
            anchor_seg = anchor_echo[..., start:end]

            exact_anchor = s_lag == anchor
            in_s1_span = (s_lag >= anchor) & ((s_lag - anchor) <= (self.num_taps - self.seg_taps))
            anchor_gate = exact_anchor.to(mix_one.dtype).reshape(1, 1, 1)
            s1_span_gate = in_s1_span.to(mix_one.dtype).reshape(1, 1, 1)
            # Only regularize toward seg_init when seg_init == filt_early (exact_anchor), never toward 0!
            prior_gate = anchor_gate * (1.0 - echo_only_drift)
            late_seg = (anchor_late[..., start:end] * anchor_gate) if anchor_late is not None else 0.0
            target_seg = seg_mic - late_seg

            taps_s = self._build_taps2(padded, s_lag, start, end)
            warm_echo = self._synthesize_echo(carried_early, taps_s, self.w2) + late_seg
            echo_c = torch.where(ej_gate, warm_echo, anchor_seg * s1_span_gate)
            seg_init = torch.where(ej_gate, carried_early, filt_early * anchor_gate)

            v_causal = torch.clamp((self.frame_axis[:, :, start:end] - s_lag.float() + 1.0) * (1.0 / 4.0), 0.0, 1.0)
            v_compat = torch.where(
                echo_drift_jump,
                seg_compat_cols[start:end, index].reshape(1, 1, end - start),
                torch.ones_like(v_causal),
            )
            v_s = v_causal * v_compat
            v_sum = torch.clamp(v_s.sum(), min=1.0)
            seg_dtd = torch.where(echo_drift_jump & (~exact_anchor), v_s, dtd_mask[..., start:end] * v_compat)

            w_s = self._robust_weight(seg_mic - echo_c, v_s, bin_gain) * seg_dtd
            f_s = seg_init
            for round_index, iterations in enumerate(self.segment_cg):
                st_s, rhs_s, pre_s = self._normal_equations(
                    taps_s, target_seg, w_s, self.w2, self.ridge_eye2, self.ridge_vec2, self.diag_idx2,
                    prior_filt=seg_init, prior_gate=prior_gate,
                )
                f_s = self._conjugate_gradient(st_s, rhs_s, pre_s, f_s, self.w2, iterations, False)
                echo_s = self._synthesize_echo(f_s, taps_s, self.w2) + late_seg
                if round_index != last_segment_round:
                    w_s = self._robust_weight(seg_mic - echo_s, v_s, bin_gain) * seg_dtd

            carried_error = ((seg_mic - anchor_seg).square() * v_s).sum() / v_sum
            solved_error = ((seg_mic - echo_s).square() * v_s).sum() / v_sum
            advantage = (carried_error - solved_error) / torch.clamp(carried_error + solved_error, min=POWER_EPS)
            prefer = ((advantage + self.path_select_margin > 0.0) & (v_s.sum() > 6.0)).to(mix_one.dtype).reshape(1, 1, 1)
            take = track * prefer
            clean_frac = seg_dtd.sum() / v_sum
            trust = torch.clamp((clean_frac - DTD_FREEZE_LO) * self.inv_freeze_range, 0.0, 1.0).reshape(1, 1, 1) * take
            carried_early = torch.where(ej_gate, seg_init + (f_s - seg_init) * trust, carried_early)
            echo_seg = echo_c + (echo_s - echo_c) * trust
            echo_seg = anchor_seg + (echo_seg - anchor_seg) * take
            weighted_supports.append(echo_seg[..., rel_st:rel_en] * getattr(self, f'blend_{index}'))

        chunks = []
        cursor = 0
        for index in range(self.num_segments):
            sup_st, sup_en, _, _ = self.support_bounds[index]
            cur_piece = weighted_supports[index]
            next_st = self.support_bounds[index + 1][0] if index + 1 < self.num_segments else frames
            mid_s = cursor - sup_st
            mid_e = next_st - sup_st
            if mid_e > mid_s:
                chunks.append(cur_piece[..., mid_s:mid_e])
            if index + 1 < self.num_segments:
                ov_len = sup_en - next_st
                if ov_len > 0:
                    chunks.append(cur_piece[..., mid_e:mid_e + ov_len] + weighted_supports[index + 1][..., :ov_len])
                cursor = sup_en
            else:
                cursor = frames
        total = torch.cat(chunks, dim=-1)
        echo_est = total.transpose(0, 1).reshape(1, 2, self.freq_bins, frames)
        far_ref = anchor_far.transpose(0, 1).reshape(1, 2, self.freq_bins, frames)
        return echo_est, far_ref, reverb_decay, tail_resp, valid_post.reshape(1, 1, 1, frames), min_active_lag

    def linear_stage(self, mix_comp, far_comp, peak, segment_lags=None):
        """Two-stage linear echo estimate across one or more batch windows."""
        batch = self.model_batch
        if segment_lags is None:
            if self.auto_delay_align:
                res = self.bulk_delay_align(mix_comp, far_comp, peak)
                segment_lags = res[0] if isinstance(res, tuple) else res
            else:
                segment_lags = [self.default_lag] * self.num_segments

        lags_mat = torch.stack(segment_lags, dim=1)  # (batch, num_segments)
        if batch == 1:
            return self._linear_stage_one(mix_comp, far_comp, lags_mat[0])

        echos, fars, decays, tails, valids, anchors = [], [], [], [], [], []
        for b_idx in range(batch):
            ee, fr, dc, tr, vm, an = self._linear_stage_one(
                mix_comp[b_idx:b_idx + 1], far_comp[b_idx:b_idx + 1], lags_mat[b_idx]
            )
            echos.append(ee)
            fars.append(fr)
            decays.append(dc)
            tails.append(tr)
            valids.append(vm)
            anchors.append(an)
        return (
            torch.cat(echos, dim=0),
            torch.cat(fars, dim=0),
            torch.cat(decays, dim=0),
            torch.cat(tails, dim=0),
            torch.cat(valids, dim=0),
            torch.stack(anchors, dim=0),
        )

    def forward_with_anchor(self, mix_comp, far_comp, peak, segment_lags=None):
        echo_est, aligned_far, reverb_decay, tail_resp, valid_mask, anchor = self.linear_stage(
            mix_comp, far_comp, peak, segment_lags=segment_lags
        )
        clean_res = self.res_suppressor(
            mix_comp - echo_est, echo_est, aligned_far, reverb_decay, tail_resp,
            valid_mask, peak[self.model_batch:],
        )
        wav = self.custom_istft.forward_packed(
            clean_res.reshape(self.model_batch, 2 * self.freq_bins, self.signal_length)
        )
        return wav, anchor

    def forward(self, mix_comp, far_comp, peak, segment_lags=None):
        wav, _ = self.forward_with_anchor(mix_comp, far_comp, peak, segment_lags=segment_lags)
        return wav


class RTAEC(nn.Module):
    """End-to-end RTAEC wrapper with sub-sample waveform alignment, 16 kHz core, and PCM scaling."""
    def __init__(self, rtaec_model, custom_stft, in_sample_rate=16000, out_sample_rate=16000,
                 use_batch_fold=False, fold_window=0, model_audio_length=0, output_audio_length=0):
        super().__init__()
        self.model = rtaec_model
        self.custom_stft = custom_stft
        self.use_batch_fold = use_batch_fold
        self.fold_window = fold_window
        self.model_audio_length = model_audio_length
        self.output_audio_length = output_audio_length
        self.model_batch = rtaec_model.model_batch
        self.signal_length = rtaec_model.signal_length
        self.freq_bins = NFFT // 2 + 1
        self.in_sample_rate = in_sample_rate
        self.out_sample_rate = out_sample_rate
        self.in_sample_rate_scale = in_sample_rate / MODEL_SAMPLE_RATE
        self.out_sample_rate_scale = out_sample_rate / MODEL_SAMPLE_RATE
        self.resample_before_centering = self.in_sample_rate_scale > 1.0
        self.resample_after_centering = self.in_sample_rate_scale < 1.0
        self.output_resample_before_pcm = self.out_sample_rate_scale < 1.0
        self.output_resample_after_pcm = self.out_sample_rate_scale > 1.0
        self.input_pcm_scale_folded = "int" in IN_AUDIO_DTYPE.lower() and custom_stft.input_scale != 1.0
        self.output_pcm_scale_folded = (
            "int" in OUT_AUDIO_DTYPE.lower()
            and hasattr(rtaec_model.custom_istft, 'inv_win_sum')
            and rtaec_model.custom_istft.output_scale != 1.0
        )
        if self.model.auto_delay_align:
            self.subhop_aligner = SubHopWaveformAligner(
                self.model_audio_length, max_shift=HOP_LENGTH, batch=self.model_batch
            )
        self.register_buffer('inv_int16', torch.tensor(INV_INT16, dtype=torch.float32))
        self.register_buffer('pcm_scale', torch.tensor(32767.0, dtype=torch.float32))

    def analyze_with_lags(self, near_end_audio, far_end_audio):
        """Front end: centring, resampling, peak normalisation, STFT, and sub-sample far-end alignment."""
        batch = self.model_batch
        audio_pair = torch.cat([near_end_audio, far_end_audio], dim=0).to(self.inv_int16.dtype)
        if self.use_batch_fold:
            audio_pair = audio_pair.reshape(2 * batch, 1, self.fold_window)
        if self.resample_before_centering:
            audio_pair = F.interpolate(audio_pair, size=self.model_audio_length,
                                       mode='linear', align_corners=False)
        if "int" in IN_AUDIO_DTYPE.lower() and not self.input_pcm_scale_folded:
            audio_pair = audio_pair * self.inv_int16
        audio_pair = audio_pair - audio_pair.mean(dim=2, keepdim=True)
        if self.resample_after_centering:
            audio_pair = F.interpolate(audio_pair, size=self.model_audio_length,
                                       mode='linear', align_corners=False)
        # Per-row peak normalisation bounds every spectral power and Gram sum for float16.
        peak = torch.clamp(audio_pair.abs().amax(dim=2, keepdim=True), min=PEAK_FLOOR)
        norm_pair = audio_pair * (LEVEL_TARGET / peak)
        pair_comp = self.custom_stft(norm_pair).view(
            2 * batch, 2, self.freq_bins, self.signal_length)
        mix_comp, far_raw = pair_comp.split(batch, dim=0)
        if self.model.auto_delay_align:
            segment_lags, subhop_shift = self.model.bulk_delay_align(mix_comp, far_raw, peak)
            far_shifted = self.subhop_aligner(norm_pair[batch:], subhop_shift)
            far_comp = self.custom_stft(far_shifted).view(
                batch, 2, self.freq_bins, self.signal_length
            )
        else:
            segment_lags = [self.model.default_lag] * self.model.num_segments
            subhop_shift = self.model.default_subhop
            far_comp = far_raw
        return mix_comp, far_comp, peak, segment_lags, subhop_shift

    def analyze(self, near_end_audio, far_end_audio):
        mix_comp, far_comp, peak, _, _ = self.analyze_with_lags(near_end_audio, far_end_audio)
        return mix_comp, far_comp, peak

    def forward_with_anchor(self, near_end_audio, far_end_audio):
        batch = self.model_batch
        mix_comp, far_comp, peak, segment_lags, _ = self.analyze_with_lags(near_end_audio, far_end_audio)
        audio, anchor = self.model.forward_with_anchor(
            mix_comp, far_comp, peak, segment_lags=segment_lags
        )
        audio = audio * (peak[:batch] * INV_LEVEL_TARGET)
        if self.output_resample_before_pcm:
            audio = F.interpolate(audio, size=self.output_audio_length,
                                  mode='linear', align_corners=False)
        if "int" in OUT_AUDIO_DTYPE.lower() and not self.output_pcm_scale_folded:
            audio = audio * self.pcm_scale
        if self.output_resample_after_pcm:
            audio = F.interpolate(audio, size=self.output_audio_length,
                                  mode='linear', align_corners=False)
        if self.use_batch_fold:
            audio = audio.reshape(1, 1, -1)
            anchor = anchor.amin()
        if "int" in OUT_AUDIO_DTYPE.lower():
            out_audio = audio.clamp(min=-32768.0, max=32767.0).to(torch.int16)
        elif "32" in OUT_AUDIO_DTYPE:
            out_audio = audio
        else:
            out_audio = audio.to(torch.float16)
        return out_audio, anchor.reshape(())

    def forward(self, near_end_audio, far_end_audio):
        out_audio, _ = self.forward_with_anchor(near_end_audio, far_end_audio)
        return out_audio


class RTAECOverlap(nn.Module):
    """RTAEC with delay-aware causal block overlap inside the graph.

    In streaming windows (`prev_offset > 0`), samples before `(anchor_lag + num_taps) * hop`
    in the current window lack causal far-end reference history (whose render frames sat in
    the previous window), whereas `prev_output` already cancelled those exact samples cleanly
    at the tail of the previous window. Holding `weight = 0` (`100%` `prev_output`) across
    that causal warmup before executing the raised-sine crossfade eliminates inter-window
    echo re-injection while keeping zero extra latency.
    """
    def __init__(self, rtaec, input_length, output_length, input_hop):
        super().__init__()
        self.rtaec = rtaec
        self.input_length = input_length
        self.output_length = output_length
        self.input_hop = input_hop
        self.out_scale = output_length / input_length
        self.output_hop = max(1, int(round(HOP_LENGTH * rtaec.out_sample_rate / MODEL_SAMPLE_RATE)))
        self.num_taps = int(rtaec.model.num_taps)
        self.min_fade_samples = 3 * self.output_hop
        self.register_buffer('phase', torch.arange(output_length, dtype=torch.float32) + 0.5)

    def stride(self, overlap_ratio):
        """Output-rate stride S (same rule as Inference chunk_geometry, R:302-319)."""
        L, h = self.input_length, self.input_hop
        aligned = torch.ceil(torch.round(L * (1.0 - overlap_ratio)) / h) * h
        stride_in = torch.clamp(aligned, min=h, max=L - h)
        stride_in = torch.where(overlap_ratio > 0, stride_in, torch.full_like(stride_in, L))
        return torch.round(stride_in * self.out_scale).to(torch.int64)

    def forward(self, near_end_audio, far_end_audio, prev_output, overlap_ratio, prev_offset):
        audio, anchor_lag = self.rtaec.forward_with_anchor(near_end_audio, far_end_audio)
        audio = audio.float()
        L = self.output_length
        stride = self.stride(overlap_ratio)
        overlap = L - stride

        off = torch.clamp(prev_offset.reshape(()), min=0, max=L)
        valid_prev = L - off
        eff_overlap = torch.minimum(overlap, valid_prev)

        warmup = (anchor_lag.to(torch.int64) + self.num_taps) * self.output_hop
        hold_prev = torch.where(
            (off > 0) & (eff_overlap > self.min_fade_samples),
            torch.minimum(torch.clamp(warmup, min=0), torch.clamp(eff_overlap - self.min_fade_samples, min=0)),
            torch.zeros_like(eff_overlap),
        )
        fade_span = torch.clamp(eff_overlap - hold_prev, min=1).to(torch.float32)
        ramp = torch.clamp((self.phase - hold_prev.to(torch.float32)) / fade_span, 0.0, 1.0)
        sin_w = torch.sin((0.5 * math.pi) * ramp) ** 2

        head = (overlap_ratio > 0) & (eff_overlap > 0) & (self.phase < eff_overlap.to(torch.float32))
        weight = torch.where(head, sin_w, torch.ones_like(sin_w))
        previous = F.pad(prev_output.float()[:, :, off:], (0, L))[:, :, :L]
        window = audio * weight + previous * (1.0 - weight)
        new_audio = window[:, :, :stride.reshape(())]
        if "int" in OUT_AUDIO_DTYPE.lower():
            new_audio = new_audio.clamp(min=-32768.0, max=32767.0).to(torch.int16)
        elif "16" in OUT_AUDIO_DTYPE:
            new_audio = new_audio.to(torch.float16)
        return new_audio, window


def _build_periodic_cola_hop(win_len: int, n_fft: int, hop_len: int, window_type: str) -> torch.Tensor:
    """One-hop periodic COLA reciprocal folded directly into the ISTFT synthesis kernel."""
    from STFT_Process import create_padded_window
    w_sq = create_padded_window(win_len, n_fft, window_type).square()
    raw = F.conv_transpose1d(torch.ones(1, 1, 16), w_sq.reshape(1, 1, -1), stride=hop_len, padding=0)
    s0 = math.ceil((n_fft - hop_len) / hop_len) * hop_len
    return 1.0 / raw[0, 0, s0:s0 + hop_len].clamp_min(1e-11)


class StreamingDelayTracker(nn.Module):
    """
    Causal stateful two-stage Nyquist-exact analytic GCC-PHAT delay & SRO drift tracker (0..950 ms):
      - Stage A: 48-bin (62.5..1562.5 Hz) complex analytic envelope projection onto a 1536-bin (10-sample)
        sub-hop grid (`z_inst`, `z_fast`, `z_slow`) with valid-grid floor masking, diffuse RIR leading-edge
        onset selection, and false-jump-immune dual-horizon jump detection.
      - Stage B: 152-bin (62.5..4812.5 Hz) 2-sample analytic envelope + parabolic sub-sample refiner.
    """

    def __init__(self, sub_hops=10, num_lags=NUM_LAGS, sub_grid=TDE_SUB_GRID, lo=TDE_BAND_LO, hi=TDE_BAND_HI,
                 coarse_bands=TDE_COARSE_BANDS, nfft=NFFT, hop_length=HOP_LENGTH, target_lag=TARGET_TDE_LAG,
                 switch_confirm=TDE_SWITCH_CONFIRM, switch_confirm_match=TDE_SWITCH_CONFIRM_MATCH,
                 switch_confirm_small=TDE_SWITCH_CONFIRM_SMALL,
                 switch_confirm_established=TDE_SWITCH_CONFIRM_ESTABLISHED):
        super().__init__()
        self.sub_hops = int(sub_hops)
        self.num_lags = int(num_lags)
        self.sub_grid = int(sub_grid)
        self.total_grid = self.num_lags * self.sub_grid
        self.lo = int(lo)
        self.hi = min(nfft // 2 + 1, int(hi))
        self.bands = self.hi - self.lo
        self.coarse_bands = min(self.bands, int(coarse_bands))
        self.hop_length = int(hop_length)
        self.target_lag = int(target_lag)
        self.switch_confirm = bool(switch_confirm)
        self.switch_confirm_match = int(switch_confirm_match)
        self.switch_confirm_small = int(switch_confirm_small)
        self.switch_confirm_established = float(switch_confirm_established)
        self.register_buffer('zero_i64', torch.tensor(0, dtype=torch.int64))
        self.phat_eps = POWER_EPS
        self.conf_bias = POWER_EPS
        self.rms_floor = float(LEVEL_TARGET * (1e-5 ** 0.5))
        self.mic_rms_floor = self.rms_floor * 2.0
        self.mic_rms_ratio = float(TDE_MIC_ACTIVITY_RATIO ** 0.5) * 1.8
        self.min_active_frames = float(min(2, self.sub_hops))
        self.ovlp_floor = float(min(4, max(1, self.sub_hops // 2)))
        self.cand_ovlp_floor = float(min(5, max(2, (self.sub_hops + 1) // 2)))
        self.j0_min = float(min(7, max(2, int(round(0.7 * self.sub_hops)))))
        self.j1_min = float(min(6, max(2, int(round(0.6 * self.sub_hops)))))

        self.cc_fast_a = float(math.exp(-self.sub_hops / 9.0))
        self.cc_slow_a = float(math.exp(-self.sub_hops / 65.0))
        self.fine_a = float(math.exp(-self.sub_hops / 36.0))
        self.register_buffer('j_min_pair', torch.tensor([self.j0_min, self.j1_min], dtype=torch.float32))
        self.register_buffer('gone_mult_pair', torch.tensor([1.85, 2.40], dtype=torch.float32))
        self.register_buffer(
            'thresh_pair',
            torch.tensor([[2.8, 3.5, 1.18, 1.30], [4.3, 5.0, 1.36, 1.48]], dtype=torch.float32),
        )

        step_p = float(self.hop_length) / float(self.sub_grid)
        sub_offsets = (torch.arange(self.sub_grid, dtype=torch.float32) - (self.sub_grid - 1) * 0.5) * step_p
        ks_c = torch.arange(self.lo, self.lo + self.coarse_bands, dtype=torch.float32).reshape(-1, 1)
        win_c = torch.sin(
            math.pi * (torch.arange(self.coarse_bands, dtype=torch.float32) + 0.5) / float(self.coarse_bands)
        )
        win_c = (win_c / win_c.sum()).reshape(-1, 1)

        angles = (-2.0 * math.pi / float(nfft)) * (ks_c * sub_offsets.reshape(1, -1))
        wc = (win_c * torch.cos(angles)).transpose(0, 1)
        ws = (win_c * torch.sin(angles)).transpose(0, 1)
        self._coarse_sym = (self.sub_grid % 2 == 0)
        if self._coarse_sym:
            self.half_g = self.sub_grid // 2
            self.register_buffer('coarse_cs_half', torch.cat([wc[:self.half_g], ws[:self.half_g]], dim=0))
            self.register_buffer('flip_half_g', torch.arange(self.half_g - 1, -1, -1, dtype=torch.int64))
        else:
            top = torch.stack([wc, ws], dim=2).reshape(self.sub_grid, 2 * self.coarse_bands)
            bot = torch.stack([-ws, wc], dim=2).reshape(self.sub_grid, 2 * self.coarse_bands)
            self.register_buffer('analytic_basis', torch.cat([top, bot], dim=0))

        lags_f = torch.arange(self.num_lags, dtype=torch.float32).reshape(self.num_lags, 1) * float(self.hop_length)
        grid_delays = (lags_f + sub_offsets.reshape(1, self.sub_grid)).reshape(-1)
        self.register_buffer('grid_delays', grid_delays)
        if self.total_grid <= 2048:
            self.register_buffer('grid_axis_f', torch.arange(self.total_grid, dtype=torch.float32).reshape(1, -1))
            self._use_float_grid_axis = True
        else:
            self.register_buffer('grid_axis', torch.arange(self.total_grid, dtype=torch.int64).reshape(1, -1))
            self._use_float_grid_axis = False
        self.register_buffer('flip_lag_idx', torch.arange(self.num_lags - 1, -1, -1, dtype=torch.int64))
        self.register_buffer('prev_win_offs', torch.arange(5, dtype=torch.int64))

        ks = torch.arange(self.lo, self.hi, dtype=torch.float32).reshape(-1, 1)
        band_win = torch.sin(
            math.pi * (torch.arange(self.bands, dtype=torch.float32) + 0.5) / float(self.bands)
        )
        band_win = (band_win / band_win.sum()).reshape(-1, 1)
        fine_step = max(1, round(self.hop_length / 80))
        span = ((int(round(0.850 * self.hop_length))) // fine_step) * fine_step
        taus = torch.arange(-span, span + fine_step, fine_step, dtype=torch.float32)
        self.num_fine = int(taus.numel())
        self.fine_half = (self.num_fine - 1) // 2
        self.fine_step = float(fine_step)
        self.fine_span = float(span)
        self.fine_excl = max(3, round(24.0 / self.fine_step))
        # Mirror-symmetric half-grid basis on taus <= 0: 4x smaller table & 4x fewer MACs via even/odd butterfly.
        f_angles_neg0 = (2.0 * math.pi / float(nfft)) * (ks * taus[:self.fine_half + 1].reshape(1, -1))
        fwc_neg0 = band_win * torch.cos(f_angles_neg0)
        fws_neg = band_win * torch.sin(f_angles_neg0[:, :-1])
        self.register_buffer('fine_cs_half', torch.cat([fwc_neg0, fws_neg], dim=1))
        self.register_buffer('flip_fine_half', torch.arange(self.fine_half - 1, -1, -1, dtype=torch.int64))
        self.register_buffer('fine_taus', taus)
        self.register_buffer('fine_axis_f', torch.arange(self.num_fine, dtype=torch.float32).reshape(1, -1))
        self.register_buffer('fine_hop_phase', (2.0 * math.pi * float(self.hop_length) / float(nfft)) * ks.reshape(1, -1))
        self.register_buffer('frame_idx', torch.arange(self.sub_hops, dtype=torch.int32))
        self.step_p = step_p
        self.grid_delay_0 = float(grid_delays[0])

    def _fine_envelope(self, vec2):
        cs = torch.matmul(vec2, self.fine_cs_half)
        c_neg, c_zero, s_neg = cs.split([self.fine_half, 1, self.fine_half], dim=1)
        base_sq = c_neg.square().sum(dim=0, keepdim=True) + s_neg.square().sum(dim=0, keepdim=True)
        c0, c1 = c_neg.split(1, dim=0)
        s0, s1 = s_neg.split(1, dim=0)
        cross_2 = 2.0 * (c0 * s1 - c1 * s0)
        sq_neg = base_sq - cross_2
        sq_zero = c_zero.square().sum(dim=0, keepdim=True)
        sq_pos = (base_sq + cross_2).index_select(-1, self.flip_fine_half)
        return torch.sqrt(
            torch.clamp(torch.cat([sq_neg, sq_zero, sq_pos], dim=-1), min=0.0) + (self.phat_eps * self.phat_eps)
        )

    def _peak_stats_3(self, z3, valid_grid_inst):
        raw_sq = z3.square().sum(dim=1)
        env = torch.sqrt(raw_sq + (self.phat_eps * self.phat_eps))
        valid_hist = (raw_sq[1:] > 1e-9).to(z3.dtype)
        valid_3 = torch.cat([valid_grid_inst, valid_hist], dim=0)
        valid_cnt = torch.clamp(valid_3.sum(dim=-1, keepdim=True), min=16.0)

        surf = F.avg_pool1d(env.unsqueeze(1), 3, stride=1, padding=1, count_include_pad=False).squeeze(1) * valid_3
        raw_val, raw_idx = surf.max(dim=-1, keepdim=True)
        g_f = self.grid_axis_f if self._use_float_grid_axis else self.grid_axis.float()
        r_f = raw_idx.float()
        # Exclude the coarse sinc mainlobe ONLY when valid_cnt < 112 (post-silence onset with <= 7 valid lags),
        # preserving steady-state background floor against double-talk false jumps.
        in_main = (g_f >= r_f - 16.0) & (g_f <= r_f + 20.0)
        bg_valid = valid_3 * (~in_main).to(z3.dtype)
        bg_cnt = bg_valid.sum(dim=-1, keepdim=True)
        short_hist = (valid_cnt < 112.0) & (bg_cnt >= 16.0)
        floor = torch.where(
            short_hist,
            (surf * bg_valid).sum(dim=-1, keepdim=True) / torch.clamp(bg_cnt, min=16.0),
            surf.sum(dim=-1, keepdim=True) / valid_cnt,
        )

        pad_s = F.pad(surf, (1, 1), value=0.0)
        is_loc = (surf >= pad_s[:, :-2]) & (surf >= pad_s[:, 2:])
        early = (
            is_loc
            & (g_f < r_f)
            & (g_f >= r_f - 28.0)
            & (surf >= raw_val * 0.64)
            & (surf > floor * 3.35 + self.conf_bias)
        )
        if self._use_float_grid_axis:
            cand_idx = torch.where(early, g_f, float(self.total_grid)).amin(dim=-1, keepdim=True).to(torch.int64)
        else:
            cand_idx = torch.where(early, self.grid_axis, self.total_grid).amin(dim=-1, keepdim=True)
        peak_idx = torch.where(early.any(dim=-1, keepdim=True), cand_idx, raw_idx)
        peak_val = surf.gather(-1, peak_idx)

        diff_g = g_f - peak_idx.float()
        outside_rir = (diff_g < -24.0) | (diff_g > 56.0)
        second_val = torch.where(outside_rir, surf, 0.0).amax(dim=-1, keepdim=True)

        th4 = self.thresh_pair.index_select(0, (valid_cnt.squeeze(-1) < 256.0).to(torch.int64))
        c_fl, r_fl, c_sec, r_sec = th4.split(1, dim=-1)
        has_min_grid = valid_cnt >= 32.0

        coarse = has_min_grid & (peak_val > floor * c_fl + self.conf_bias) & (peak_val > second_val * c_sec + self.conf_bias)
        refined = has_min_grid & (peak_val > floor * r_fl + self.conf_bias) & (peak_val > second_val * r_sec + self.conf_bias)
        return (
            surf, peak_idx.squeeze(-1), peak_val.squeeze(-1),
            second_val.squeeze(-1), coarse.squeeze(-1), refined.squeeze(-1), floor.squeeze(-1),
        )

    def forward(self, stft_pair_4d, peaks_2, far_hist_rms,
                far_phat_cache, prev_pow_cache, z_slow, z_fast, fine_ema, delay_state,
                prev_pending_i64=None):
        T = self.sub_hops
        Bc = self.coarse_bands
        scales = (LEVEL_TARGET / peaks_2).reshape(2, 1, 1, 1)
        band = stft_pair_4d[:, :, self.lo:self.hi, :] * scales
        power = band.square().sum(dim=1, keepdim=True)

        rms_pair = torch.sqrt(power.mean(dim=2)) * peaks_2.reshape(2, 1, 1)
        mic_f_rms, far_f_rms = rms_pair.split(1, dim=0)
        eff_far_rms = torch.maximum(far_hist_rms, 0.35 * far_f_rms.amax())
        far_any_active = eff_far_rms > self.rms_floor
        frame_act = (
            far_any_active
            & (mic_f_rms > self.mic_rms_floor)
            & (mic_f_rms > far_hist_rms * self.mic_rms_ratio)
        ).to(stft_pair_4d.dtype)
        act_count = frame_act.sum()
        active = act_count >= self.min_active_frames

        pow_with_prev = torch.cat([prev_pow_cache, power], dim=-1)
        next_prev_pow = pow_with_prev[:, :, :, -1:]
        prev_pow = pow_with_prev[:, :, :, :-1]
        flux = torch.clamp(power - prev_pow, min=0.0) * torch.rsqrt(power + prev_pow + self.phat_eps)
        bin_mean = power.mean(dim=-1, keepdim=True)
        phat_gain = (
            torch.sqrt(power)
            * torch.rsqrt(power + self.phat_eps)
            * torch.rsqrt(power + 0.05 * bin_mean + self.phat_eps)
            * (1.0 + 0.45 * flux)
        )
        normed = band * phat_gain

        mic_norm, far_norm = normed.split(1, dim=0)
        far_act_cur = (far_f_rms > self.rms_floor * 0.5).to(stft_pair_4d.dtype)
        far_norm = far_norm * far_act_cur.unsqueeze(1)
        far_phat_ext = torch.cat([far_phat_cache, far_norm], dim=-1)
        next_far_phat = far_phat_ext[:, :, :, T:]

        far_act_hist = (far_phat_ext.squeeze(0).square().sum(dim=(0, 1)) > POWER_EPS).to(stft_pair_4d.dtype)
        ovlp_rev = F.conv1d(far_act_hist.reshape(1, 1, -1), frame_act.reshape(1, 1, T)).reshape(self.num_lags)
        ovlp_lags = ovlp_rev.index_select(0, self.flip_lag_idx)
        valid_lag_mask = (
            ovlp_lags >= torch.minimum(act_count.clamp(max=self.ovlp_floor), 0.55 * act_count)
        ).to(stft_pair_4d.dtype)
        valid_grid_inst = valid_lag_mask.reshape(1, self.num_lags, 1).expand(1, self.num_lags, self.sub_grid).reshape(1, self.total_grid)

        frame_w = frame_act * (1.0 / torch.clamp(act_count, min=1.0))
        mw = mic_norm[:, :, :Bc, :].squeeze(0) * frame_w
        mr, mi = mw.split(1, dim=0)
        filt = torch.stack([mw, torch.cat([mi, -mr], dim=0)], dim=2).permute(1, 2, 0, 3).reshape(2 * Bc, 2, T)
        far_inter = far_phat_ext[:, :, :Bc, :].squeeze(0).transpose(0, 1).reshape(1, 2 * Bc, -1)
        if self._coarse_sym:
            cc_ri = F.conv1d(far_inter, filt, groups=Bc).reshape(Bc, 2, self.num_lags)
            cc_r, cc_i = cc_ri.split(1, dim=1)
            ab = torch.matmul(self.coarse_cs_half, torch.cat([cc_r.squeeze(1), cc_i.squeeze(1)], dim=1))
            c_part, s_part = ab.split(self.half_g, dim=0)
            cr, ci = c_part.split(self.num_lags, dim=1)
            sr, si = s_part.split(self.num_lags, dim=1)
            raw_z = torch.cat([
                cr + si,
                (cr - si).index_select(0, self.flip_half_g),
                ci - sr,
                (ci + sr).index_select(0, self.flip_half_g),
            ], dim=0)
        else:
            cc_inter = F.conv1d(far_inter, filt, groups=Bc).squeeze(0)
            raw_z = torch.matmul(self.analytic_basis, cc_inter)
        raw_z_valid = raw_z.index_select(-1, self.flip_lag_idx) * valid_lag_mask.reshape(1, self.num_lags)
        z_inst = raw_z_valid.view(2, self.sub_grid, self.num_lags).transpose(1, 2).reshape(2, self.total_grid)

        has_hist_z = z_slow.abs().amax() > 1e-6
        next_z_fast = torch.where(
            active,
            torch.where(has_hist_z, self.cc_fast_a * z_fast + (1.0 - self.cc_fast_a) * z_inst, z_inst),
            z_fast,
        )
        next_z_slow = torch.where(
            active,
            torch.where(has_hist_z, self.cc_slow_a * z_slow + (1.0 - self.cc_slow_a) * z_inst, z_inst),
            z_slow,
        )

        surf3, pk3, val3, sec3, coarse3, ref3, fl3 = self._peak_stats_3(
            torch.stack([z_inst, next_z_fast, next_z_slow], dim=0),
            valid_grid_inst,
        )

        prev_int_lag = delay_state[0]
        prev_subhop = delay_state[1]
        locked = delay_state[2] > 0.5
        prev_dom = delay_state[3].to(torch.int64)
        prev_act_frames = delay_state[4]
        prev_total = prev_int_lag * float(self.hop_length) + prev_subhop

        cand_delays_3 = self.grid_delays.index_select(0, pk3)
        cand_lags_3 = torch.clamp(torch.round(cand_delays_3 * (1.0 / float(self.hop_length))).to(torch.int64), 0, self.num_lags - 1)

        prev_g = torch.clamp(torch.round((prev_total - self.grid_delay_0) * (1.0 / self.step_p)).to(torch.int64), 0, self.total_grid - 1)
        prev_lo = torch.clamp(prev_g - 2, 0, self.total_grid - 1)
        prev_win_idx = torch.clamp(prev_lo + self.prev_win_offs, 0, self.total_grid - 1)
        prev_on3 = surf3.index_select(-1, prev_win_idx).amax(dim=-1)

        prev_ovlp = ovlp_lags.gather(0, torch.clamp(prev_dom, 0, self.num_lags - 1).reshape(1)).reshape(())
        cand_ovlp_if = ovlp_lags.index_select(0, cand_lags_3[:2])
        prev_far_tested = prev_ovlp >= torch.minimum(act_count.clamp(max=self.ovlp_floor), 0.60 * act_count)
        far_cur_cnt = far_act_cur.sum()

        dist_samp_if = (cand_delays_3[:2] - prev_total).abs()
        old_path_gone_if = (prev_ovlp >= self.j_min_pair) & (prev_on3[:2] < (self.gone_mult_pair * fl3[:2] + self.conf_bias))
        cand_ovlp_ok_if = cand_ovlp_if >= self.j_min_pair
        jump_0_ok = (
            (act_count >= self.j0_min) & (far_cur_cnt >= self.j1_min) & cand_ovlp_ok_if[0]
            & old_path_gone_if[0] & ref3[0]
            & (val3[0] > 6.80 * fl3[0] + self.conf_bias)
            & (val3[0] > 1.75 * sec3[0] + self.conf_bias)
            & (val3[0] > 2.60 * prev_on3[0] + self.conf_bias)
        )
        jump_1_ok = (
            prev_far_tested & old_path_gone_if[1] & cand_ovlp_ok_if[1]
            & (
                (ref3[1] & (val3[1] > 1.75 * prev_on3[1] + self.conf_bias) & (val3[1] > 4.40 * fl3[1] + self.conf_bias))
                | (
                    coarse3[1]
                    & (val3[1] > 1.44 * sec3[1] + self.conf_bias)
                    & (val3[1] > 4.95 * fl3[1] + self.conf_bias)
                    & (val3[1] > 2.55 * prev_on3[1] + self.conf_bias)
                )
            )
        )
        raw_jump_if = (active & locked) & (dist_samp_if >= float(2 * self.hop_length)) & torch.stack([jump_0_ok, jump_1_ok])
        raw_jump = raw_jump_if.any()
        jump_idx = torch.where(raw_jump_if[0], 0, 1)
        jump_delay_est = cand_delays_3[jump_idx]
        jump_lag = cand_lags_3[jump_idx]

        init_ok_if = ref3[:2] | (
            coarse3[:2] & (val3[:2] > 3.95 * fl3[:2] + self.conf_bias) & (val3[:2] > 1.25 * sec3[:2] + self.conf_bias)
        )
        init_cand_any = active & (~locked) & (init_ok_if.any() | (has_hist_z & ref3[2]))
        init_choice = torch.where(init_ok_if[0], 0, torch.where(init_ok_if[1], 1, 2))
        init_lag = cand_lags_3[init_choice]
        init_delay_est = cand_delays_3[init_choice]

        slow_diff_signed = cand_lags_3[2] - prev_dom
        slow_hop_diff = slow_diff_signed.abs()
        causal_pullback = (slow_diff_signed < 0) & (slow_hop_diff <= 3) & (
            (val3[2] >= 0.72 * prev_on3[2]) & (val3[2] > 4.0 * fl3[2] + self.conf_bias)
        )
        later_adjust = (slow_diff_signed > 0) & (slow_hop_diff <= TDE_REFINED_RADIUS) & (
            val3[2] > 1.35 * prev_on3[2] + self.conf_bias
        )
        steady_update = (
            active & locked & (~raw_jump) & (slow_hop_diff >= 1)
            & ref3[2] & (causal_pullback | later_adjust)
        )

        probe_dom = torch.where(
            raw_jump, jump_lag,
            torch.where(init_cand_any, init_lag, torch.where(steady_update, cand_lags_3[2], prev_dom)),
        )
        if self.target_lag != 0:
            probe_dom = torch.clamp(probe_dom + self.target_lag, 0, self.num_lags - 1)

        dom_ovlp = ovlp_lags.gather(0, probe_dom.reshape(1)).reshape(())
        far_idx = torch.clamp(self.frame_idx + (self.num_lags - 1) - probe_dom.to(torch.int32), 0, far_phat_ext.shape[-1] - 1)
        f_aln = torch.index_select(far_phat_ext.squeeze(0), -1, far_idx)
        m_b = mic_norm.squeeze(0) * frame_w
        m0, m1 = m_b.split(1, dim=0)
        fa0, fa1 = f_aln.split(1, dim=0)
        gr = (m0 * fa0 + m1 * fa1).squeeze(0).sum(dim=-1)
        gi = (m1 * fa0 - m0 * fa1).squeeze(0).sum(dim=-1)
        g_norm = torch.stack([gr, gi], dim=0) * torch.rsqrt(gr * gr + gi * gi + self.phat_eps)

        inst_f_cc = self._fine_envelope(g_norm)
        inst_f_val, inst_f_idx = inst_f_cc.max(dim=-1)
        inst_f_rms = torch.sqrt(inst_f_cc.square().mean() + POWER_EPS)
        inst_f_sec = torch.where((self.fine_axis_f - inst_f_idx.float().unsqueeze(-1)).abs() > self.fine_excl, inst_f_cc, 0.0).amax()
        inst_f_val = inst_f_val.reshape(())
        broadband_lock_ok = inst_f_val > 2.32 * inst_f_rms
        broadband_jump_ok = (inst_f_val > 2.75 * inst_f_rms) & (inst_f_val > 1.26 * inst_f_sec)
        narrowband_lock_ok = has_hist_z & ref3[1] & ref3[2] & (cand_lags_3[1] == cand_lags_3[2])

        raw_jump_detected = raw_jump & broadband_jump_ok
        if self.switch_confirm and prev_pending_i64 is not None:
            cand1 = probe_dom + 1
            matched = (prev_pending_i64 > 0) & ((cand1 - prev_pending_i64).abs() <= self.switch_confirm_match)
            refine = (probe_dom - prev_dom).abs() <= self.switch_confirm_small
            fresh = prev_act_frames < self.switch_confirm_established
            jump_detected = raw_jump_detected & (matched | refine | fresh)
            next_pending_i64 = torch.where(raw_jump_detected, cand1, self.zero_i64)
        else:
            jump_detected = raw_jump_detected
            next_pending_i64 = prev_pending_i64
        initial_lock = init_cand_any & ((broadband_lock_ok & (dom_ovlp >= 3.0)) | narrowband_lock_ok)

        new_dom = torch.where(jump_detected | initial_lock | steady_update, probe_dom, prev_dom)
        new_locked = locked | initial_lock | jump_detected
        reset_fine = jump_detected | initial_lock
        reset_z = reset_fine | (steady_update & (slow_hop_diff > 2))
        next_z_fast = torch.where(reset_z, z_inst, next_z_fast)
        next_z_slow = torch.where(reset_fine, z_inst, next_z_slow)

        dom_changed = (new_dom != prev_dom) | (~locked & new_locked)
        inst_fine_clean = active & (dom_ovlp >= 3.0) & (inst_f_val > 2.22 * inst_f_rms)

        next_fine_ema = torch.where(
            (reset_fine | dom_changed) & active, g_norm,
            torch.where(inst_fine_clean, self.fine_a * fine_ema + (1.0 - self.fine_a) * g_norm, fine_ema),
        )
        next_act_frames = torch.where(
            reset_fine, act_count, prev_act_frames + torch.where(inst_fine_clean, act_count, 0.0)
        )

        ema_unit = next_fine_ema * torch.rsqrt(next_fine_ema.square().sum(dim=0, keepdim=True) + self.phat_eps)
        fine_cc = self._fine_envelope(ema_unit)

        f_val, f_idx = fine_cc.max(dim=-1)
        f_pad = F.pad(fine_cc, (1, 1), value=0.0)
        fl, fr = f_pad[:, :-2], f_pad[:, 2:]
        floc = (fine_cc >= fl) & (fine_cc >= fr)
        f_idx_f = f_idx.float().unsqueeze(-1)
        fearly = (
            floc & (self.fine_axis_f < f_idx_f)
            & (self.fine_axis_f >= f_idx_f - float(self.fine_excl))
            & (fine_cc >= f_val.unsqueeze(-1) * 0.80)
        )
        e_idx = torch.where(fearly, self.fine_axis_f, float(self.num_fine)).amin(dim=-1).to(torch.int64)
        f_idx = torch.where(fearly.any(dim=-1), e_idx, f_idx)
        f_idx_2d = f_idx.unsqueeze(-1)
        f_val = fine_cc.gather(-1, f_idx_2d).squeeze(-1)
        f_dist = (self.fine_axis_f - f_idx.float().unsqueeze(-1)).abs()
        f_sec = torch.where(f_dist > self.fine_excl, fine_cc, 0.0).amax(dim=-1)

        ym1 = fl.gather(-1, f_idx_2d).squeeze(-1)
        yp1 = fr.gather(-1, f_idx_2d).squeeze(-1)
        denom = ym1 - 2.0 * f_val + yp1
        frac = torch.where(
            (f_idx > 0) & (f_idx < self.num_fine - 1) & (denom < -POWER_EPS),
            0.5 * (ym1 - yp1) / torch.clamp(denom, max=-POWER_EPS),
            0.0,
        )
        tau_sub = (self.fine_taus.gather(0, f_idx) + torch.clamp(frac, -0.5, 0.5) * self.fine_step).reshape(())
        fine_rms = torch.sqrt(fine_cc.square().mean() + POWER_EPS)
        f_val_s, f_sec_s = f_val.reshape(()), f_sec.reshape(())
        fine_ok = new_locked & (next_act_frames >= 3.0) & (f_val_s > 2.15 * fine_rms) & (f_val_s > 1.16 * f_sec_s)

        hop_f = float(self.hop_length)
        inv_hop_f = 1.0 / hop_f
        max_total = float((self.num_lags - 1) * self.hop_length)
        new_dom_hop = new_dom.float() * hop_f
        fallback_est = torch.where(
            jump_detected, jump_delay_est,
            torch.where(initial_lock, init_delay_est, torch.where(steady_update, cand_delays_3[2], new_dom_hop)),
        )
        total_cand = torch.clamp(torch.where(fine_ok, new_dom_hop + tau_sub, fallback_est), min=0.0, max=max_total)

        cand_diff = total_cand - prev_total
        cand_abs = cand_diff.abs()
        # Allow high-confidence Stage-B snap when initial_lock fell back to coarse grid during onset DT (e.g. rtaec 27-samp snap):
        fine_snap_ok = (
            inst_fine_clean & fine_ok & (cand_abs > 14.0) & (cand_abs <= 72.0)
            & (f_val_s > 2.65 * fine_rms) & (f_val_s > 1.32 * f_sec_s)
        )
        steady_fine_ok = (inst_fine_clean & fine_ok & (cand_abs > 0.10) & (cand_abs <= 14.0)) | fine_snap_ok
        snap_or_reset = reset_fine | dom_changed | fine_snap_ok
        upd_delay = snap_or_reset | steady_fine_ok
        smooth_cand = torch.where(
            snap_or_reset,
            total_cand,
            prev_total + torch.clamp(0.50 * cand_diff, min=-3.5, max=3.5),
        )
        cur_total = torch.where(~new_locked, 0.0, torch.where(upd_delay, smooth_cand, prev_total))
        cur_int_f = torch.clamp(torch.floor(cur_total * inv_hop_f), 0.0, float(self.num_lags - 1))
        cur_sub_f = cur_total - cur_int_f * hop_f

        # Re-center new_dom with hysteresis whenever Stage-B tau_sub drifts past 0.65 * hop_length
        # so fine_taus [-136, +136] never saturates against its boundary (e.g. sdaec ~260 samples).
        dom_offset = cur_total - new_dom_hop
        recenter_dom = new_locked & (dom_offset.abs() > 0.65 * hop_f)
        target_dom = torch.clamp(torch.round(cur_total * inv_hop_f).to(torch.int64), 0, self.num_lags - 1)
        next_dom = torch.where(recenter_dom, target_dom, new_dom)
        d_dom = (next_dom - new_dom).to(torch.float32)
        rot_ang = self.fine_hop_phase * d_dom
        rc, rs = torch.cos(rot_ang), torch.sin(rot_ang)
        fe_r, fe_i = next_fine_ema.split(1, dim=0)
        rot_fine_ema = torch.cat([fe_r * rc + fe_i * rs, fe_i * rc - fe_r * rs], dim=0)
        next_fine_ema = torch.where(recenter_dom, rot_fine_ema, next_fine_ema)

        int_lag = cur_int_f.to(torch.int32)
        subhop_shift = cur_sub_f
        delta_tau = cur_total - prev_total
        re_jump = locked & (jump_detected | (delta_tau.abs() > float(4 * self.hop_length)))
        hard_jump = re_jump | ((~locked & new_locked) & (cur_total >= 4.0))

        next_delay_state = torch.stack([
            cur_int_f, cur_sub_f, new_locked.to(torch.float32),
            next_dom.to(torch.float32), torch.clamp(next_act_frames, max=1000.0),
        ])
        if self.switch_confirm and prev_pending_i64 is not None:
            return (
                int_lag, subhop_shift, delta_tau, hard_jump, re_jump,
                next_far_phat, next_prev_pow, next_z_slow, next_z_fast, next_fine_ema,
                next_delay_state, next_pending_i64,
            )
        return (
            int_lag, subhop_shift, delta_tau, hard_jump, re_jump,
            next_far_phat, next_prev_pow, next_z_slow, next_z_fast, next_fine_ema, next_delay_state,
        )



class StreamingLinearSolver(nn.Module):
    """
    Causal stateful two-path (foreground/background) Kalman-regularized IRLS-RLS-CG canceller with:
      - Dual-hypothesis phase-rotated vs. unrotated state selection (distinguishing static room TDE
        coordinate refinement from physical SRO clock drift / speaker motion),
      - Bidirectional complex inner-product projection gain-step rescaling (`down_gain` & coherent `up_gain`),
      - Foreground/background (`w_fg`/`w_bg`) SpeexDSP/AEC3-style safeguarding & backtracking,
      - ERLE-grounded smooth double-talk weighting.
    """

    def __init__(self, chunk_hops=STREAM_CHUNK_HOPS, num_taps=NUM_TAPS, num_pre_taps=NUM_PRE_TAPS,
                 cg_schedule=STREAM_CG_SCHEDULE, nonlinear_basis=NONLINEAR_BASIS,
                 adaptive_reverb_decay=ADAPTIVE_REVERB_DECAY, reverb_decay=REVERB_DECAY, reverb_gain=REVERB_GAIN):
        super().__init__()
        self.chunk_hops = int(chunk_hops)
        self.num_taps = int(num_taps)
        self.num_pre_taps = int(num_pre_taps)
        self.nonlinear_basis = bool(nonlinear_basis)
        self.num_channels = 2 if self.nonlinear_basis else 1
        self.w = self.num_taps * self.num_channels
        base_cg = tuple(cg_schedule)
        if self.chunk_hops > 24 and base_cg == STREAM_CG_SCHEDULE:
            self.cg_schedule = (max(base_cg[0], 6), max(base_cg[1], 5))
        else:
            self.cg_schedule = base_cg
        self.min_far_frames = float(min(2, self.chunk_hops))
        self.path_act_floor = float(min(6, max(2, self.chunk_hops // 3)))
        self.freq_bins = NFFT // 2 + 1
        self.ridge_scale = max(ROBUST_EPS, float(2.0 ** -10))  # >= ulp(1.0) in IEEE-754 float16 (-60 dB bias)
        self.robust_c_sq = ROBUST_C * ROBUST_C
        self.band_smooth = IRLS_BAND_SMOOTH
        self.adaptive_reverb_decay = bool(adaptive_reverb_decay)
        self.gamma_clean_val = float(math.exp(-self.chunk_hops / 200.0))
        self.register_buffer(
            'bin_cyc_scale',
            (1.0 / float(NFFT)) * torch.arange(self.freq_bins, dtype=torch.float32).reshape(self.freq_bins, 1),
        )

        dist = torch.clamp(torch.arange(self.num_taps, dtype=torch.float32) - float(self.num_pre_taps + 2), min=0.0)
        tap_ridge = (self.ridge_scale * torch.exp(0.16 * dist)).repeat(self.num_channels)
        self.register_buffer(
            'ridge_eye',
            torch.cat([torch.diag(tap_ridge), torch.zeros(self.w, self.w)], dim=0).unsqueeze(0),
        )
        self.register_buffer('ridge_vec', tap_ridge.reshape(1, self.w, 1))
        early_pen = torch.empty(self.num_taps, dtype=torch.float32)
        for k in range(self.num_taps):
            if k == 0:
                early_pen[k] = 0.35
            elif k <= self.num_pre_taps + 2:
                early_pen[k] = 0.016 + 0.008 * abs(k - self.num_pre_taps)
            else:
                early_pen[k] = 0.080 * math.exp(0.25 * (k - (self.num_pre_taps + 3)))
        early_pen = early_pen.repeat(self.num_channels)
        self.register_buffer(
            'cold_eye',
            torch.cat([torch.diag(early_pen), torch.zeros(self.w, self.w)], dim=0).unsqueeze(0),
        )
        self.register_buffer('cold_vec', early_pen.reshape(1, self.w, 1))
        self.register_buffer('diag_idx_64', torch.arange(0, self.w * self.w, self.w + 1, dtype=torch.int64))
        self.register_buffer('tap_axis', torch.arange(self.num_taps, dtype=torch.int64))
        self.register_buffer('herm_sign', torch.tensor([1.0, -1.0], dtype=torch.float32).reshape(1, 2, 1, 1))
        self.register_buffer('zero_scalar', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('one_scalar', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('zero_rz', torch.zeros(1, 1, 1, dtype=torch.float32))
        self.register_buffer('complex_twist', torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32))
        self.register_buffer(
            'rhs_mix_4x2',
            torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float32),
        )
        self.register_buffer('synth_mix', torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, -1.0, 1.0, 0.0]], dtype=torch.float32))
        self.register_buffer('fixed_decay', torch.full((1, 1, 1), reverb_decay, dtype=torch.float32))
        self.register_buffer('fixed_tail_resp', torch.full((1, 1, self.freq_bins, 1), reverb_gain, dtype=torch.float32))

        self.fit_start = min(self.num_pre_taps + REVERB_FIT_OFFSET, self.num_taps - 2)
        fit_axis = torch.arange(self.num_taps - self.fit_start, dtype=torch.float32)
        fit_axis = fit_axis - fit_axis.mean()
        decay_fit_full = torch.zeros(self.num_taps, 1, dtype=torch.float32)
        decay_fit_full[self.fit_start:, 0] = fit_axis / fit_axis.square().sum()
        self.register_buffer('decay_fit', decay_fit_full)

    def build_taps(self, far_aligned_spec):
        if self.nonlinear_basis:
            real, imag = far_aligned_spec.split(1, dim=1)
            mag = torch.sqrt(real * real + imag * imag + POWER_EPS * POWER_EPS)
            far_aligned_spec = torch.cat([real, real * mag, imag, imag * mag], dim=1)
        T = self.chunk_hops
        x4 = far_aligned_spec.squeeze(0).transpose(0, 1).unsqueeze(2)
        taps = torch.cat(
            [x4[:, :, :, (self.num_taps - 1 - k):(self.num_taps - 1 - k + T)] for k in range(self.num_taps)],
            dim=2,
        )
        return taps.reshape(self.freq_bins, 2 * self.w, T)

    def _gram_and_cross(self, stacked_taps, mic, weight):
        weighted = stacked_taps * weight
        gram = torch.matmul(weighted, stacked_taps.transpose(-1, -2))
        cross = torch.matmul(weighted, mic.transpose(-1, -2))
        top, bottom = gram.split(self.w, dim=1)
        rr, ri = top.split(self.w, dim=-1)
        ir, ii = bottom.split(self.w, dim=-1)
        cr, ci = cross.split(self.w, dim=1)
        rhs = torch.matmul(torch.cat([cr, ci], dim=-1), self.rhs_mix_4x2)
        return torch.cat([rr + ii, ir - ri], dim=1), rhs

    def _normalize_system(self, raw_stacked, raw_rhs, r_eye, r_vec, floor_ratio=BIN_FLOOR_RATIO):
        diag = torch.index_select(
            raw_stacked.reshape(self.freq_bins, 2 * self.w * self.w), -1, self.diag_idx_64
        ).reshape(self.freq_bins, self.w, 1)
        bin_power = diag.mean(dim=1, keepdim=True)
        inv = torch.reciprocal(bin_power + bin_power.mean() * floor_ratio + POWER_EPS)
        stacked = raw_stacked * inv + r_eye
        rhs = raw_rhs * inv
        precond = torch.clamp(torch.reciprocal(diag * inv + r_vec), max=256.0)
        return stacked, rhs, precond

    def _cg(self, stacked, rhs, precond, sol, iters):
        def apply(d):
            up, lo = torch.matmul(stacked, d).split(self.w, dim=1)
            return up + torch.matmul(lo, self.complex_twist)

        res0 = rhs - apply(sol)
        r_peak = torch.clamp(res0.abs().amax(dim=(1, 2), keepdim=True), min=CG_EPS)
        r_gain = torch.clamp(1.0 / r_peak, min=1.0 / 256.0, max=256.0)
        res = res0 * r_gain
        z = res * precond
        d = z
        rz = (res * z).sum(dim=(1, 2), keepdim=True)
        u = None
        for it in range(iters):
            curve = apply(d)
            raw_curv = (d * curve).sum(dim=(1, 2), keepdim=True)
            min_curv = torch.clamp((d * d).sum(dim=(1, 2), keepdim=True) * 2.5e-3, min=CG_EPS)
            ok = raw_curv > min_curv
            step = torch.where(ok, rz / torch.maximum(raw_curv, min_curv), self.zero_rz)
            sd = step * d
            u = torch.clamp(sd if u is None else (u + sd), min=-256.0, max=256.0)
            if it == iters - 1:
                break
            res = res - step * curve
            z = res * precond
            rz_next = (res * z).sum(dim=(1, 2), keepdim=True)
            beta = torch.where(ok, rz_next / torch.clamp(rz, min=CG_EPS), self.zero_rz)
            d = z + beta * d
            rz = rz_next
        return torch.clamp(sol + u / r_gain, min=-FILTER_LIMIT, max=FILTER_LIMIT)

    def _synth(self, filt, stacked_taps):
        m1, m2 = torch.matmul(filt, self.synth_mix).split(2, dim=-1)
        op = torch.cat([m1, m2], dim=1).transpose(-1, -2)
        return torch.matmul(op, stacked_taps)

    def _synth_pair(self, f1, f2, stacked_taps):
        m1a, m2a = torch.matmul(f1, self.synth_mix).split(2, dim=-1)
        m1b, m2b = torch.matmul(f2, self.synth_mix).split(2, dim=-1)
        op_a = torch.cat([m1a, m2a], dim=1).transpose(-1, -2)
        op_b = torch.cat([m1b, m2b], dim=1).transpose(-1, -2)
        return torch.matmul(torch.cat([op_a, op_b], dim=1), stacked_taps).split(2, dim=1)

    def _smoothed_res_power_16(self, residual):
        power_16 = (residual.square().sum(dim=1, keepdim=True) * 16.0).reshape(1, 1, self.freq_bins, self.chunk_hops)
        sm = F.avg_pool2d(
            power_16, (2 * self.band_smooth + 1, 1), stride=1,
            padding=(self.band_smooth, 0), count_include_pad=False,
        ).reshape(self.freq_bins, 1, self.chunk_hops)
        return torch.clamp(sm, max=8192.0)

    def _reverb_params(self, filt):
        taps = filt[:, :self.num_taps] if self.nonlinear_basis else filt
        tap_pow = taps.square().sum(dim=-1)
        mean_tap = tap_pow.mean(dim=0, keepdim=True)
        slope = torch.matmul(torch.log(torch.clamp(mean_tap, min=POWER_EPS)), self.decay_fit)
        decay = torch.clamp(torch.exp(slope), REVERB_DECAY_MIN, REVERB_DECAY_MAX).unsqueeze(0)
        direct_pow = torch.clamp(tap_pow[:, :min(6, self.num_taps)].sum(dim=1, keepdim=True), min=POWER_EPS)
        tail_pow = tap_pow[:, max(0, self.num_taps - 3):].mean(dim=1, keepdim=True) * 5.2
        avg_ratio = torch.clamp(tail_pow.sum() / direct_pow.sum(), 0.02, 0.44)
        bin_ratio = torch.clamp(torch.maximum(tail_pow / direct_pow, avg_ratio), 0.02, 0.46).unsqueeze(0).unsqueeze(0)
        tail_resp = F.avg_pool2d(bin_ratio, (5, 1), stride=1, padding=(2, 0), count_include_pad=False)
        return decay, tail_resp

    def forward(self, mix_norm, far_aligned_norm, near_raw_hop_pow, env_peak, hard_jump, delta_tau, scale_ratio_sq,
                w_bg_state, w_fg_state, r_state, p_state, irls_state, eff_s, conv_s, shift_enable=True):
        T = self.chunk_hops
        mic = mix_norm.squeeze(0).transpose(0, 1)
        stacked_taps = self.build_taps(far_aligned_norm)
        aligned_far_out = far_aligned_norm[:, :, :, self.num_taps - 1:]

        far_pow_frame = aligned_far_out.square().sum(dim=1, keepdim=True).mean(dim=2, keepdim=False)
        phys_env_scale = torch.clamp(env_peak.reshape(1, 1, 1) * 320.0, max=64.0)
        phys_far_ok = (far_pow_frame * (phys_env_scale * phys_env_scale)) > 1e-3
        not_eof_zero = (near_raw_hop_pow > 0.0).reshape(1, 1, T)
        far_frame_active = (
            (far_pow_frame > (POWER_EPS * 0.15)) & phys_far_ok & not_eof_zero
        ).to(mix_norm.dtype)
        act_frames = far_frame_active.sum()
        inv_act = 1.0 / torch.clamp(act_frames, min=1.0)
        far_active = act_frames >= self.min_far_frames

        keep = (~hard_jump).to(mix_norm.dtype)
        keep_scale_sq = keep * scale_ratio_sq
        eff_prev = eff_s * keep
        conv_prev = conv_s * keep

        if shift_enable:
            active_shift = (~hard_jump) & (delta_tau.abs() > 0.0)
            eff_dtau = torch.where(active_shift, delta_tau.reshape(()), self.zero_scalar)
            d_hops_f = torch.round(eff_dtau * (1.0 / float(HOP_LENGTH)))
            d_hops = d_hops_f.to(torch.int64)
            rem_tau = eff_dtau - d_hops_f * float(HOP_LENGTH)
            soft_drift = (~hard_jump) & (delta_tau.abs() > 24.0)

            src_idx = self.tap_axis + d_hops
            valid_1d = ((src_idx >= 0) & (src_idx < self.num_taps)).to(mix_norm.dtype)
            clamped_idx = torch.clamp(src_idx, 0, self.num_taps - 1)
            if self.nonlinear_basis:
                clamped_idx = torch.cat([clamped_idx, clamped_idx + self.num_taps], dim=0)
                valid_1d = valid_1d.repeat(2)
            v_col = valid_1d.reshape(1, self.w, 1)

            wfp_sh = torch.cat([w_bg_state, w_fg_state, p_state], dim=-1).index_select(1, clamped_idx)
            scales6 = torch.stack([keep, keep, keep, keep, keep_scale_sq, keep_scale_sq]).reshape(1, 1, 6) * v_col
            w_unrot, w_fg_unrot, p_unrot = (wfp_sh * scales6).split(2, dim=-1)
        else:
            rem_tau = self.zero_scalar
            soft_drift = hard_jump
            w_unrot = w_bg_state * keep
            w_fg_unrot = w_fg_state * keep
            p_unrot = p_state * keep_scale_sq
            clamped_idx = None
            valid_1d = None

        fa_col = far_frame_active.reshape(T, 1)
        cyc = self.bin_cyc_scale * rem_tau
        theta = (2.0 * math.pi) * (cyc - torch.round(cyc))
        c_rot = torch.cos(theta).unsqueeze(-1)
        s_rot = torch.sin(theta).unsqueeze(-1)
        wfp_u = torch.cat([w_unrot, w_fg_unrot, p_unrot], dim=1)
        vr, vi = wfp_u.split(1, dim=-1)
        w_rot, w_fg_rot, p_rot = torch.cat([vr * c_rot + vi * s_rot, vi * c_rot - vr * s_rot], dim=-1).split(self.w, dim=1)

        echo_unrot, echo_rot = self._synth_pair(w_unrot, w_rot, stacked_taps)
        err_ur = torch.matmul(
            torch.cat([
                (mic - echo_unrot).square().sum(dim=(0, 1)).reshape(1, T),
                (mic - echo_rot).square().sum(dim=(0, 1)).reshape(1, T),
            ], dim=0),
            fa_col,
        ).reshape(-1)
        err_unrot = err_ur[0]
        err_rot = err_ur[1]
        has_rem_shift = far_active & (~hard_jump) & (rem_tau.abs() > 0.05)
        use_rot = has_rem_shift & (err_rot < 0.992 * err_unrot)
        sro_drift = has_rem_shift & (~use_rot) & (rem_tau.abs() > 0.35) & (err_unrot < 0.990 * err_rot)

        w_sel = torch.where(use_rot, w_rot, w_unrot)
        w_fg_sel = torch.where(use_rot, w_fg_rot, w_fg_unrot)
        p_sel = torch.where(use_rot, p_rot, p_unrot)
        echo_sel = torch.where(use_rot, echo_rot, echo_unrot)

        inv_FT = 1.0 / float(self.freq_bins * T)
        inv_F = 1.0 / float(self.freq_bins)
        ech_f = echo_sel.square().sum(dim=1)
        mic_f = mic.square().sum(dim=1)

        ech_frame = ech_f.sum(dim=0, keepdim=True) * inv_F
        mic_bin_act = torch.matmul(mic_f, fa_col)
        err_mic = mic_bin_act.sum()
        mic_mean = err_mic * inv_FT

        m_r, m_i = mic.split(1, dim=1)
        d_r, d_i = echo_sel.split(1, dim=1)
        ip_3 = torch.matmul(
            torch.cat([
                ech_frame,
                (m_r * d_r + m_i * d_i).sum(dim=(0, 1)).reshape(1, T),
                (m_i * d_r - m_r * d_i).sum(dim=(0, 1)).reshape(1, T),
            ], dim=0),
            fa_col,
        ).reshape(-1)
        ech_mean = ip_3[0] * (1.0 / float(T))
        ip_re = ip_3[1] * inv_FT
        ip_im = ip_3[2] * inv_FT
        proj_re = (ip_re * 16.0) / (ech_mean * 16.0 + POWER_EPS * 16.0)
        denom_yd = torch.sqrt(mic_mean * 16.0 + POWER_EPS) * torch.sqrt(ech_mean * 16.0 + POWER_EPS) + POWER_EPS
        coh_re = (ip_re * 16.0) / denom_yd
        coh_im = (ip_im * 16.0) / denom_yd
        coh_yd = coh_re * coh_re + coh_im * coh_im

        inv_frac_act = 1.0 / torch.clamp(act_frames * (1.0 / float(T)), min=POWER_EPS)
        tot_ech = ech_mean * inv_frac_act
        tot_mic = mic_mean * inv_frac_act
        tot_res = torch.clamp(tot_mic + tot_ech - 2.0 * (ip_re * inv_frac_act), min=0.0)

        has_model = (eff_prev >= 14.0) & (tot_ech > POWER_EPS * 6.0)
        # Out-of-sample predictive convergence BEFORE updating on the current sub-block:
        # immune to cold-start in-sample overfitting and protected from collapsing during double-talk.
        pred_conv = torch.where(
            tot_ech > POWER_EPS * 4.0,
            torch.clamp((tot_ech - torch.minimum(tot_res, tot_ech * 1.5)) / (tot_ech + POWER_EPS), 0.0, 0.99),
            conv_prev,
        )
        down_gain = (
            (tot_mic < 0.64 * tot_ech) & (proj_re > 0.08) & (proj_re < 0.76)
            & (coh_yd > 0.52) & (conv_prev > 0.50)
        )
        up_gain = (proj_re > 1.32) & (coh_yd > 0.56) & (tot_mic > 1.60 * tot_ech)
        gain_rescale_trig = far_active & (act_frames >= self.path_act_floor) & (~hard_jump) & has_model & (down_gain | up_gain)
        eff_gain = torch.where(gain_rescale_trig, torch.clamp(proj_re, 0.10, 4.0), self.one_scalar)
        eff_gain_sq = eff_gain * eff_gain

        w_prev = w_sel * eff_gain
        w_fg = w_fg_sel * eff_gain
        irls_prev = irls_state * (keep_scale_sq * eff_gain_sq)
        echo_prior = echo_sel * eff_gain
        echo_fg_prior = self._synth(w_fg, stacked_taps)
        res_prior = mic - echo_prior
        ech_frame = ech_frame * eff_gain_sq
        res_frame = res_prior.square().sum(dim=(0, 1)).reshape(1, T) * inv_F
        mic_frame = mic_f.sum(dim=0, keepdim=True) * inv_F

        anti_phase_change = (
            far_active & (act_frames >= self.path_act_floor) & (~hard_jump) & (~gain_rescale_trig)
            & has_model & (tot_ech > 0.25 * tot_mic) & (proj_re < 0.25) & (tot_res > tot_mic + 0.15 * tot_ech)
        )
        # Hilbert-space orthogonality check: during true double-talk (Y = D_hat + S, S _|_ D_hat),
        # proj_re = Re(<Y, D_hat>)/||D_hat||^2 stays near 1.0 ([0.60, 1.55]), whereas a genuine
        # acoustic echo-path change pulls proj_re outside [0.58, 1.60].
        path_mismatch = (
            far_active & (act_frames >= 6.0) & (~hard_jump) & (~gain_rescale_trig)
            & has_model & (tot_ech > 0.38 * tot_mic)
            & (((proj_re < 0.48) & (coh_yd < 0.35)) | ((proj_re > 1.65) & (coh_yd < 0.45)))
        )

        is_converged = (conv_prev > 0.48) & (eff_prev >= 14.0) & (~anti_phase_change) & (~path_mismatch) & (~soft_drift)
        erle_inv_est = torch.clamp(1.0 - conv_prev, 0.010, 0.45)
        exp_clean_res = erle_inv_est * ech_frame + POWER_EPS * 0.25
        dt_excess = torch.clamp(res_frame / torch.clamp(3.8 * exp_clean_res, min=POWER_EPS) - 1.0, min=0.0)
        # Cold-start burst outlier downweighting so onset near-end speech does not corrupt initial taps:
        cold_dt = torch.clamp(mic_frame / torch.clamp(5.0 * far_pow_frame.squeeze(0) + POWER_EPS * 2.0, min=POWER_EPS) - 1.0, min=0.0)
        dt_soft = torch.where(is_converged, dt_excess / (1.0 + dt_excess), 0.75 * (cold_dt / (1.0 + cold_dt)))
        if T >= 2:
            pool_k = min(3, T)
            dt_soft = F.max_pool1d(F.pad(dt_soft.unsqueeze(0), (pool_k - 1, 0)), pool_k, stride=1).squeeze(0)
        dtd_w = (1.0 - 0.94 * dt_soft).reshape(1, 1, T) * far_frame_active

        clean_frames = dtd_w.sum()
        clean_share = clean_frames * inv_act

        pow_prior_16 = self._smoothed_res_power_16(res_prior)
        mic_pow_bin_16 = torch.clamp(mic_bin_act.unsqueeze(-1) * (16.0 * inv_act), max=8192.0)
        irls_floor_16 = torch.clamp(mic_pow_bin_16 * ROBUST_EPS, min=ROBUST_EPS)
        fa_norm = far_frame_active * inv_act
        if IRLS_SCALE_MODE == 'geometric':
            chunk_geo_16 = torch.exp((torch.log(pow_prior_16 + ROBUST_EPS) * fa_norm).sum(dim=-1, keepdim=True))
        else:
            chunk_geo_16 = (pow_prior_16 * fa_norm).sum(dim=-1, keepdim=True)
        chunk_geo_16 = torch.maximum(chunk_geo_16, irls_floor_16)

        has_irls = irls_prev.mean() > 0.0
        reset_irls = (~has_irls) | anti_phase_change
        clean_hi = clean_share > 0.60
        irls_ref_16 = torch.where(
            reset_irls, chunk_geo_16,
            torch.where(
                clean_hi, 0.78 * irls_prev + 0.22 * chunk_geo_16,
                torch.where(chunk_geo_16 < irls_prev, 0.60 * irls_prev + 0.40 * chunk_geo_16, irls_prev),
            ),
        )
        irls_ref_16 = torch.maximum(irls_ref_16, irls_floor_16)
        scale_ref_16 = irls_ref_16 * self.robust_c_sq + ROBUST_EPS

        gamma_steady = 1.0 - (1.0 - self.gamma_clean_val) * clean_share
        gamma = torch.where(
            anti_phase_change, 0.06,
            torch.where(
                path_mismatch, torch.clamp(gamma_steady, max=0.52),
                torch.where(
                    gain_rescale_trig, torch.clamp(gamma_steady, max=0.72),
                    torch.where(
                        soft_drift, torch.clamp(gamma_steady, max=0.68),
                        torch.where(sro_drift, torch.clamp(gamma_steady, max=0.82), gamma_steady),
                    ),
                ),
            ),
        )

        eff_cur = torch.where(far_active, gamma * eff_prev + clean_frames, eff_prev)
        inv_denom_eff = 1.0 / torch.clamp(eff_cur, min=1.0)
        prev_factor = torch.where(far_active, gamma * eff_prev * inv_denom_eff, 1.0)
        w_cur_accum = torch.where(far_active, 256.0 * inv_denom_eff, 0.0)

        r_total_scale = keep_scale_sq * prev_factor
        if shift_enable:
            r_3d = r_state.view(self.freq_bins * 2, self.w, self.w)
            r_perm_t = r_3d.index_select(1, clamped_idx).transpose(1, 2).index_select(1, clamped_idx)
            v_mat = ((valid_1d * r_total_scale).unsqueeze(1) * valid_1d.unsqueeze(0)).reshape(1, 1, self.w, self.w) * self.herm_sign
            r_base = (r_perm_t.view(self.freq_bins, 2, self.w, self.w) * v_mat).view(self.freq_bins, 2 * self.w, self.w)
        else:
            r_base = r_state * r_total_scale
        p_base = p_sel * (eff_gain * prev_factor)

        ridge_mult = (1.0 + torch.clamp(16.0 / torch.clamp(eff_cur, min=3.0) - 1.0, min=0.0, max=8.0)).reshape(1, 1, 1)
        cold_ratio = torch.clamp((28.0 - eff_cur) * (1.0 / 24.0), min=0.0, max=1.05)
        cold_gate = (cold_ratio * cold_ratio).reshape(1, 1, 1)
        r_eye = self.ridge_eye * ridge_mult + self.cold_eye * cold_gate
        r_vec = self.ridge_vec * ridge_mult + self.cold_vec * cold_gate
        dyn_floor_ratio = BIN_FLOOR_RATIO + 0.012 * cold_gate

        # Gain-invariant subband outlier weight: downweights narrowband near-end speech sitting in
        # unexcited far-end spectral holes (e.g. male F0 150-190 Hz under female render) without
        # biasing high-gain echo paths (Case 01), upward steps (Case 15), or reverberant tails (Case 02/05).
        far_tap_pow = stacked_taps.square().mean(dim=1) * 2.0  # (F, T) mean tap power
        far_tot = torch.matmul(far_tap_pow.mean(dim=0, keepdim=True), fa_col).reshape(()) * (1.0 / float(T)) * inv_frac_act
        g_broad = torch.clamp(tot_mic / (far_tot + POWER_EPS), min=0.05, max=64.0)
        sub_exc = torch.clamp(mic_f / (8.0 * g_broad * far_tap_pow + 0.15 * tot_mic + POWER_EPS) - 1.0, min=0.0)
        sub_clean_w = torch.reciprocal(1.0 + sub_exc).unsqueeze(1)

        dtd_cur = (dtd_w * w_cur_accum) * sub_clean_w
        w1_weight = (scale_ref_16 / (pow_prior_16 + scale_ref_16)) * dtd_cur
        s1, p1 = self._gram_and_cross(stacked_taps, mic, w1_weight)
        r_mid = r_base + s1
        p_mid = p_base + p1
        st1, rhs1, pre1 = self._normalize_system(r_mid, p_mid, r_eye, r_vec, floor_ratio=dyn_floor_ratio)
        w_init1 = torch.where(anti_phase_change, self.zero_rz, w_prev)
        w_mid = self._cg(st1, rhs1, pre1, w_init1, self.cg_schedule[0])
        echo_mid = self._synth(w_mid, stacked_taps)

        pow_mid_16 = self._smoothed_res_power_16(mic - echo_mid)
        if IRLS_SCALE_MODE == 'geometric':
            mid_geo_16 = torch.exp((torch.log(pow_mid_16 + ROBUST_EPS) * fa_norm).sum(dim=-1, keepdim=True))
        else:
            mid_geo_16 = (pow_mid_16 * fa_norm).sum(dim=-1, keepdim=True)
        mid_geo_16 = torch.maximum(mid_geo_16, irls_floor_16)

        irls_ref2_16 = torch.where(
            reset_irls, mid_geo_16,
            torch.where(clean_hi, 0.70 * irls_ref_16 + 0.30 * mid_geo_16, irls_ref_16),
        )
        scale_ref2_16 = irls_ref2_16 * self.robust_c_sq + ROBUST_EPS
        w2_weight = (scale_ref2_16 / (pow_mid_16 + scale_ref2_16)) * dtd_cur
        s2, p2 = self._gram_and_cross(stacked_taps, mic, w2_weight)
        next_r = r_base + s2
        next_p = p_base + p2
        st2, rhs2, pre2 = self._normalize_system(next_r, next_p, r_eye, r_vec, floor_ratio=dyn_floor_ratio)
        w_cand = self._cg(st2, rhs2, pre2, w_mid, self.cg_schedule[1])

        next_w_bg = torch.where(far_active, w_cand, w_prev)
        next_irls = torch.where(far_active, irls_ref2_16, irls_prev)
        echo_bg = self._synth(next_w_bg, stacked_taps)

        err_bf = torch.matmul(
            torch.cat([
                (mic - echo_bg).square().sum(dim=(0, 1)).reshape(1, T),
                (mic - echo_fg_prior).square().sum(dim=(0, 1)).reshape(1, T),
            ], dim=0),
            fa_col,
        ).reshape(-1)
        err_bg = err_bf[0]
        err_fg = err_bf[1]
        fg_empty = w_fg.abs().amax() < 1e-6
        promote_fg = (
            far_active
            & (
                fg_empty | anti_phase_change | path_mismatch
                | ((err_bg <= 0.96 * err_fg) & (err_bg < 0.98 * err_mic))
                | ((clean_share > 0.72) & (tot_ech > 0.40 * tot_mic) & (err_bg <= 1.02 * err_fg) & (err_bg < 0.90 * err_mic))
            )
        )
        backtrack_bg = far_active & (~fg_empty) & (~anti_phase_change) & (~path_mismatch) & (err_bg > 1.50 * err_fg)
        next_w_fg = torch.where(promote_fg, next_w_bg, w_fg)
        next_w_bg = torch.where(backtrack_bg, next_w_fg, next_w_bg)
        bg_thresh = torch.where(clean_share > 0.72, err_fg, 0.96 * err_fg)
        use_bg_out = promote_fg | (err_bg <= bg_thresh)
        echo_out = torch.where(use_bg_out, echo_bg, echo_fg_prior)
        # State-pure per-bin synthesis guard: if a previously dormant bin over-predicts active mic power
        # by >4x with poor projection, clamp ONLY the synthesized output echo_out without mutating RLS states!
        eo_r, eo_i = echo_out.split(1, dim=1)
        eo_2 = torch.matmul(
            torch.cat([echo_out.square().sum(dim=1), (m_r * eo_r + m_i * eo_i).squeeze(1)], dim=0),
            fa_col,
        )
        eo_f, eo_ip = eo_2.split(self.freq_bins, dim=0)
        eo_proj = eo_ip / (eo_f + POWER_EPS * float(T))
        out_overpred = (
            far_active & (act_frames >= 6.0)
            & (eo_f > (0.05 * eo_f.mean() + POWER_EPS * float(T)))
            & (mic_bin_act < 0.25 * eo_f)
            & (eo_proj < 0.45)
        )
        out_scale = torch.where(out_overpred, torch.clamp(eo_proj, min=0.0, max=0.75), self.one_scalar).unsqueeze(-1)
        echo_out = echo_out * out_scale
        filt_for_rev = torch.where(use_bg_out, next_w_bg, next_w_fg)

        dtd_col = dtd_w.reshape(T, 1)
        inv_FT_16 = 16.0 * inv_FT
        re_2 = (
            torch.matmul(
                torch.cat([
                    (mic - echo_out).square().sum(dim=(0, 1)).reshape(1, T),
                    echo_out.square().sum(dim=(0, 1)).reshape(1, T),
                ], dim=0),
                dtd_col,
            ).reshape(-1)
            * inv_FT_16
        )
        res_out_16 = re_2[0]
        ech_out_16 = re_2[1]
        post_conv = ech_out_16 / (ech_out_16 + res_out_16 + POWER_EPS * 8.0)
        eff_weight = torch.clamp((eff_cur - 8.0) * (1.0 / 26.0), 0.15, 1.0)
        cand_conv = eff_weight * (0.40 * pred_conv + 0.60 * post_conv)
        clean_st = far_active & (clean_share > 0.50) & (ech_out_16 > 0.28 * (ech_out_16 + res_out_16))
        grown_conv = torch.where(cand_conv > conv_prev, 0.30 * conv_prev + 0.70 * cand_conv, 0.85 * conv_prev + 0.15 * cand_conv)
        next_conv = torch.where(
            anti_phase_change | hard_jump, post_conv * 0.5,
            torch.where(
                path_mismatch, 0.35 * conv_prev + 0.65 * post_conv,
                torch.where(clean_st, grown_conv, conv_prev),
            ),
        )

        if self.adaptive_reverb_decay:
            reverb_decay, tail_resp = self._reverb_params(filt_for_rev)
        else:
            reverb_decay, tail_resp = self.fixed_decay, self.fixed_tail_resp
        return (
            echo_out.transpose(0, 1).unsqueeze(0), aligned_far_out,
            reverb_decay, tail_resp, next_w_bg, next_w_fg, next_r, next_p, next_irls,
            torch.clamp(eff_cur, max=260.0), next_conv,
        )



class StreamingResidualSuppressor(nn.Module):
    """
    Causal stateful noise-compensated, coherence-gated dominant-nearend WebRTC-AEC3-inspired
    residual echo & nonlinear harmonic post-filter.
    """

    def __init__(self, chunk_hops=STREAM_CHUNK_HOPS, freq_bins=257, t_smooth=5, min_gain_db=RES_MIN_GAIN_DB,
                 dtd_hold=DTD_HOLD, res_est_weight=RES_EST_WEIGHT, res_coh_weight=RES_COH_WEIGHT,
                 tail_offset=14, tail_length=48, gain_limit_span=GAIN_LIMIT_SPAN, gain_max_inc_db=4.5):
        super().__init__()
        self.chunk_hops = int(chunk_hops)
        self.freq_bins = int(freq_bins)
        self.t_smooth = int(t_smooth)
        self.dtd_hold = int(dtd_hold)
        self.tail_offset = int(tail_offset)
        self.tail_length = int(tail_length)
        self.reverb_hist_len = self.tail_offset + self.tail_length - 1
        self.gain_limit_span = int(gain_limit_span)
        if self.gain_limit_span & (self.gain_limit_span - 1):
            raise ValueError(f"GAIN_LIMIT_SPAN must be a power of two, got {self.gain_limit_span}")
        self.gain_hist_len = self.gain_limit_span - 1
        self.min_gain = 10.0 ** (min_gain_db / 20.0)
        self.min_gain_sq = self.min_gain * self.min_gain
        self.one_minus_min_gain = 1.0 - self.min_gain
        self.res_est_weight = res_est_weight
        self.res_coh_weight = res_coh_weight
        self.far_gate_scale = float((1e5 ** 0.5) * INV_LEVEL_TARGET)
        self.max_inc = 10.0 ** (gain_max_inc_db / 20.0)

        t_weights = torch.tensor([0.05, 0.10, 0.16, 0.27, 0.42], dtype=torch.float32)
        t_weights = (t_weights / t_weights.sum()).reshape(1, 1, 1, self.t_smooth).repeat(5, 1, 1, 1)
        self.register_buffer('time_kernel', t_weights)
        self.register_buffer(
            'freq_diff_kernel',
            torch.tensor([0.15, -0.30, 0.15], dtype=torch.float32).reshape(1, 1, 3, 1),
        )
        exps = [float(self.tail_length - i) for i in range(self.tail_length)]
        self.register_buffer('reverb_exponent', torch.tensor(exps, dtype=torch.float32).reshape(1, 1, self.tail_length))
        r_idx = torch.arange(self.chunk_hops + self.tail_length - 1, dtype=torch.int64).unsqueeze(1)
        t_idx = torch.arange(self.chunk_hops, dtype=torch.int64).unsqueeze(0)
        diff_rt = r_idx - t_idx
        band_idx = torch.where(
            (diff_rt >= 0) & (diff_rt < self.tail_length), diff_rt, torch.full_like(diff_rt, self.tail_length)
        ).reshape(-1)
        self.register_buffer('reverb_band_idx', band_idx)

        erle_inv_min = torch.full((1, 1, self.freq_bins, 1), 1.0 / 500.0, dtype=torch.float32)
        erle_inv_min[:, :, self.freq_bins // 2:, :] = 1.0 / 140.0
        self.register_buffer('erle_inv_min', erle_inv_min)
        bnd_mask = torch.zeros(1, 1, 1, self.chunk_hops, dtype=torch.float32)
        bnd_mask[:, :, :, :min(3, self.chunk_hops)] = 1.0
        self.register_buffer('jump_bnd_mask', bnd_mask)

    def _late_reverb(self, echo_power, decay, tail_resp, reverb_hist):
        T, L = self.chunk_hops, self.tail_length
        d = decay.reshape(1, 1, 1)
        kernel = (torch.exp(self.reverb_exponent * torch.log(d)) * (1.0 - d)).reshape(-1)
        k_mat = F.pad(kernel, (0, 1)).index_select(0, self.reverb_band_idx).reshape(T + L - 1, T)
        weighted = (echo_power * tail_resp).reshape(1, self.freq_bins, T)
        full_line = torch.cat([reverb_hist, weighted], dim=-1)
        next_reverb_hist = full_line[:, :, T:]
        return torch.matmul(full_line[:, :, :T + L - 1], k_mat).unsqueeze(1), next_reverb_hist

    def _rate_limit(self, gain, gain_cache):
        T = self.chunk_hops
        ext = torch.cat([gain_cache + 1.0, gain], dim=-1)
        L_ext = self.gain_hist_len + T
        shift, scale = 1, self.max_inc
        while shift < self.gain_limit_span:
            padded = F.pad(ext, (shift, 0), value=1.0)[:, :, :, :L_ext]
            ext = torch.minimum(ext, padded * scale)
            shift, scale = 2 * shift, scale * scale
        out_gain = ext[:, :, :, self.gain_hist_len:]
        next_gain_cache = ext[:, :, :, T:] - 1.0
        return out_gain, next_gain_cache

    def forward(self, linear_res, echo_est, aligned_far, reverb_decay, tail_resp, env_peak, scale_ratio_sq,
                solver_conv, hard_jump, stats_cache, dtd_cache, erle_state, reverb_hist, gain_cache):
        T = self.chunk_hops
        keep_post = (~hard_jump).to(linear_res.dtype)
        keep_scale_sq = scale_ratio_sq * keep_post

        e_r, e_i = linear_res.split(1, dim=1)
        d_r, d_i = echo_est.split(1, dim=1)
        f_r, f_i = aligned_far.split(1, dim=1)
        stats = torch.cat([
            e_r * e_r + e_i * e_i,
            d_r * d_r + d_i * d_i,
            f_r * f_r + f_i * f_i,
            e_r * d_r + e_i * d_i,
            e_i * d_r - e_r * d_i,
        ], dim=1)
        stats_ext = torch.cat([stats_cache * keep_scale_sq, stats], dim=-1)
        next_stats_cache = stats_ext[:, :, :, T:]
        smoothed = F.conv2d(stats_ext, self.time_kernel, groups=5)
        p_res_s, p_est_s, p_far_s, cross_re_s, cross_im_s = smoothed.split(1, dim=1)

        far_gain = torch.clamp(env_peak.reshape(1, 1, 1, 1) * self.far_gate_scale, max=1e4)
        far_level = torch.clamp(torch.clamp(torch.sqrt(p_far_s), max=6.0) * far_gain, max=2.0)
        far_active = torch.clamp(far_level * far_level - 0.1, min=0.0, max=1.0)

        # Reconstruct smoothed mic power and mic-echo coherence from Y = E + D_hat via one batched rsqrt:
        p_mic_s = torch.clamp(p_res_s + p_est_s + 2.0 * cross_re_s, min=POWER_EPS)
        inv_3 = torch.rsqrt(
            torch.cat([torch.clamp(p_res_s, min=POWER_EPS), torch.clamp(p_est_s, min=POWER_EPS), p_mic_s], dim=1)
        )
        inv_res_s, inv_est_s, inv_mic_s = inv_3.split(1, dim=1)
        inv_res_est = inv_res_s * inv_est_s
        c_re_n = cross_re_s * inv_res_est
        c_im_n = cross_im_s * inv_res_est
        coh = torch.clamp(c_re_n * c_re_n + c_im_n * c_im_n, min=0.0, max=1.0)
        coh_frame = coh[:, :, 2:128, :].mean(dim=2, keepdim=True)

        inv_mic_est = inv_mic_s * inv_est_s
        yd_re_n = (cross_re_s + p_est_s) * inv_mic_est
        yd_im_n = cross_im_s * inv_mic_est
        coh_yd_frame = torch.clamp(yd_re_n * yd_re_n + yd_im_n * yd_im_n, min=0.0, max=1.0)[:, :, 2:128, :].mean(dim=2, keepdim=True)

        # Instantaneous 2-frame causal residual energy prevents post-speech smearing across turns:
        inst_pair = (
            0.30 * stats_ext[:, :2, :, self.t_smooth - 2:-1]
            + 0.70 * stats_ext[:, :2, :, self.t_smooth - 1:]
        )
        p_res_inst, p_est_inst = inst_pair.split(1, dim=1)

        prev_nd = erle_state[:, :2] * keep_scale_sq
        prev_cnt = erle_state[:, 2:3] * keep_post
        prev_noise = erle_state[:, 3:4] * scale_ratio_sq

        chunk_min_res = p_res_s.amin(dim=-1, keepdim=True)
        far_quiet = p_far_s.mean(dim=(2, 3), keepdim=True) < POWER_EPS * 0.5
        has_noise = prev_noise.mean() > 0.0
        cand_noise = torch.where(
            chunk_min_res < prev_noise,
            0.70 * prev_noise + 0.30 * chunk_min_res,
            torch.where(far_quiet, 0.94 * prev_noise + 0.06 * chunk_min_res, 0.992 * prev_noise + 0.008 * chunk_min_res),
        )
        next_noise = torch.clamp(torch.where(has_noise, cand_noise, chunk_min_res * 0.5), max=16.0)

        erle_inv_cold = torch.clamp((1.0 - solver_conv) * 0.35, 0.035, 0.13).reshape(1, 1, 1, 1)
        nd_prev_sm = F.avg_pool2d(prev_nd, (9, 1), stride=1, padding=(4, 0), count_include_pad=False)
        nd_p_num, nd_p_den = nd_prev_sm.split(1, dim=1)
        erle_inv_prev = torch.where(
            prev_cnt > 2.5,
            nd_p_num * torch.reciprocal(torch.clamp(nd_p_den, min=POWER_EPS)),
            erle_inv_cold,
        )
        erle_inv_prev = torch.maximum(torch.clamp(erle_inv_prev, max=0.32), self.erle_inv_min)

        late, next_reverb_hist = self._late_reverb(p_est_s, reverb_decay, tail_resp, reverb_hist * keep_scale_sq)

        noise_135 = 1.35 * next_noise
        nearend_exc_bin = torch.clamp(p_res_s - noise_135, min=0.0)
        nearend_inst_bin = torch.clamp(p_res_inst - noise_135, min=0.0)
        exp_inst_bin = (torch.clamp(erle_inv_prev, min=0.032) * p_est_inst + late) * far_active

        vb_res = nearend_inst_bin[:, :, 2:48, :].mean(dim=2, keepdim=True)
        vb_echo = exp_inst_bin[:, :, 2:48, :].mean(dim=2, keepdim=True)
        fb_res = nearend_inst_bin.mean(dim=2, keepdim=True)
        fb_echo = exp_inst_bin.mean(dim=2, keepdim=True)
        est_frame_energy = p_est_s.mean(dim=2, keepdim=True)

        # Only attenuate ner when coh_yd_frame > 0.88 (genuine single-talk nonlinear distortion THD <= 35%;
        # 0 dB SIR double-talk sits at coh_yd ~ 0.50..0.70 and must NEVER be suppressed as echo!).
        fb_raw_ratio = p_res_s.mean(dim=2, keepdim=True) * torch.reciprocal(torch.clamp(est_frame_energy, min=POWER_EPS))
        nl_echo_guard = torch.where((coh_yd_frame > 0.88) & (fb_raw_ratio < 0.16), 0.45, 1.0)
        incoh_gate = torch.clamp(1.25 - 1.95 * coh_frame, min=0.0, max=1.0) * nl_echo_guard
        ner_vb = (vb_res * incoh_gate) * torch.reciprocal(torch.clamp(vb_echo, min=POWER_EPS * 0.2))
        ner_fb = (fb_res * incoh_gate) * torch.reciprocal(torch.clamp(fb_echo, min=POWER_EPS * 0.2))
        ner = torch.maximum(ner_vb, ner_fb) * torch.where(hard_jump, 0.20, 1.0)

        raw_trig = ((ner > 2.25) & (fb_res > POWER_EPS * 0.25)).to(linear_res.dtype).reshape(1, 1, T)
        if self.dtd_hold > 1:
            trig_ext = torch.cat([dtd_cache * keep_post, raw_trig], dim=-1)
            next_dtd_cache = trig_ext[:, :, T:]
            trigger = F.max_pool1d(trig_ext, self.dtd_hold, stride=1).reshape(1, 1, 1, T)
        else:
            next_dtd_cache = dtd_cache
            trigger = raw_trig.reshape(1, 1, 1, T)

        dtd_cont = torch.clamp((ner - 1.30) * (1.0 / 2.8), min=0.0, max=1.0)
        dtd = torch.maximum(dtd_cont, trigger * 0.70)

        echo_plausible = ((fb_raw_ratio < 0.18) | (coh_yd_frame > 0.88) | (coh_frame > 0.42)).to(linear_res.dtype)
        clean_w = (
            (1.0 - trigger) * (dtd_cont < 0.10).to(linear_res.dtype)
            * (est_frame_energy > (POWER_EPS * 2.0)).to(linear_res.dtype) * echo_plausible
        )
        chunk_clean = clean_w.sum(dim=-1, keepdim=True)
        res_echo_only = torch.clamp(p_res_s - next_noise, min=0.0)
        nd_chunk = torch.cat([(res_echo_only * clean_w).sum(dim=-1, keepdim=True), (p_est_s * clean_w).sum(dim=-1, keepdim=True)], dim=1)

        erle_decay = torch.where(chunk_clean > 0.5, 0.86, 1.0)
        next_nd = prev_nd * erle_decay + nd_chunk
        next_cnt = torch.clamp(prev_cnt * erle_decay + chunk_clean, max=200.0)
        next_erle_state = torch.cat([next_nd, next_cnt.expand_as(prev_cnt), next_noise], dim=1)

        nd_sm = F.avg_pool2d(next_nd, (9, 1), stride=1, padding=(4, 0), count_include_pad=False)
        nd_num, nd_den = nd_sm.split(1, dim=1)
        raw_erle_inv = nd_num * torch.reciprocal(torch.clamp(nd_den, min=POWER_EPS))
        erle_inv = torch.where(next_cnt > 2.5, raw_erle_inv, erle_inv_cold)
        erle_inv = torch.maximum(torch.clamp(erle_inv, max=0.32), self.erle_inv_min)

        st_gate = torch.clamp(1.0 - 1.9 * dtd, min=0.0)
        st_sq = st_gate * st_gate
        eff_est_weight = torch.maximum(erle_inv, self.res_est_weight * st_sq)
        p_est_broad = p_est_s[:, :, 2:96, :].mean(dim=2, keepdim=True)
        nl_harm_pow = (0.024 * st_sq) * p_est_broad

        coh_res_pow = self.res_coh_weight * coh * p_res_s
        sub_echo_base = erle_inv * p_est_s + late + coh_res_pow
        sub_ner = nearend_exc_bin * torch.reciprocal(torch.clamp(sub_echo_base, min=POWER_EPS * 0.2))
        sub_dt = torch.clamp((sub_ner - 1.5) * 0.35, min=0.0, max=1.0) * dtd

        jump_guard = (1.0 - keep_post) * self.jump_bnd_mask * (0.96 * p_res_s)
        res_echo_pow = (
            (eff_est_weight * p_est_s + nl_harm_pow + coh_res_pow + late + jump_guard)
            * far_active * (1.0 - 0.72 * dtd) * (1.0 - 0.55 * sub_dt)
        )

        c_dtd_eff = 0.90 * self.one_minus_min_gain
        floor = torch.clamp(
            1.0 - self.one_minus_min_gain * far_active + c_dtd_eff * torch.maximum(dtd, sub_dt),
            min=self.min_gain, max=1.0,
        )
        g_sub = torch.clamp(
            (p_res_s - res_echo_pow) * torch.reciprocal(torch.clamp(p_res_s, min=POWER_EPS)),
            min=self.min_gain_sq, max=1.0,
        )
        dt_blend = torch.clamp(1.7 * dtd, min=0.0, max=1.0)
        g_raw = g_sub + dt_blend * (torch.sqrt(g_sub) - g_sub)
        gain = torch.maximum(g_raw, floor)
        gain = gain + dt_blend * F.conv2d(F.pad(gain, (0, 0, 1, 1), mode='replicate'), self.freq_diff_kernel)
        gain_limited, next_gain_cache = self._rate_limit(gain, gain_cache)
        gain_released = gain_limited + torch.clamp(dtd - 0.55, min=0.0) * (1.0 / 0.45) * (gain - gain_limited)
        gain = torch.maximum(gain_released, floor)
        return (
            linear_res * gain,
            next_stats_cache, next_dtd_cache, next_erle_state, next_reverb_hist, next_gain_cache,
        )


class StreamingRTAEC(nn.Module):
    """End-to-end causal stateful SOTA streaming RTAEC with dual-sub-block TDE, two-path RLS-CG, and explicit states."""

    def __init__(self, custom_stft, custom_istft, chunk_hops=STREAM_CHUNK_HOPS,
                 in_sample_rate=IN_SAMPLE_RATE, out_sample_rate=OUT_SAMPLE_RATE,
                 in_audio_dtype=IN_AUDIO_DTYPE, out_audio_dtype=OUT_AUDIO_DTYPE,
                 num_lags=NUM_LAGS, num_taps=NUM_TAPS, num_pre_taps=NUM_PRE_TAPS,
                 auto_delay_align=AUTO_DELAY_ALIGN, target_lag=TARGET_TDE_LAG,
                 nonlinear_basis=NONLINEAR_BASIS,
                 tde_switch_confirm=TDE_SWITCH_CONFIRM,
                 tde_switch_confirm_match=TDE_SWITCH_CONFIRM_MATCH,
                 tde_switch_confirm_small=TDE_SWITCH_CONFIRM_SMALL,
                 tde_switch_confirm_established=TDE_SWITCH_CONFIRM_ESTABLISHED):
        super().__init__()
        self.custom_stft = custom_stft
        self.custom_istft = custom_istft
        self.chunk_hops = int(chunk_hops)
        self.num_sub = 2 if (self.chunk_hops >= 12 and self.chunk_hops % 2 == 0) else 1
        self.sub_hops = self.chunk_hops // self.num_sub
        self.chunk_samples = self.chunk_hops * HOP_LENGTH
        self.sub_samples = self.sub_hops * HOP_LENGTH
        self.in_sample_rate = int(in_sample_rate)
        self.out_sample_rate = int(out_sample_rate)
        self.input_chunk_samples = max(1, int(round(self.chunk_samples * self.in_sample_rate / MODEL_SAMPLE_RATE)))
        self.output_chunk_samples = max(1, int(round(self.chunk_samples * self.out_sample_rate / MODEL_SAMPLE_RATE)))
        self.in_audio_dtype = str(in_audio_dtype)
        self.out_audio_dtype = str(out_audio_dtype)
        self.overlap_len = NFFT - HOP_LENGTH  # 352 samples @ 16 kHz (22.0 ms causal lookahead)
        self.output_lookahead_samples = int(round(self.overlap_len * self.out_sample_rate / MODEL_SAMPLE_RATE))
        self.freq_bins = NFFT // 2 + 1
        self.num_lags = int(num_lags)
        self.num_taps = int(num_taps)
        self.num_pre_taps = int(num_pre_taps)
        self.pre_tap_samples = self.num_pre_taps * HOP_LENGTH
        self.auto_delay_align = bool(auto_delay_align)
        self.tde_switch_confirm = bool(tde_switch_confirm) and self.auto_delay_align
        self.tde_switch_confirm_match = int(tde_switch_confirm_match)
        self.tde_switch_confirm_small = int(tde_switch_confirm_small)
        self.tde_switch_confirm_established = float(tde_switch_confirm_established)
        self.target_lag = int(target_lag)
        self.nonlinear_basis = bool(nonlinear_basis)
        self.num_channels = 2 if self.nonlinear_basis else 1
        self.w = self.num_taps * self.num_channels
        max_lag_hops = (self.num_lags - 1) if self.auto_delay_align else max(0, self.target_lag)
        self.far_hist_samples = (max_lag_hops + self.num_taps - 1) * HOP_LENGTH + HOP_LENGTH + 4 + self.overlap_len
        self.env_decay = float(math.exp(-self.sub_hops * (-math.log(0.96) / 16.0)))
        self._blk_gcd = math.gcd(self.overlap_len, HOP_LENGTH)

        cola_hop = _build_periodic_cola_hop(WINDOW_LENGTH, NFFT, HOP_LENGTH, WINDOW_TYPE)
        cola_nfft = cola_hop.repeat(math.ceil(NFFT / HOP_LENGTH))[:NFFT].reshape(1, 1, NFFT)
        if not getattr(custom_istft, '_cola_folded', False):
            custom_istft.register_buffer(
                'inverse_kernel',
                custom_istft.inverse_kernel.detach().clone() * cola_nfft.to(custom_istft.inverse_kernel.dtype),
            )
            custom_istft._cola_folded = True

        self.register_buffer('inv_int16', torch.tensor(INV_INT16, dtype=torch.float32))
        self.register_buffer('pcm_scale', torch.tensor(32767.0, dtype=torch.float32))
        self.register_buffer('fixed_lag', torch.tensor(max(0, self.target_lag), dtype=torch.int32))
        self.register_buffer('zero_scalar', torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer('one_scalar', torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer('false_flag', torch.tensor(False))
        self.register_buffer('pre_tap_pad', torch.zeros(1, 1, self.pre_tap_samples + 2, dtype=torch.float32))
        re_keep = torch.ones(1, self.sub_hops, dtype=torch.float32)
        re_keep[:, :min(2, self.sub_hops)] = 0.0
        self.register_buffer('re_jump_keep', re_keep)

        if self.auto_delay_align:
            self.delay_tracker = StreamingDelayTracker(
                sub_hops=self.sub_hops, num_lags=self.num_lags, sub_grid=TDE_SUB_GRID,
                lo=TDE_BAND_LO, hi=TDE_BAND_HI, coarse_bands=TDE_COARSE_BANDS,
                nfft=NFFT, hop_length=HOP_LENGTH, target_lag=self.target_lag,
                switch_confirm=self.tde_switch_confirm,
                switch_confirm_match=self.tde_switch_confirm_match,
                switch_confirm_small=self.tde_switch_confirm_small,
                switch_confirm_established=self.tde_switch_confirm_established,
            )
        self.linear_solver = StreamingLinearSolver(
            chunk_hops=self.sub_hops, num_taps=self.num_taps, num_pre_taps=self.num_pre_taps,
            cg_schedule=STREAM_CG_SCHEDULE, nonlinear_basis=self.nonlinear_basis,
            adaptive_reverb_decay=ADAPTIVE_REVERB_DECAY,
            reverb_decay=REVERB_DECAY, reverb_gain=REVERB_GAIN,
        )
        self.res_suppressor = StreamingResidualSuppressor(
            chunk_hops=self.sub_hops, freq_bins=self.freq_bins,
            min_gain_db=RES_MIN_GAIN_DB, dtd_hold=5,
            res_est_weight=RES_EST_WEIGHT, res_coh_weight=RES_COH_WEIGHT,
            tail_offset=max(4, self.num_taps - self.num_pre_taps),
        )

    def state_specs(self):
        specs = [
            ('stft_near_cache', (1, 1, self.overlap_len)),
            ('far_wav_cache', (1, 1, self.far_hist_samples)),
            ('ola_cache', (1, 1, self.overlap_len)),
        ]
        if self.auto_delay_align:
            bands = self.delay_tracker.bands
            tgrid = self.delay_tracker.total_grid
            specs.extend([
                ('far_phat_cache', (1, 2, bands, self.num_lags - 1)),
                ('tde_pow_cache', (2, 1, bands, 1)),
                ('tde_z_slow', (2, tgrid)),
                ('tde_z_fast', (2, tgrid)),
                ('tde_fine_ema', (2, bands)),
                ('tde_state', (5,)),
            ])
        specs.extend([
            ('w_state', (self.freq_bins, self.w, 2)),
            ('w_fg_state', (self.freq_bins, self.w, 2)),
            ('r_state', (self.freq_bins, 2 * self.w, self.w)),
            ('p_state', (self.freq_bins, self.w, 2)),
            ('irls_state', (self.freq_bins, 1, 1)),
            ('solver_meta', (3,)),
            ('res_stats_cache', (1, 5, self.freq_bins, self.res_suppressor.t_smooth - 1)),
            ('res_dtd_cache', (1, 1, max(1, self.res_suppressor.dtd_hold - 1))),
            ('res_erle_state', (1, 4, self.freq_bins, 1)),
            ('res_reverb_hist', (1, self.freq_bins, self.res_suppressor.reverb_hist_len)),
            ('res_gain_cache', (1, 1, self.freq_bins, self.res_suppressor.gain_hist_len)),
        ])
        if self.tde_switch_confirm:
            # Keep transient tde_pending as the final state pair so host runtimes can slice/clear it cleanly.
            specs.append(('tde_pending', (1,)))
        return tuple(specs)

    def initial_states(self):
        return tuple(torch.zeros(shape, dtype=torch.float32) for _, shape in self.state_specs())

    def forward_step(self, near_end_audio, far_end_audio, states, linear_only=False):
        T_tot, C_tot = self.chunk_hops, self.chunk_samples
        T_sub, C_sub = self.sub_hops, self.sub_samples

        if self.in_sample_rate != MODEL_SAMPLE_RATE:
            # Concat only when resampling is needed, so both signals share one Resize node.
            pair_in = torch.cat([near_end_audio, far_end_audio], dim=0).to(torch.float32)
            if 'int' in self.in_audio_dtype.lower():
                pair_in = pair_in * self.inv_int16
            pair_in = F.interpolate(pair_in, size=C_tot, mode='linear', align_corners=False)
            near_16k, far_16k = pair_in.split(1, dim=0)
        else:
            near_16k = near_end_audio.to(torch.float32)
            far_16k = far_end_audio.to(torch.float32)
            if 'int' in self.in_audio_dtype.lower():
                near_16k = near_16k * self.inv_int16
                far_16k = far_16k * self.inv_int16

        stft_near_cache, far_wav_cache, ola_cache = states[:3]
        idx = 3
        if self.auto_delay_align:
            far_phat_cache, tde_pow_cache, z_slow, z_fast, tde_fine_ema, tde_state = states[idx:idx + 6]
            idx += 6
        (
            w_state, w_fg_state, r_state, p_state, irls_state, solver_meta,
            res_stats_cache, res_dtd_cache, res_erle_state, res_reverb_hist, res_gain_cache,
        ) = states[idx:idx + 11]
        tde_pending = states[idx + 11] if self.tde_switch_confirm else None
        eff_s = solver_meta[0]
        prev_env_raw = solver_meta[1]
        conv_s = solver_meta[2]

        near_in = torch.cat([stft_near_cache, near_16k], dim=-1)
        next_stft_near = near_in[:, :, C_tot:]
        far_padded_right = torch.cat([far_wav_cache, far_16k, self.pre_tap_pad], dim=-1)
        far_full_len = self.far_hist_samples + C_tot
        next_far_wav = far_padded_right[:, :, C_tot:far_full_len]

        aln_frames = T_sub + self.num_taps - 1
        aln_wav_len = (aln_frames - 1) * HOP_LENGTH + NFFT
        seg_len = aln_wav_len + 3

        g = self._blk_gcd
        ov_blks = self.overlap_len // g
        hop_blks = HOP_LENGTH // g
        sub_blks = C_sub // g

        if self.auto_delay_align:
            far_raw_in = far_padded_right[:, :, far_full_len - (self.overlap_len + C_tot):far_full_len]
            pair_stft_in = torch.cat([near_in, far_raw_in], dim=0)
            stft_pair_full = F.conv1d(
                pair_stft_in, self.custom_stft.stft_kernel, stride=HOP_LENGTH, padding=0,
            ).reshape(2, 2, self.freq_bins, T_tot)

            blk_max = pair_stft_in.abs().reshape(2, -1, g).amax(dim=-1)
            near_raw_hop_pow = blk_max[0, ov_blks:].reshape(1, T_tot, hop_blks).amax(dim=-1)
            sub_peaks_2 = [
                torch.clamp(blk_max[:, s_idx * sub_blks:s_idx * sub_blks + ov_blks + sub_blks].amax(dim=-1), min=PEAK_FLOOR)
                for s_idx in range(self.num_sub)
            ]

            sub_q = (self.far_hist_samples + C_sub) // 4
            step_q = C_sub // 4
            tot_q = sub_q + (self.num_sub - 1) * step_q
            ffa_all = far_padded_right[:, :, :tot_q * 4].reshape(1, tot_q, 4)[:, :, 0].abs()

            tde_results = []
            pending_i64 = tde_pending.squeeze(0).to(torch.int64) if self.tde_switch_confirm else None
            for s_idx in range(self.num_sub):
                h0_idx, h1_idx = s_idx * T_sub, (s_idx + 1) * T_sub
                prev_locked_sub = tde_state[2] > 0.5
                prev_aligned_sub = tde_state[0] * float(HOP_LENGTH) + tde_state[1]
                ffa = ffa_all[:, s_idx * step_q:s_idx * step_q + sub_q]
                ffp = torch.clamp(ffa.amax(), min=PEAK_FLOOR)
                far_hist_rms = torch.sqrt((ffa * (LEVEL_TARGET / ffp)).square().mean() + (POWER_EPS * POWER_EPS)) * ffp
                tde_out = self.delay_tracker(
                    stft_pair_full[:, :, :, h0_idx:h1_idx], sub_peaks_2[s_idx], far_hist_rms,
                    far_phat_cache, tde_pow_cache, z_slow, z_fast, tde_fine_ema, tde_state,
                    prev_pending_i64=pending_i64,
                )
                (
                    lg_s, sh_s, _, hj_s, rj_s,
                    far_phat_cache, tde_pow_cache, z_slow, z_fast, tde_fine_ema, tde_state,
                ) = tde_out[:11]
                if self.tde_switch_confirm:
                    pending_i64 = tde_out[11]
                tde_results.append((prev_locked_sub, prev_aligned_sub, lg_s, sh_s, hj_s, rj_s, tde_state[2]))
            next_tde_pending = pending_i64.to(tde_state.dtype).unsqueeze(0) if self.tde_switch_confirm else None

            if self.num_sub == 2:
                pl0, pa0, lg0, sh0, hj0, rj0, rv0 = tde_results[0]
                pl1, pa1, lg1, sh1, hj1, rj1, rv1 = tde_results[1]
                backfill_onset = (~pl0) & (~(rv0 > 0.5)) & (rv1 > 0.5)
                lg0 = torch.where(backfill_onset, lg1, lg0)
                sh0 = torch.where(backfill_onset, sh1, sh0)
                hj0 = hj0 | backfill_onset
                rv0 = torch.where(backfill_onset, rv1, rv0)
                pl1 = pl1 | backfill_onset
                pa1 = torch.where(backfill_onset, lg1.to(torch.float32) * float(HOP_LENGTH) + sh1, pa1)
                hj1 = hj1 & (~backfill_onset)
                tde_results[0] = (pl0, pa0, lg0, sh0, hj0, rj0, rv0)
                tde_results[1] = (pl1, pa1, lg1, sh1, hj1, rj1, rv1)
            mix_full = stft_pair_full[0:1]
        else:
            mix_full = F.conv1d(
                near_in, self.custom_stft.stft_kernel, stride=HOP_LENGTH, padding=0,
            ).reshape(1, 2, self.freq_bins, T_tot)
            blk_max = near_in.abs().reshape(1, -1, g).amax(dim=-1)
            near_raw_hop_pow = blk_max[:, ov_blks:].reshape(1, T_tot, hop_blks).amax(dim=-1)
            sub_peaks_2 = [
                torch.clamp(blk_max[:, s_idx * sub_blks:s_idx * sub_blks + ov_blks + sub_blks].amax(dim=-1), min=PEAK_FLOOR)
                for s_idx in range(self.num_sub)
            ]

        far_scaled_list = []
        sub_meta = []
        int_lag = self.fixed_lag
        subhop_shift = self.zero_scalar
        max_start = far_padded_right.shape[-1] - seg_len
        base_off = self.far_hist_samples - self.overlap_len + (self.num_pre_taps - (self.num_taps - 1)) * HOP_LENGTH - 2

        for s_idx in range(self.num_sub):
            h0_idx, h1_idx = s_idx * T_sub, (s_idx + 1) * T_sub
            w0_off = s_idx * C_sub
            near_peak_sub = sub_peaks_2[s_idx][0]
            near_sub_hop_pow = near_raw_hop_pow[:, h0_idx:h1_idx]

            if self.auto_delay_align:
                prev_locked_sub, prev_aligned_sub, int_lag, subhop_shift, hard_jump, re_jump, ref_valid = tde_results[s_idx]
                eff_total = int_lag.to(torch.float32) * float(HOP_LENGTH) + subhop_shift
                near_sub_hop_pow = torch.where(re_jump, near_sub_hop_pow * self.re_jump_keep, near_sub_hop_pow)
                delta_tau = torch.where(prev_locked_sub & (~hard_jump), eff_total - prev_aligned_sub, self.zero_scalar)
            else:
                int_lag = self.fixed_lag
                subhop_shift = self.zero_scalar
                hard_jump = self.false_flag
                re_jump = self.false_flag
                delta_tau = self.zero_scalar
                ref_valid = self.one_scalar

            i0_f = torch.floor(subhop_shift).reshape(())
            i0 = i0_f.to(torch.int64)
            frac = subhop_shift.reshape(()) - i0_f
            f2 = frac * frac
            f3 = f2 * frac
            ch = torch.stack([
                0.5 * f3 - 0.5 * f2,
                -1.5 * f3 + 2.0 * f2 + 0.5 * frac,
                1.5 * f3 - 2.5 * f2 + 1.0,
                -0.5 * f3 + f2 - 0.5 * frac,
            ]).reshape(1, 1, 4)

            slice_start = torch.clamp(base_off + w0_off - int_lag.to(torch.int64) * HOP_LENGTH - i0, 0, max_start)
            w_seg = far_padded_right[:, :, slice_start:slice_start + seg_len]
            far_shifted_wav = F.conv1d(w_seg, ch)

            far_aln_peak = torch.clamp(far_shifted_wav.abs().amax(), min=PEAK_FLOOR)
            raw_joint_peak = torch.maximum(near_peak_sub, far_aln_peak)
            prev_env = torch.clamp(prev_env_raw, min=PEAK_FLOOR)
            has_prev_env = prev_env_raw > 0.0
            final_env = torch.where(has_prev_env, torch.maximum(raw_joint_peak, prev_env * self.env_decay), raw_joint_peak)
            scale_ratio = torch.where(has_prev_env, prev_env / final_env, 1.0)
            chunk_scale_ratio_sq = scale_ratio * scale_ratio
            prev_env_raw = final_env

            norm_gain = LEVEL_TARGET / final_env
            far_scaled_list.append(far_shifted_wav * (norm_gain * ref_valid))
            sub_meta.append((
                mix_full[:, :, :, h0_idx:h1_idx] * norm_gain,
                near_sub_hop_pow, final_env, hard_jump, re_jump, delta_tau, chunk_scale_ratio_sq,
            ))

        far_scaled_batch = far_scaled_list[0] if self.num_sub == 1 else torch.cat(far_scaled_list, dim=0)
        far_aln_batch = F.conv1d(
            far_scaled_batch, self.custom_stft.stft_kernel, stride=HOP_LENGTH, padding=0,
        ).view(self.num_sub, 2, self.freq_bins, aln_frames)
        far_aln_subs = [far_aln_batch] if self.num_sub == 1 else list(far_aln_batch.split(1, dim=0))

        target_specs = []
        for s_idx in range(self.num_sub):
            mix_norm_sub, near_sub_hop_pow, final_env, hard_jump, re_jump, delta_tau, chunk_scale_ratio_sq = sub_meta[s_idx]
            (
                echo_est_sub, aligned_far_sub, reverb_decay, tail_resp,
                w_state, w_fg_state, r_state, p_state, irls_state, eff_s, conv_s,
            ) = self.linear_solver(
                mix_norm_sub, far_aln_subs[s_idx], near_sub_hop_pow, final_env,
                hard_jump, delta_tau, chunk_scale_ratio_sq,
                w_state, w_fg_state, r_state, p_state, irls_state, eff_s, conv_s,
                shift_enable=self.auto_delay_align,
            )
            linear_res_sub = mix_norm_sub - echo_est_sub

            (
                clean_spec_norm, res_stats_cache, res_dtd_cache,
                res_erle_state, res_reverb_hist, res_gain_cache,
            ) = self.res_suppressor(
                linear_res_sub, echo_est_sub, aligned_far_sub, reverb_decay, tail_resp,
                final_env, chunk_scale_ratio_sq, conv_s, re_jump,
                res_stats_cache, res_dtd_cache, res_erle_state, res_reverb_hist, res_gain_cache,
            )

            inv_norm_gain = final_env * INV_LEVEL_TARGET
            target_specs.append((linear_res_sub if linear_only else clean_spec_norm) * inv_norm_gain)

        target_spec = target_specs[0] if self.num_sub == 1 else torch.cat(target_specs, dim=-1)
        solver_meta = torch.stack([eff_s, prev_env_raw, conv_s])
        next_stats_cache = res_stats_cache
        next_dtd_cache = res_dtd_cache
        next_erle_state = res_erle_state
        next_reverb_hist = res_reverb_hist
        next_gain_cache = res_gain_cache
        raw_wave = F.conv_transpose1d(
            target_spec.reshape(1, 2 * self.freq_bins, T_tot),
            self.custom_istft.inverse_kernel, stride=HOP_LENGTH, padding=0,
        )
        out_16k = torch.cat([raw_wave[:, :, :self.overlap_len] + ola_cache, raw_wave[:, :, self.overlap_len:C_tot]], dim=-1)
        next_ola_cache = raw_wave[:, :, C_tot:C_tot + self.overlap_len]

        audio = out_16k
        if self.out_sample_rate < MODEL_SAMPLE_RATE:
            audio = F.interpolate(audio, size=self.output_chunk_samples, mode='linear', align_corners=False)
        if 'int' in self.out_audio_dtype.lower():
            if self.out_sample_rate > MODEL_SAMPLE_RATE:
                audio = F.interpolate(audio, size=self.output_chunk_samples, mode='linear', align_corners=False)
            out_audio = (audio * self.pcm_scale).clamp(min=-32768.0, max=32767.0).to(torch.int16)
        else:
            if self.out_sample_rate > MODEL_SAMPLE_RATE:
                audio = F.interpolate(audio, size=self.output_chunk_samples, mode='linear', align_corners=False)
            out_audio = audio if '32' in self.out_audio_dtype else audio.to(torch.float16)

        next_states = [next_stft_near, next_far_wav, next_ola_cache]
        if self.auto_delay_align:
            next_states.extend([
                far_phat_cache, tde_pow_cache, z_slow, z_fast, tde_fine_ema, tde_state,
            ])
        next_states.extend([
            w_state, w_fg_state, r_state, p_state, irls_state, solver_meta,
            next_stats_cache, next_dtd_cache, next_erle_state, next_reverb_hist, next_gain_cache,
        ])
        if self.tde_switch_confirm:
            next_states.append(next_tde_pending)
        return out_audio, tuple(next_states), int_lag, subhop_shift

    def forward(self, near_end_audio, far_end_audio, *states):
        out_audio, next_states, _, _ = self.forward_step(near_end_audio, far_end_audio, states, linear_only=False)
        return (out_audio, *next_states)

    @torch.inference_mode()
    def run_stream(self, near_full, far_full, linear_only=False):
        in_len = near_full.shape[-1]
        out_expected = int(round(in_len * self.out_sample_rate / self.in_sample_rate))
        in_step = self.input_chunk_samples
        in_lookahead = int(round(self.overlap_len * self.in_sample_rate / MODEL_SAMPLE_RATE))
        total_in = math.ceil((in_len + in_lookahead) / in_step) * in_step
        pad_len = total_in - in_len
        near_pad = F.pad(near_full, (0, pad_len))
        far_pad = F.pad(far_full, (0, pad_len))
        states = self.initial_states()
        outs, lags, subs = [], [], []
        for pos in range(0, total_in, in_step):
            y, states, lg, sb = self.forward_step(
                near_pad[..., pos:pos + in_step],
                far_pad[..., pos:pos + in_step],
                states,
                linear_only=linear_only,
            )
            outs.append(y)
            lags.append(int(lg.item()))
            subs.append(float(sb.item()))
        full_out = torch.cat(outs, dim=-1)
        d = self.output_lookahead_samples
        return full_out[..., d:d + out_expected], lags, subs


def _static_shape(value_info):
    shape = value_info.type.tensor_type.shape
    dims = []
    for dim in shape.dim:
        if not dim.HasField("dim_value"):
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _torch_dtype_to_onnx(dtype):
    return {
        torch.float32: onnx.TensorProto.FLOAT,
        torch.float16: onnx.TensorProto.FLOAT16,
        torch.int16: onnx.TensorProto.INT16,
    }[dtype]


def _input_torch_dtype():
    if "32" in IN_AUDIO_DTYPE:
        return torch.float32
    if "int" in IN_AUDIO_DTYPE.lower():
        return torch.int16
    return torch.float16


def _validation_audio(dtype, length, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, 1, length)
    if dtype == torch.int16:
        return torch.randint(-30000, 30000, shape, dtype=dtype, generator=generator)
    return torch.randn(shape, dtype=torch.float32, generator=generator).to(dtype)


def _speech_like_validation_signal(length, seed, rms):
    ref_len = int(round(3.2 * IN_SAMPLE_RATE))
    ref_frames = (ref_len + HOP_LENGTH - 1) // HOP_LENGTH
    generator = torch.Generator(device="cpu").manual_seed(seed)
    base_noise = torch.randn((1, 1, ref_len), dtype=torch.float32, generator=generator)
    base_env = 0.15 + 0.85 * torch.rand((1, 1, ref_frames), generator=generator)
    envelope_frames = (length + HOP_LENGTH - 1) // HOP_LENGTH
    if length <= ref_len:
        noise = base_noise[..., :length]
        envelope = base_env[..., :envelope_frames]
    else:
        extra_noise = torch.randn((1, 1, length - ref_len), dtype=torch.float32, generator=generator)
        extra_env = 0.15 + 0.85 * torch.rand((1, 1, envelope_frames - ref_frames), generator=generator)
        noise = torch.cat([base_noise, extra_noise], dim=-1)
        envelope = torch.cat([base_env, extra_env], dim=-1)
    kernel = torch.tensor([0.08, 0.16, 0.24, 0.04, -0.12, -0.08], dtype=torch.float32).reshape(1, 1, -1)
    signal = F.conv1d(F.pad(noise, (kernel.shape[-1] - 1, 0)), kernel)
    signal = signal * envelope.repeat_interleave(HOP_LENGTH, dim=-1)[..., :length]
    return signal * (rms / torch.sqrt(torch.mean(signal * signal)))


def _apply_echo_path(far, taps):
    """Convolve the far-end with a sparse room impulse response given as (delay_s, gain)."""
    echo = torch.zeros_like(far)
    for delay_seconds, gain in taps:
        delay = int(round(delay_seconds * IN_SAMPLE_RATE))
        if 0 < delay < far.shape[-1]:
            echo[..., delay:] += gain * far[..., :-delay]
    return echo


def _short_exponential_echo_path(first_delay, t60, num_taps=600, seed=3):
    """Short dense decay used by the existing in-window reverberation regression."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    taps = []
    for index in range(num_taps):
        offset = index / IN_SAMPLE_RATE * 2.0
        gain = float(torch.randn(1, generator=generator)) * float(np.exp(-3.0 * offset / t60)) * 0.3
        taps.append((first_delay + offset, gain))
    return taps


def _long_reverb_impulse_response(first_delay, t60, tail_seconds=0.8, seed=5):
    """Deterministic early reflections followed by an energy-normalized dense tail."""
    first_sample = int(round(first_delay * IN_SAMPLE_RATE))
    tail_start = int(round(0.050 * IN_SAMPLE_RATE))
    tail_samples = int(round(tail_seconds * IN_SAMPLE_RATE)) + 1
    impulse_response = torch.zeros(first_sample + tail_start + tail_samples, dtype=torch.float32)
    for offset_seconds, gain in ((0.0, 0.68), (0.0073, -0.21), (0.0218, 0.14), (0.0457, -0.08)):
        impulse_response[first_sample + int(round(offset_seconds * IN_SAMPLE_RATE))] += gain

    generator = torch.Generator(device="cpu").manual_seed(seed)
    time = torch.arange(tail_samples, dtype=torch.float32) / IN_SAMPLE_RATE
    tail = torch.randn(tail_samples, dtype=torch.float32, generator=generator)
    tail = tail * torch.exp(-3.0 * time / t60)
    tail = tail * (0.35 / torch.sqrt(torch.sum(tail * tail) + 1e-12))
    impulse_response[first_sample + tail_start:] += tail
    return impulse_response


def _apply_fir_echo_path(far, impulse_response):
    """Apply a dense validation-only FIR efficiently with zero-padded FFT convolution."""
    full_length = far.shape[-1] + impulse_response.numel() - 1
    fft_length = 1 << (full_length - 1).bit_length()
    far_spectrum = torch.fft.rfft(far.float(), n=fft_length)
    path_spectrum = torch.fft.rfft(
        impulse_response.reshape(1, 1, -1).to(far.device), n=fft_length)
    return torch.fft.irfft(far_spectrum * path_spectrum, n=fft_length)[..., :far.shape[-1]]


def _to_validation_input(audio, dtype):
    if dtype == torch.int16:
        return torch.round(audio * 32768.0).clamp(-32768.0, 32767.0).to(torch.int16)
    return audio.to(dtype)


def _normalized_validation_audio(audio, dtype):
    audio = audio.float()
    if dtype == torch.int16:
        audio = audio * INV_INT16
    return audio


def _si_sdr_db(estimate, target):
    estimate = estimate.float().reshape(-1)
    target = target.float().reshape(-1)
    estimate = estimate - estimate.mean()
    target = target - target.mean()
    scale = torch.sum(estimate * target) / (torch.sum(target * target) + 1e-12)
    desired = scale * target
    return 10.0 * torch.log10(
        (torch.sum(desired * desired) + 1e-12)
        / (torch.sum((estimate - desired) * (estimate - desired)) + 1e-12)
    )


def _erle_db(reference_echo, output):
    return float(10.0 * torch.log10(
        (torch.sum(reference_echo * reference_echo) + 1e-12)
        / (torch.sum(output * output) + 1e-12)
    ))


def _validate_delay_confidence(pipeline, far, near, input_dtype):
    """Adversarial multi-step streaming checks for unexcited and periodic lag surfaces."""
    far_in = _to_validation_input(far, input_dtype)
    near_in = _to_validation_input(near, input_dtype)
    _, silence_lags, silence_subs = pipeline.run_stream(near_in, torch.zeros_like(far_in))
    if any(lag != 0 for lag in silence_lags) or any(abs(s) > 1e-4 for s in silence_subs):
        raise RuntimeError(
            f"Unexcited delay tracker must retain zero lag/subhop: lags={silence_lags}, subs={silence_subs}"
        )

    time = torch.arange(far.shape[-1], dtype=torch.float32) / IN_SAMPLE_RATE
    tone_far = (0.07 * torch.sin(2.0 * torch.pi * 440.0 * time)).reshape(1, 1, -1)
    tone_echo = torch.zeros_like(tone_far)
    tone_delay = int(round(0.160 * IN_SAMPLE_RATE))
    tone_echo[..., tone_delay:] = 0.7 * tone_far[..., :-tone_delay]
    _, tone_lags, _ = pipeline.run_stream(
        _to_validation_input(tone_echo, input_dtype),
        _to_validation_input(tone_far, input_dtype),
    )
    locked_lags = [lg for lg in tone_lags if lg != 0]
    if not locked_lags or any(lg != locked_lags[0] for lg in locked_lags[1:]):
        raise RuntimeError(f"Periodic render caused false delay switches: {tone_lags}")

    if pipeline.tde_switch_confirm:
        # Verify established lock requires 2 consecutive subblock proposals for large (>SMALL) jumps
        # while a single-subblock spurious jump at a different lag does not move tde_state[3].
        state_idx = {name: i for i, (name, _) in enumerate(pipeline.state_specs())}
        in_step = pipeline.input_chunk_samples
        n_lock_steps = max(12, int(math.ceil(2.6 * IN_SAMPLE_RATE / in_step)))
        far_long = _speech_like_validation_signal((n_lock_steps + 2) * in_step, seed=311, rms=0.07)
        echo_a = _apply_echo_path(far_long, ((0.0600, 0.70), (0.0680, -0.18)))
        echo_b = _apply_echo_path(far_long, ((0.2200, 0.70), (0.2280, -0.18)))
        far_in_long = _to_validation_input(far_long, input_dtype)
        echo_a_in = _to_validation_input(echo_a, input_dtype)
        echo_b_in = _to_validation_input(echo_b, input_dtype)
        st = pipeline.initial_states()
        for k in range(n_lock_steps):
            s0, s1 = k * in_step, (k + 1) * in_step
            _, st, _, _ = pipeline.forward_step(echo_a_in[..., s0:s1], far_in_long[..., s0:s1], st)
        tde_st_pre = st[state_idx['tde_state']]
        if float(tde_st_pre[2].item()) < 0.5 or float(tde_st_pre[4].item()) < pipeline.tde_switch_confirm_established:
            raise RuntimeError(
                f"Hysteresis validation failed to reach established lock: tde_state={tde_st_pre.tolist()}"
            )
        # Inject one 100 ms subblock of lag B (22 hops) followed by lag A (6 hops): must NOT switch!
        s0, s1 = n_lock_steps * in_step, (n_lock_steps + 1) * in_step
        half = in_step // 2
        glitch_mic = torch.cat([echo_b_in[..., s0:s0 + half], echo_a_in[..., s0 + half:s1]], dim=-1)
        _, st_glitch, lg_glitch, _ = pipeline.forward_step(glitch_mic, far_in_long[..., s0:s1], st)
        dom_pre = int(round(float(tde_st_pre[3].item())))
        dom_glitch = int(round(float(st_glitch[state_idx['tde_state']][3].item())))
        if abs(dom_glitch - dom_pre) > 1:
            raise RuntimeError(
                f"Single-subblock spurious jump bypassed TDE switch confirmation: dom {dom_pre} -> {dom_glitch}, lag={int(lg_glitch.item())}"
            )
        # Verify genuine sustained jump across two consecutive subblocks DOES re-lock!
        _, st_sust, _, _ = pipeline.forward_step(echo_b_in[..., s0:s1], far_in_long[..., s0:s1], st)
        s2 = (n_lock_steps + 2) * in_step
        _, st_sust, lg_sust, _ = pipeline.forward_step(echo_b_in[..., s1:s2], far_in_long[..., s1:s2], st_sust)
        dom_sust = int(round(float(st_sust[state_idx['tde_state']][3].item())))
        if abs(dom_sust - 22) > 2:
            raise RuntimeError(
                f"Sustained jump failed to re-lock with TDE switch confirmation: dom={dom_sust}, lag={int(lg_sust.item())} (expected ~22)"
            )
        print(
            f"TDE switch-confirmation validation: established_cnt={float(tde_st_pre[4].item()):.1f}, "
            f"glitch_dom={dom_pre}->{dom_glitch} (rejected), sustained_dom={dom_sust} (re-locked)"
        )
    print(f"Delay confidence validation: silence={silence_lags[:6]}..., periodic={tone_lags[:6]}...{tone_lags[-3:]}")


def _validate_aec_behavior(pipeline, input_dtype, output_dtype):
    min_post_samples = int(round(3.2 * IN_SAMPLE_RATE))
    acq_in_pad = (int(round(0.1650 * IN_SAMPLE_RATE)) + STREAM_INPUT_LENGTH) if STREAM_CHUNK_HOPS > 16 else 0
    val_len = max(min_post_samples + acq_in_pad, 20 * STREAM_INPUT_LENGTH)
    val_len = ((val_len + 2 * STREAM_INPUT_LENGTH - 1) // (2 * STREAM_INPUT_LENGTH)) * (2 * STREAM_INPUT_LENGTH)
    val_out_len = int(round(val_len * OUT_SAMPLE_RATE / IN_SAMPLE_RATE))
    # Exclude at most 1 causal chunk + COLA lookahead of initial TDE lock acquisition when echo onset
    # falls near the end of an arbitrary-sized chunk (e.g. 0.160s onset inside a 0.200s / 3200-sample chunk).
    acq_out = (
        int(round(0.1650 * OUT_SAMPLE_RATE)) + STREAM_OUTPUT_LENGTH + OUTPUT_LOOKAHEAD_SAMPLES
        if AUTO_DELAY_ALIGN else OUTPUT_LOOKAHEAD_SAMPLES
    )
    acq_out = min(acq_out, val_out_len // 3)
    post = slice(acq_out, None)

    def resample_val(audio):
        if audio.shape[-1] == val_out_len:
            return audio
        return F.interpolate(audio, size=val_out_len, mode="linear", align_corners=False)

    far = _speech_like_validation_signal(val_len, seed=181, rms=0.07)
    near = _speech_like_validation_signal(val_len, seed=907, rms=0.04)
    echo = _apply_echo_path(far, ((0.1600, 0.68), (0.1673, -0.21), (0.1818, 0.14),
                                  (0.2057, -0.08), (0.2404, 0.05)))

    far_input = _to_validation_input(far, input_dtype)
    near_input = _to_validation_input(near, input_dtype)
    echo_input = _to_validation_input(echo, input_dtype)
    double_talk_input = _to_validation_input(echo + near, input_dtype)
    silence_input = torch.zeros_like(far_input)

    far_out_raw, static_lags, static_subs = pipeline.run_stream(echo_input, far_input)
    near_out_raw, _, _ = pipeline.run_stream(near_input, silence_input)
    dt_out_raw, _, _ = pipeline.run_stream(double_talk_input, far_input)

    far_output = _normalized_validation_audio(far_out_raw, output_dtype)
    near_output = _normalized_validation_audio(near_out_raw, output_dtype)
    double_talk_output = _normalized_validation_audio(dt_out_raw, output_dtype)

    normalized_echo = resample_val(_normalized_validation_audio(echo_input, input_dtype))
    normalized_near = resample_val(_normalized_validation_audio(near_input, input_dtype))
    normalized_mix = resample_val(_normalized_validation_audio(double_talk_input, input_dtype))

    if acq_out > 0 and float(torch.sum(normalized_echo[..., :acq_out] ** 2)) > 1e-6:
        pre_erle = _erle_db(normalized_echo[..., :acq_out], far_output[..., :acq_out])
        if pre_erle < -1.0:
            raise RuntimeError(f"Pre-lock onset instability amplified echo: {pre_erle:.2f} dB")

    metrics = {
        "synthetic_erle_db": _erle_db(normalized_echo[..., post], far_output[..., post]),
        "synthetic_near_sisdr_db": float(_si_sdr_db(near_output, normalized_near)),
        "synthetic_double_talk_gain_db": float(
            _si_sdr_db(double_talk_output[..., post], normalized_near[..., post])
            - _si_sdr_db(normalized_mix[..., post], normalized_near[..., post])
        ),
        "synthetic_double_talk_keep_db": float(_si_sdr_db(double_talk_output[..., post], normalized_near[..., post])),
    }
    if AUTO_DELAY_ALIGN:
        _validate_delay_confidence(pipeline, far, near, input_dtype)

    short_path = _short_exponential_echo_path(0.160, 0.600)
    short_span_seconds = short_path[-1][0] - short_path[0][0]
    linear_span_seconds = NUM_TAPS * HOP_LENGTH / MODEL_SAMPLE_RATE
    if short_span_seconds >= linear_span_seconds:
        raise RuntimeError("Short-tail fixture unexpectedly exceeds the linear filter span")
    short_reverb_echo = _apply_echo_path(far, short_path)
    short_reverb_input = _to_validation_input(short_reverb_echo, input_dtype)
    short_out_raw, _, _ = pipeline.run_stream(short_reverb_input, far_input)
    metrics["synthetic_short_reverb_erle_db"] = _erle_db(
        resample_val(_normalized_validation_audio(short_reverb_input, input_dtype))[..., post],
        _normalized_validation_audio(short_out_raw, output_dtype)[..., post],
    )

    long_path = _long_reverb_impulse_response(0.160, 0.600)
    first_path_sample = int(round(0.160 * IN_SAMPLE_RATE))
    long_span_seconds = (long_path.numel() - 1 - first_path_sample) / IN_SAMPLE_RATE
    if long_span_seconds <= linear_span_seconds:
        raise RuntimeError("Long-tail fixture does not exceed the linear filter span")
    long_reverb_echo = _apply_fir_echo_path(far, long_path)
    long_reverb_input = _to_validation_input(long_reverb_echo, input_dtype)
    long_out_raw, _, _ = pipeline.run_stream(long_reverb_input, far_input)
    metrics["synthetic_long_reverb_erle_db"] = _erle_db(
        resample_val(_normalized_validation_audio(long_reverb_input, input_dtype))[..., post],
        _normalized_validation_audio(long_out_raw, output_dtype)[..., post],
    )

    gain_step_echo = _apply_echo_path(far, ((0.1600, 0.68), (0.1673, -0.21),
                                            (0.1818, 0.14), (0.2057, -0.08))).clone()
    gain_step_echo[..., val_len // 2:] *= 0.25
    gain_step_input = _to_validation_input(gain_step_echo, input_dtype)
    gain_out_raw, _, _ = pipeline.run_stream(gain_step_input, far_input)
    metrics["synthetic_gain_step_erle_db"] = _erle_db(
        resample_val(_normalized_validation_audio(gain_step_input, input_dtype))[..., post],
        _normalized_validation_audio(gain_out_raw, output_dtype)[..., post],
    )

    lin_out_raw, _, _ = pipeline.run_stream(echo_input, far_input, linear_only=True)
    metrics["linear_erle_db"] = _erle_db(
        normalized_echo[..., post], _normalized_validation_audio(lin_out_raw, output_dtype)[..., post]
    )

    if AUTO_DELAY_ALIGN:
        frac_echo = _apply_echo_path(far, ((0.1650, 0.68), (0.1723, -0.21), (0.1868, 0.14),
                                           (0.2107, -0.08), (0.2454, 0.05)))
        frac_input = _to_validation_input(frac_echo, input_dtype)
        frac_out_raw, frac_lags, frac_subs = pipeline.run_stream(frac_input, far_input)
        frac_ref = resample_val(_normalized_validation_audio(frac_input, input_dtype))
        metrics["fractional_erle_db"] = _erle_db(
            frac_ref[..., post], _normalized_validation_audio(frac_out_raw, output_dtype)[..., post]
        )
        frac_lin_raw, _, _ = pipeline.run_stream(frac_input, far_input, linear_only=True)
        metrics["fractional_linear_erle_db"] = _erle_db(
            frac_ref[..., post], _normalized_validation_audio(frac_lin_raw, output_dtype)[..., post]
        )
        est_model_samples = frac_lags[-2] * HOP_LENGTH + frac_subs[-2]
        true_model_samples = round(0.1650 * IN_SAMPLE_RATE) * (MODEL_SAMPLE_RATE / IN_SAMPLE_RATE)
        metrics["fractional_latency_mae_samples"] = abs(est_model_samples - true_model_samples)
        if IN_SAMPLE_RATE == MODEL_SAMPLE_RATE and metrics["fractional_latency_mae_samples"] > 1.0:
            raise RuntimeError(
                f"Sub-sample latency error exceeded 1.0 sample: {metrics['fractional_latency_mae_samples']:.3f}"
            )

        split = val_len // 2
        split_out = val_out_len // 2
        dyn_mask = torch.ones(val_out_len, dtype=torch.bool)
        dyn_mask[:acq_out] = False
        dyn_mask[split_out:min(val_out_len, split_out + STREAM_OUTPUT_LENGTH + OUTPUT_LOOKAHEAD_SAMPLES)] = False
        near_path = _apply_echo_path(far, ((0.1600, 0.68), (0.1673, -0.21), (0.1818, 0.14)))
        far_path = _apply_echo_path(far, ((0.2400, 0.68), (0.2473, -0.21), (0.2618, 0.14)))
        moving_echo = torch.cat([near_path[..., :split], far_path[..., split:]], dim=-1)
        moving_input = _to_validation_input(moving_echo, input_dtype)
        moving_out_raw, moving_lags, _ = pipeline.run_stream(moving_input, far_input)
        moving_ref = resample_val(_normalized_validation_audio(moving_input, input_dtype))
        metrics["synthetic_dynamic_delay_erle_db"] = _erle_db(
            moving_ref[..., dyn_mask], _normalized_validation_audio(moving_out_raw, output_dtype)[..., dyn_mask]
        )
        moving_lin_raw, _, _ = pipeline.run_stream(moving_input, far_input, linear_only=True)
        metrics["linear_dynamic_delay_erle_db"] = _erle_db(
            moving_ref[..., dyn_mask], _normalized_validation_audio(moving_lin_raw, output_dtype)[..., dyn_mask]
        )
        print(
            f"Delay tracking: static={static_lags[:4]}..{static_lags[-2]} (sub={static_subs[-2]:.2f}), "
            f"half-hop={frac_lags[:4]}..{frac_lags[-2]} (sub={frac_subs[-2]:.2f}, "
            f"err={metrics['fractional_latency_mae_samples']:.3f} samp), "
            f"moving={moving_lags[max(0, len(moving_lags)//2 - 2):min(len(moving_lags), len(moving_lags)//2 + 4)]} (truth 16 -> 24)"
        )

    print(
        "AEC behavior validation: "
        f"ERLE={metrics['synthetic_erle_db']:.2f} dB, "
        f"short_reverb_ERLE={metrics['synthetic_short_reverb_erle_db']:.2f} dB, "
        f"long_reverb_ERLE={metrics['synthetic_long_reverb_erle_db']:.2f} dB, "
        f"gain_step_ERLE={metrics['synthetic_gain_step_erle_db']:.2f} dB, "
        f"linear_ERLE={metrics['linear_erle_db']:.2f} dB, "
        f"near_SI-SDR={metrics['synthetic_near_sisdr_db']:.2f} dB, "
        f"double_talk_gain={metrics['synthetic_double_talk_gain_db']:.2f} dB, "
        f"double_talk_keep={metrics['synthetic_double_talk_keep_db']:.2f} dB"
        + (f", frac_ERLE={metrics['fractional_erle_db']:.2f} dB"
           f", frac_linear_ERLE={metrics['fractional_linear_erle_db']:.2f} dB"
           f", dynamic_ERLE={metrics['synthetic_dynamic_delay_erle_db']:.2f} dB"
           f", linear_dynamic_ERLE={metrics['linear_dynamic_delay_erle_db']:.2f} dB"
           if AUTO_DELAY_ALIGN else "")
    )

    thresholds = [
        ("synthetic_erle_db", MIN_SYNTHETIC_ERLE_DB, "Synthetic ERLE"),
        ("synthetic_short_reverb_erle_db", MIN_REVERB_ERLE_DB, "Short-reverberation ERLE"),
        ("synthetic_long_reverb_erle_db", MIN_LONG_REVERB_ERLE_DB, "Long-reverberation ERLE"),
        ("linear_erle_db", MIN_LINEAR_ERLE_DB, "Linear-stage ERLE"),
        ("synthetic_near_sisdr_db", MIN_NEAR_SISDR_DB, "Near-end SI-SDR"),
        ("synthetic_double_talk_gain_db", MIN_DOUBLE_TALK_GAIN_DB, "Double-talk SI-SDR improvement"),
        ("synthetic_double_talk_keep_db", MIN_DOUBLE_TALK_KEEP_DB, "Double-talk near-end preservation"),
        ("synthetic_gain_step_erle_db", MIN_GAIN_STEP_ERLE_DB, "Echo-path gain-step ERLE"),
    ]
    if AUTO_DELAY_ALIGN:
        thresholds.extend([
            ("fractional_erle_db", MIN_FRACTIONAL_ERLE_DB, "Half-hop fractional-delay ERLE"),
            ("fractional_linear_erle_db", MIN_FRACTIONAL_LINEAR_ERLE_DB, "Half-hop fractional linear ERLE"),
            ("synthetic_dynamic_delay_erle_db", MIN_DYNAMIC_ERLE_DB, "Dynamic-delay ERLE"),
            ("linear_dynamic_delay_erle_db", MIN_LINEAR_DYNAMIC_ERLE_DB, "Linear dynamic-delay ERLE"),
        ])
    for key, floor, label in thresholds:
        if metrics[key] < floor:
            message = f"{label} regressed below {floor:.1f} dB: {metrics[key]:.2f} dB"
            if STREAM_CHUNK_HOPS >= 12:
                raise RuntimeError(message)
            print(f"Warning: {message} (expected for ultra-short chunk sizes < 12 hops)")
    return metrics


def _io_names(pipeline):
    state_names = [name for name, _ in pipeline.state_specs()]
    input_names = ['near_end_audio', 'far_end_audio'] + [f'in_{n}' for n in state_names]
    output_names = ['aec_audio'] + [f'out_{n}' for n in state_names]
    return input_names, output_names, state_names


def _export_to_memory(model, near_end_audio, far_end_audio):
    buffer = io.BytesIO()
    init_states = model.initial_states()
    input_names, output_names, _ = _io_names(model)
    torch.onnx.export(
        model,
        (near_end_audio, far_end_audio, *init_states),
        buffer,
        input_names=input_names,
        output_names=output_names,
        opset_version=OPSET,
        do_constant_folding=True,
        dynamo=False,
    )
    return onnxslim.slim(onnx.load_model_from_string(buffer.getvalue()))


def _validate_graph_contract(model, pipeline, input_dtype, output_dtype):
    input_names, output_names, _ = _io_names(pipeline)
    if [value.name for value in model.graph.input] != input_names:
        raise RuntimeError("RTAEC streaming input names/order changed during export")
    if [value.name for value in model.graph.output] != output_names:
        raise RuntimeError("RTAEC streaming output names/order changed during export")
    for value in model.graph.input[:2]:
        if _static_shape(value) != (1, 1, STREAM_INPUT_LENGTH):
            raise RuntimeError(f"Unexpected RTAEC input shape for {value.name}: {_static_shape(value)}")
        if value.type.tensor_type.elem_type != _torch_dtype_to_onnx(input_dtype):
            raise RuntimeError(f"Unexpected RTAEC input dtype for {value.name}")
    if _static_shape(model.graph.output[0]) != (1, 1, STREAM_OUTPUT_LENGTH):
        raise RuntimeError(f"Unexpected aec_audio shape: {_static_shape(model.graph.output[0])}")
    if model.graph.output[0].type.tensor_type.elem_type != _torch_dtype_to_onnx(output_dtype):
        raise RuntimeError("Unexpected RTAEC output dtype")
    for (_, expected_shape), in_vi, out_vi in zip(
        pipeline.state_specs(), model.graph.input[2:], model.graph.output[1:]
    ):
        if _static_shape(in_vi) != expected_shape or _static_shape(out_vi) != expected_shape:
            raise RuntimeError(f"State shape mismatch on {in_vi.name}/{out_vi.name}")
        if (
            in_vi.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
            or out_vi.type.tensor_type.elem_type != onnx.TensorProto.FLOAT
        ):
            raise RuntimeError(f"State tensors must be FLOAT32: {in_vi.name}/{out_vi.name}")


def _validate_exported_model(model, pipeline, input_dtype, output_dtype):
    onnx.checker.check_model(model)
    _validate_graph_contract(model, pipeline, input_dtype, output_dtype)
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    input_names, output_names, _ = _io_names(pipeline)
    pt_states = pipeline.initial_states()
    ort_states = [s.cpu().numpy().copy() for s in pt_states]

    num_steps = 4
    far_val = _speech_like_validation_signal(num_steps * STREAM_INPUT_LENGTH, seed=71, rms=0.07)
    near_val = _speech_like_validation_signal(num_steps * STREAM_INPUT_LENGTH, seed=73, rms=0.03)
    echo_val = _apply_echo_path(far_val, ((0.1650, 0.68), (0.1818, 0.14)))
    mic_in = _to_validation_input(echo_val + near_val, input_dtype)
    far_in = _to_validation_input(far_val, input_dtype)

    torch_outputs, ort_outputs = [], []
    for step in range(num_steps):
        s0, s1 = step * STREAM_INPUT_LENGTH, (step + 1) * STREAM_INPUT_LENGTH
        n_chunk = mic_in[..., s0:s1]
        f_chunk = far_in[..., s0:s1]
        with torch.inference_mode():
            pt_out = pipeline(n_chunk, f_chunk, *pt_states)
        pt_audio, pt_states = pt_out[0], pt_out[1:]
        feed = dict(zip(input_names, (n_chunk.cpu().numpy(), f_chunk.cpu().numpy(), *ort_states)))
        got = session.run(output_names, feed)
        ort_audio, ort_states = got[0], got[1:]
        if ort_audio.shape != tuple(pt_audio.shape):
            raise RuntimeError(f"ONNX/PyTorch shape mismatch at step {step}: {ort_audio.shape} vs {tuple(pt_audio.shape)}")
        torch_outputs.append(pt_audio.cpu().numpy())
        ort_outputs.append(ort_audio)

    torch_output = np.concatenate([o.reshape(-1) for o in torch_outputs])
    ort_output = np.concatenate([o.reshape(-1) for o in ort_outputs])
    if np.issubdtype(torch_output.dtype, np.integer):
        max_abs = float(np.max(np.abs(torch_output.astype(np.int32) - ort_output.astype(np.int32))))
        mean_abs = float(np.mean(np.abs(torch_output.astype(np.int32) - ort_output.astype(np.int32))))
        if max_abs > 1.0:
            raise RuntimeError(f"Integer ONNX output mismatch exceeded 1 LSB: max_abs={max_abs}")
    else:
        difference = np.abs(torch_output.astype(np.float64) - ort_output.astype(np.float64))
        max_abs = float(np.max(difference))
        mean_abs = float(np.mean(difference))
        peak = float(np.max(np.abs(torch_output.astype(np.float64)))) + 1e-12
        resample_factor = 100.0 if (
            IN_SAMPLE_RATE != MODEL_SAMPLE_RATE or OUT_SAMPLE_RATE != MODEL_SAMPLE_RATE
        ) else 1.0
        validation_atol = 2e-4 * max(1.0, peak) * resample_factor
        if max_abs > validation_atol:
            raise RuntimeError(
                f"ONNX/PyTorch mismatch: max_abs={max_abs:.8g}, mean_abs={mean_abs:.8g}, "
                f"atol={validation_atol:.8g}, output_peak={peak:.8g}"
            )
    print(
        f"ONNX multi-step streaming validation ({num_steps} steps): "
        f"max_abs={max_abs:.8g}, mean_abs={mean_abs:.8g}, output_shape={ort_output.shape}"
    )


def _embed_metadata(model, metadata):
    properties = {prop.key: prop for prop in model.metadata_props}
    for key, value in build_model_metadata(metadata).items():
        if key in properties:
            properties[key].value = value
        else:
            model.metadata_props.add(key=key, value=value)


def _atomic_write_model(model, model_path):
    destination = Path(model_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = model.SerializeToString()
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    for stale_path in (
        destination.with_name(destination.stem + "_Metadata.onnx"),
        Path(str(destination) + ".data"),
    ):
        if stale_path.exists():
            stale_path.unlink()


def _run_inference_demo():
    export_dir = Path(onnx_model_A).expanduser().resolve().parent
    inference_script = Path(__file__).resolve().with_name('Inference_RTAEC_ONNX.py')
    print(f"\nStart inference demo with {inference_script.name} using: {export_dir}\n")
    subprocess.run([sys.executable, str(inference_script), str(export_dir)], check=True)


def main():
    if INPUT_AUDIO_LENGTH <= 0 or INPUT_AUDIO_LENGTH != STREAM_INPUT_LENGTH:
        low = max(INPUT_HOP_LENGTH, (max(1, INPUT_AUDIO_LENGTH) // INPUT_HOP_LENGTH) * INPUT_HOP_LENGTH)
        high = low + INPUT_HOP_LENGTH
        raise ValueError(
            f"INPUT_AUDIO_LENGTH={INPUT_AUDIO_LENGTH} must be a positive integer multiple of "
            f"INPUT_HOP_LENGTH={INPUT_HOP_LENGTH} ({HOP_LENGTH * 1000.0 / MODEL_SAMPLE_RATE:.1f} ms hop @ "
            f"{IN_SAMPLE_RATE} Hz); nearest valid lengths are {low} or {high}."
        )
    print(
        f"Export start (causal stateful streaming RTAEC: {STREAM_INPUT_LENGTH} samples = "
        f"{STREAM_CHUNK_HOPS} hops = {STREAM_MODEL_LENGTH * 1000.0 / MODEL_SAMPLE_RATE:.1f} ms/step) ..."
    )
    with torch.inference_mode():
        custom_stft = STFT_Process(
            model_type='stft_B', n_fft=NFFT, win_length=WINDOW_LENGTH, hop_len=HOP_LENGTH,
            max_frames=0, window_type=WINDOW_TYPE, center_pad=False, pad_mode="constant",
            input_scale=1.0,
            packed_output=True,
        ).eval()
        custom_istft = STFT_Process(
            model_type='istft_B', n_fft=NFFT, win_length=WINDOW_LENGTH, hop_len=HOP_LENGTH,
            max_frames=0, window_type=WINDOW_TYPE, center_pad=False, pad_mode="constant",
            static_norm=False,
            output_scale=1.0,
            packed_output=True,
        ).eval()

        streaming_rtaec = StreamingRTAEC(
            custom_stft,
            custom_istft,
            chunk_hops=STREAM_CHUNK_HOPS,
            in_sample_rate=IN_SAMPLE_RATE,
            out_sample_rate=OUT_SAMPLE_RATE,
            in_audio_dtype=IN_AUDIO_DTYPE,
            out_audio_dtype=OUT_AUDIO_DTYPE,
            num_lags=NUM_LAGS,
            num_taps=NUM_TAPS,
            num_pre_taps=NUM_PRE_TAPS,
            auto_delay_align=AUTO_DELAY_ALIGN,
            target_lag=TARGET_TDE_LAG,
            nonlinear_basis=NONLINEAR_BASIS,
            tde_switch_confirm=TDE_SWITCH_CONFIRM,
            tde_switch_confirm_match=TDE_SWITCH_CONFIRM_MATCH,
            tde_switch_confirm_small=TDE_SWITCH_CONFIRM_SMALL,
            tde_switch_confirm_established=TDE_SWITCH_CONFIRM_ESTABLISHED,
        ).float().eval()

        input_torch_dtype = _input_torch_dtype()
        if "int" in OUT_AUDIO_DTYPE.lower():
            output_torch_dtype = torch.int16
        elif "32" in OUT_AUDIO_DTYPE:
            output_torch_dtype = torch.float32
        else:
            output_torch_dtype = torch.float16

        behavior_metrics = _validate_aec_behavior(streaming_rtaec, input_torch_dtype, output_torch_dtype)
        near_end_audio = _validation_audio(input_torch_dtype, STREAM_INPUT_LENGTH, seed=1729)
        far_end_audio = _validation_audio(input_torch_dtype, STREAM_INPUT_LENGTH, seed=1730)
        raw_model = _export_to_memory(streaming_rtaec, near_end_audio, far_end_audio)
        _validate_exported_model(raw_model, streaming_rtaec, input_torch_dtype, output_torch_dtype)

    _, _, state_names = _io_names(streaming_rtaec)
    model_metadata = build_audio_metadata_from_globals(
        globals(), producer=Path(__file__).name, model_name="RTAEC", task="aec", model_family="rtaec",
        max_dynamic_audio_seconds=0, normalize_audio_default=False, input_channels=1, output_channels=1,
        num_audio_inputs=2, feature_kind="stft_streaming_rls_cg", center_pad=False, pad_mode="constant",
        extra={
            "streaming": True,
            "processing_mode": "stateful_streaming",
            "overlap_in_graph": False,
            "causal": True,
            "stateful": True,
            "zero_copy_iobinding_ready": True,
            "num_state_tensors": len(state_names),
            "state_names": state_names,
            "chunk_hops": STREAM_CHUNK_HOPS,
            "input_hop_length": INPUT_HOP_LENGTH,
            "output_hop_length": OUTPUT_HOP_LENGTH,
            "required_input_samples": STREAM_INPUT_LENGTH,
            "output_chunk_samples": STREAM_OUTPUT_LENGTH,
            "lookahead_samples": OVERLAP_LENGTH,
            "output_delay_samples": OUTPUT_LOOKAHEAD_SAMPLES,
            "lookahead_ms": round(OVERLAP_LENGTH * 1000.0 / MODEL_SAMPLE_RATE, 3),
            "chunk_step_ms": round(STREAM_MODEL_LENGTH * 1000.0 / MODEL_SAMPLE_RATE, 3),
            "algorithmic_latency_ms": round((STREAM_MODEL_LENGTH + OVERLAP_LENGTH) * 1000.0 / MODEL_SAMPLE_RATE, 3),
            "minimum_buffering_seconds": STREAM_INPUT_LENGTH / IN_SAMPLE_RATE,
            "num_taps": NUM_TAPS,
            "num_pre_taps": NUM_PRE_TAPS,
            "num_lags": NUM_LAGS,
            "auto_delay_align": AUTO_DELAY_ALIGN,
            "target_tde_lag": TARGET_TDE_LAG,
            "tde_coarse_bands": TDE_COARSE_BANDS,
            "tde_sub_grid": TDE_SUB_GRID,
            "tde_subblocks": streaming_rtaec.num_sub,
            "subblock_hops": streaming_rtaec.sub_hops,
            **(
                {
                    "tde_switch_confirm": (
                        f"match={streaming_rtaec.tde_switch_confirm_match},"
                        f"small={streaming_rtaec.tde_switch_confirm_small},"
                        f"established={streaming_rtaec.tde_switch_confirm_established:g}"
                    )
                }
                if streaming_rtaec.tde_switch_confirm
                else {}
            ),
            "two_path_fg_bg": True,
            "stream_cg_schedule": list(STREAM_CG_SCHEDULE),
            "diag_load_db": DIAG_LOAD_DB,
            "robust_c": ROBUST_C,
            "irls_scale_mode": IRLS_SCALE_MODE,
            "dtd_solver_threshold": DTD_SOLVER_THRESHOLD,
            "dtd_res_threshold": DTD_RES_THRESHOLD,
            "dtd_hold": streaming_rtaec.res_suppressor.dtd_hold,
            "nonlinear_basis": NONLINEAR_BASIS,
            "reverb_decay": REVERB_DECAY,
            "adaptive_reverb_decay": ADAPTIVE_REVERB_DECAY,
            "reverb_gain": REVERB_GAIN,
            "res_est_weight": RES_EST_WEIGHT,
            "res_coh_weight": RES_COH_WEIGHT,
            "complex_coherence": True,
            "fp16_safe": True,
            "level_target": LEVEL_TARGET,
            "res_min_gain_db": RES_MIN_GAIN_DB,
            **{key: round(value, 4) for key, value in behavior_metrics.items()},
        },
    )
    _embed_metadata(raw_model, model_metadata)
    onnx.checker.check_model(raw_model)
    _atomic_write_model(raw_model, onnx_model_A)
    print(f"Final artifact: {Path(onnx_model_A).expanduser().resolve()}")
    print('No metadata sidecar or external-data file was created.')
    print('\nExport done!')


if __name__ == '__main__':
    main()
    _run_inference_demo()
