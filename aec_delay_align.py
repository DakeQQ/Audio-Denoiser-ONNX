"""
Dynamic near/far bulk-delay and sub-sample latency tracking shared by the AEC exporters.

`BulkDelayAlign` implements RTAEC's two-stage Nyquist-exact coherent analytic GCC-PHAT
delay tracker for block-mode AEC exporters:
  - Stage A: low-frequency (62.5..1562.5 Hz) SNR- and spectral-onset-weighted complex
    correlations projected onto a sub-hop (~10-sample) analytic envelope grid via a
    mirror-symmetric half-grid butterfly, with causal active-frame overlap masking,
    diffuse RIR leading-edge onset selection, RIR-tail exclusion, bilateral neighbour
    consensus, and optional onset backfill.
  - Stage B (`return_subhop=True`): broadband (62.5..4812.5 Hz) polarity- and
    phase-invariant complex analytic envelope IDFT via a 4x smaller mirror-symmetric
    butterfly over `[-0.85*hop, +0.85*hop]` + 3-point parabolic sub-sample refiner,
    returning `(lags, subhop_shift)` where `lags` are unified causal floor frame lags
    and `subhop_shift` is `(batch,)` float32 in `[0, hop)` samples.

`SubHopWaveformAligner` applies that global scalar fractional sample delay in the time
domain with a zero-gather contiguous `Slice` + 4-tap Hermite cubic `Conv1d` (zero static
buffer overhead and zero mid-block Doppler warping). `DelayWarp` shifts a far-end
spectrum by per-segment integer lags for models consuming an aligned STFT reference, and
`DynamicDelayAlign` bundles these components scaled from physical units to any STFT grid.

Everything is static-shape tensor code inside `forward()`, so it exports as part of the
ONNX graph without Loop/Scan/ScatterND nodes and without duplicate constant buffers.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


TDE_SMOOTH               = 3
TDE_PRIOR_WEIGHT         = 0.35
TDE_COARSE_FLOOR_RATIO   = 2.8
TDE_COARSE_SECOND_RATIO  = 1.18
TDE_REFINED_FLOOR_RATIO  = 3.5
TDE_REFINED_SECOND_RATIO = 1.30
TDE_MIC_ACTIVITY_RATIO   = 1e-4
TDE_PRE_ECHO_RATIO       = 0.64
TDE_POWER_EPS            = 1e-4

# RTAEC's tuning in physical units, so other STFT grids get the same behaviour.
MAX_DELAY_SECONDS         = 0.95
TDE_BAND_LO_HZ            = 62.5
TDE_BAND_HI_HZ            = 4812.5
TDE_COARSE_BANDWIDTH_HZ   = 1500.0
TDE_SUB_GRID_STEP_SECONDS = 10.0 / 16000.0
SEGMENT_SECONDS           = 0.25
SEGMENT_OVERLAP_SECONDS   = 0.12
SEGMENT_CROSSFADE_SECONDS = 0.10
TDE_PRIOR_SIGMA_SECONDS   = 0.06
TDE_RADIUS_SECONDS        = 0.02


def _segment_bounds(signal_length, num_segments, overlap):
    """Core spans partition the block; analysis spans widen them by `overlap` on each side."""
    edges = [round(index * signal_length / num_segments) for index in range(num_segments + 1)]
    bounds = []
    for index in range(num_segments):
        core_start, core_end = edges[index], edges[index + 1]
        bounds.append((
            max(0, core_start - overlap),
            min(signal_length, core_end + overlap),
            core_start,
            core_end,
        ))
    return bounds


def _crossfade_profile(signal_length, num_segments, crossfade):
    """Partition of unity over the block: one raised ramp per segment, summing to one."""
    edges = [round(index * signal_length / num_segments) for index in range(num_segments + 1)]
    axis = torch.arange(signal_length, dtype=torch.float32)
    rows = []
    for index in range(num_segments):
        rising = (torch.clamp((axis - edges[index]) / crossfade + 0.5, 0.0, 1.0)
                  if index > 0 else torch.ones(signal_length))
        falling = (torch.clamp((edges[index + 1] - axis) / crossfade + 0.5, 0.0, 1.0)
                   if index < num_segments - 1 else torch.ones(signal_length))
        rows.append(rising * falling)
    profile = torch.stack(rows)
    return profile / profile.sum(dim=0, keepdim=True)


class BulkDelayAlign(nn.Module):
    """
    Two-stage Nyquist-exact coherent analytic GCC-PHAT bulk-delay & sub-sample tracker.

    Stage A computes SNR-gated and spectral-onset-weighted complex correlations over the
    low-frequency coherent band (~62.5..1562.5 Hz) and projects all tracking segments plus
    the global sum onto a sub-hop analytic envelope grid (`~10 samples/bin @ 16 kHz`) in
    one mirror-symmetric batched matmul, with causal active-frame overlap masking, diffuse
    RIR leading-edge onset selection, RIR-tail exclusion `[-15 ms, +35 ms]`, Gaussian
    temporal prior, bilateral neighbour consensus, and optional onset backfill.

    When `return_subhop=True`, Stage B evaluates a broadband (62.5..4812.5 Hz) polarity-
    and phase-invariant complex analytic envelope IDFT over `[-0.85*hop, +0.85*hop]` via a
    4x smaller mirror-symmetric butterfly + 3-point parabolic sub-sample refiner, returning
    `(lags, subhop_shift)` where `lags` are unified causal floor frame lags and
    `subhop_shift` is `(batch,)` float32 in `[0, hop_length)` samples (continuously zeroed
    when `dom_floor_lag < residual_delay` so causal neural AECs keep their lead margin).
    """
    def __init__(self, num_lags, target_lag, freq_bins, signal_length, lo, hi,
                 num_segments, overlap, prior_weight=TDE_PRIOR_WEIGHT, smooth=TDE_SMOOTH,
                 prior_sigma=6.0, batch=1,
                 coarse_floor_ratio=TDE_COARSE_FLOOR_RATIO,
                 coarse_second_ratio=TDE_COARSE_SECOND_RATIO,
                 refined_floor_ratio=TDE_REFINED_FLOOR_RATIO,
                 refined_second_ratio=TDE_REFINED_SECOND_RATIO,
                 peak_exclusion=2, refined_radius=2,
                 mic_activity_ratio=TDE_MIC_ACTIVITY_RATIO, level_target=None, backfill=False,
                 pre_echo_ratio=TDE_PRE_ECHO_RATIO, return_subhop=False,
                 nfft=512, hop_length=160, sample_rate=16000,
                 coarse_bands=None, sub_grid=None, residual_delay=0):
        super().__init__()
        self.backfill = bool(backfill)
        if not 0 <= lo < hi <= freq_bins:
            raise ValueError(f"Invalid GCC-PHAT band [{lo}, {hi}) for {freq_bins} bins.")
        if num_segments < 1 or signal_length < num_segments:
            raise ValueError(f"Cannot split {signal_length} frames into {num_segments} segments.")
        self.num_lags = int(num_lags)
        self.target_lag = int(target_lag)
        self.residual_delay = max(0, int(residual_delay))
        self.freq_bins = int(freq_bins)
        self.signal_length = int(signal_length)
        self.lo = int(lo)
        self.hi = int(hi)
        self.bands = self.hi - self.lo
        self.batch = int(batch)
        self.num_segments = int(num_segments)
        self.prior_weight = float(prior_weight)
        self.smooth = int(smooth)
        self.nfft = int(nfft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.refined_radius = int(refined_radius)
        self.mic_activity_ratio = float(mic_activity_ratio)
        self.pre_echo_ratio = float(min(pre_echo_ratio, 0.72)) if pre_echo_ratio < 1.0 else 1.0
        self.return_subhop = bool(return_subhop)
        self.bounds = _segment_bounds(self.signal_length, self.num_segments, overlap)

        bin_hz = float(self.sample_rate) / float(self.nfft)
        if coarse_bands is None:
            coarse_bands = max(16, round(TDE_COARSE_BANDWIDTH_HZ / bin_hz))
        self.coarse_bands = min(self.bands, int(coarse_bands))
        if sub_grid is None:
            max_step = max(2.0, TDE_SUB_GRID_STEP_SECONDS * float(self.sample_rate))
            sub_grid = 2 * max(4, math.ceil(float(self.hop_length) / (2.0 * max_step)))
        self.sub_grid = int(sub_grid)
        if self.sub_grid % 2 != 0:
            self.sub_grid += 1
        self.half_g = self.sub_grid // 2
        self.half_g_offset = 0.5 * float(self.sub_grid - 1)
        self.total_grid = self.num_lags * self.sub_grid
        self.step_p = float(self.hop_length) / float(self.sub_grid)
        self.inv_hop_f = 1.0 / float(self.hop_length)

        # Coherent analytic surface has a Rayleigh noise floor (~2.4x mean); floor legacy
        # incoherent caller overrides at RTAEC's coherent StreamingDelayTracker thresholds.
        c_fl = max(float(coarse_floor_ratio), TDE_COARSE_FLOOR_RATIO)
        r_fl = max(float(refined_floor_ratio), TDE_REFINED_FLOOR_RATIO)
        c_sec = max(float(coarse_second_ratio), TDE_COARSE_SECOND_RATIO)
        r_sec = max(float(refined_second_ratio), TDE_REFINED_SECOND_RATIO)
        self.register_buffer(
            'thresh_pair',
            torch.tensor(
                [[c_fl, r_fl, c_sec, r_sec],
                 [max(4.3, c_fl + 1.5), max(5.0, r_fl + 1.5), max(1.36, c_sec + 0.18), max(1.48, r_sec + 0.18)]],
                dtype=torch.float32,
            ),
        )

        # Physical millisecond radii converted to sub-hop grid units (matches StreamingDelayTracker).
        sr_f = float(self.sample_rate)
        self.main_left_i = int(self.sub_grid)
        self.main_right_i = int(round(1.25 * self.sub_grid))
        self.main_win_i = self.main_left_i + self.main_right_i + 1
        main_left_g = float(self.main_left_i)
        main_right_g = float(self.main_right_i)
        self.main_mid_g = 0.5 * (main_right_g - main_left_g)
        self.main_hw_g = 0.5 * (main_right_g + main_left_g)
        self.early_span_i = int(max(4, round(0.0175 * sr_f / self.step_p)))
        early_span_g = float(self.early_span_i)
        self.early_mid_g = 0.5 * (early_span_g + 1.0)
        self.early_hw_g = 0.5 * (early_span_g - 1.0)
        self.rir_left_i = int(max(4, round(0.015 * sr_f / self.step_p)))
        self.rir_right_i = int(max(8, round(0.035 * sr_f / self.step_p)))
        rir_left_g = float(self.rir_left_i)
        rir_right_g = float(self.rir_right_i)
        self.rir_mid_g = 0.5 * (rir_right_g - rir_left_g)
        self.rir_hw_g = 0.5 * (rir_right_g + rir_left_g)
        self.surf_pad_l = max(self.main_left_i, self.early_span_i + 1)
        self.surf_pad_r = max(self.main_right_i, 1)
        # Single local window around raw_idx covering both early [r-early-1..r] and main [r-main_l..r+main_r].
        self.local_win_len = self.surf_pad_l + self.main_right_i + 1
        self.early_win_len = self.early_span_i + 2
        self.main_in_local_st = self.surf_pad_l - self.main_left_i
        self.early_in_local_st = self.surf_pad_l - self.early_span_i - 1
        self.short_hist_thresh = float(7 * self.sub_grid)
        self.short_grid_thresh = float(16 * self.sub_grid)
        self.min_valid_grid = float(2 * self.sub_grid)
        self.refined_radius_g = int(max(self.sub_grid, round(self.refined_radius * self.sub_grid)))
        prior_sigma_g = max(float(self.sub_grid), float(prior_sigma) * float(self.sub_grid))
        # Fold 1/(sqrt(2)*sigma) before squaring so FP16 never overflows on 1536^2 = 2.36M.
        self.inv_prior_scale_g = 1.0 / (math.sqrt(2.0) * prior_sigma_g)

        # Minimum causal active overlap frames inside a segment core to vote on a lag.
        min_core = min(ce - cs for _, _, cs, ce in self.bounds)
        self.min_vote_frames = float(max(2, min(6, min_core // 3)))
        self.global_min_vote = float(max(4, min(10, self.signal_length // 12)))
        vote_caps = [self.global_min_vote] + [self.min_vote_frames] * self.num_segments
        self.register_buffer('vote_caps', torch.tensor(vote_caps, dtype=torch.float32).reshape(1, self.num_segments + 1, 1))
        if self.batch == 1 and self.pre_echo_ratio < 1.0 and self.num_lags > 4:
            self.register_buffer('early_neg_f', torch.arange(-self.early_span_i, 0, dtype=torch.float32).reshape(1, -1))

        # FP16-safe epsilons & RMS activity gating (works both with caller peak and peak=None).
        self.level_target = level_target
        self.phat_eps = TDE_POWER_EPS
        self.phat_eps_sq = TDE_POWER_EPS * TDE_POWER_EPS
        self.conf_bias = TDE_POWER_EPS
        self.rms_floor = float((level_target if level_target is not None else 1.0) * (1e-5 ** 0.5))
        self.mic_rms_floor = self.rms_floor * 1.5
        self.mic_rms_ratio = float(self.mic_activity_ratio ** 0.5)

        # Stage-A mirror-symmetric half-grid analytic basis on [lo, lo + coarse_bands).
        sub_offsets = (torch.arange(self.sub_grid, dtype=torch.float32) - self.half_g_offset) * self.step_p
        ks_c = torch.arange(self.lo, self.lo + self.coarse_bands, dtype=torch.float32).reshape(-1, 1)
        win_c = torch.sin(
            math.pi * (torch.arange(self.coarse_bands, dtype=torch.float32) + 0.5) / float(self.coarse_bands)
        )
        win_c = (win_c / win_c.sum()).reshape(-1, 1)
        angles_c = (-2.0 * math.pi / float(self.nfft)) * (ks_c * sub_offsets.reshape(1, -1))
        wc = (win_c * torch.cos(angles_c)).transpose(0, 1)
        ws = (win_c * torch.sin(angles_c)).transpose(0, 1)
        self.register_buffer('coarse_cs_half', torch.cat([wc[:self.half_g], ws[:self.half_g]], dim=0))
        self.register_buffer('flip_half_g', torch.arange(self.half_g - 1, -1, -1, dtype=torch.int64))
        self.register_buffer('flip_lag_idx', torch.arange(self.num_lags - 1, -1, -1, dtype=torch.int64))
        self.register_buffer('grid_axis_f', torch.arange(self.total_grid, dtype=torch.float32).reshape(1, -1))

        # Mean-power selector per segment core + global column (operates on frame_pow = power.mean(dim=2),
        # keeping all entries FP16-normal instead of 1/(span*bands) subnormals).
        selector = torch.zeros(self.signal_length, self.num_segments + 1, dtype=torch.float32)
        for index, (_, _, core_start, core_end) in enumerate(self.bounds):
            selector[core_start:core_end, index] = 1.0
        selector[:, self.num_segments] = 1.0
        spans = selector.sum(dim=0, keepdim=True)
        self.register_buffer('mean_selector', selector / spans)

        if self.return_subhop:
            dom_sel = torch.zeros(self.num_segments, self.signal_length, dtype=torch.float32)
            for index, (_, _, core_start, core_end) in enumerate(self.bounds):
                dom_sel[index, core_start:core_end] = 1.0
            self.register_buffer('dom_selector', dom_sel)
            # Stage-B mirror-symmetric broadband analytic envelope basis over [-0.85*hop, +0.85*hop].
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
            self.fine_excl = float(max(3, round(24.0 * (sr_f / 16000.0) / self.fine_step)))
            self.fine_early_mid = 0.5 * (self.fine_excl + 1.0)
            self.fine_early_hw = 0.5 * (self.fine_excl - 1.0)
            f_angles_neg0 = (2.0 * math.pi / float(self.nfft)) * (ks * taus[:self.fine_half + 1].reshape(1, -1))
            fwc_neg0 = band_win * torch.cos(f_angles_neg0)
            fws_neg = band_win * torch.sin(f_angles_neg0[:, :-1])
            self.register_buffer('fine_cs_half', torch.cat([fwc_neg0, fws_neg], dim=1))
            self.register_buffer('flip_fine_half', torch.arange(self.fine_half - 1, -1, -1, dtype=torch.int64))
            self.register_buffer('fine_taus', taus)
            self.register_buffer('fine_axis_f', torch.arange(self.num_fine, dtype=torch.float32).reshape(1, -1))
            self.register_buffer('frame_idx', torch.arange(self.signal_length, dtype=torch.int32))

    def _project_surfaces(self, cc_all, valid_lag_all):
        """Project (M, Bc, 2, num_lags) correlations onto the smoothed sub-hop analytic envelope grid."""
        m_rows = cc_all.shape[0]
        cc_r, cc_i = cc_all.split(1, dim=2)
        ab = torch.matmul(
            self.coarse_cs_half,
            torch.cat([cc_r.reshape(m_rows, self.coarse_bands, self.num_lags),
                       cc_i.reshape(m_rows, self.coarse_bands, self.num_lags)], dim=2),
        )  # (M, sub_grid, 2 * num_lags)
        c_part, s_part = ab.split(self.half_g, dim=1)
        cr, ci = c_part.split(self.num_lags, dim=2)
        sr, si = s_part.split(self.num_lags, dim=2)
        z_r = torch.cat([cr + si, (cr - si).index_select(1, self.flip_half_g)], dim=1)
        z_i = torch.cat([ci - sr, (ci + sr).index_select(1, self.flip_half_g)], dim=1)
        # Single flip + mask on the scalar envelope instead of flipping z_r and z_i separately.
        env = torch.sqrt(z_r * z_r + z_i * z_i + self.phat_eps_sq).index_select(-1, self.flip_lag_idx)
        env = (env * valid_lag_all.unsqueeze(1)).transpose(1, 2).reshape(m_rows, self.total_grid)
        valid_grid = valid_lag_all.unsqueeze(-1).expand(m_rows, self.num_lags, self.sub_grid).reshape(m_rows, self.total_grid)
        surf = F.avg_pool1d(
            env.unsqueeze(1), self.smooth, stride=1, padding=self.smooth // 2, count_include_pad=False,
        ).reshape(m_rows, self.total_grid) * valid_grid
        return surf, valid_grid

    def _prep_grid_stats(self, valid_lag_all):
        """Precompute grid validity counts (16x smaller than valid_grid) and adaptive thresholds."""
        valid_cnt = torch.clamp(valid_lag_all.sum(dim=-1, keepdim=True) * float(self.sub_grid), min=float(self.sub_grid))
        th4 = self.thresh_pair.index_select(0, (valid_cnt[:, 0] < self.short_grid_thresh).to(torch.int64))
        has_min_grid = valid_cnt >= self.min_valid_grid
        return valid_cnt, th4, has_min_grid

    def _peak_stats_b1(self, surf, vg_pad, valid_cnt, fl_pair, sec_pair, has_min_grid):
        """Single-row peak detector using one unified Pad, one local window Slice, and 2-slice RIR."""
        dtype = surf.dtype
        raw_val, raw_idx = surf.max(dim=-1, keepdim=True)
        r_i = raw_idx.squeeze()

        surf_sum = surf.sum(dim=-1, keepdim=True)
        surf_p = F.pad(surf, (self.surf_pad_l, self.surf_pad_r), value=0.0)
        local_win = surf_p[:, r_i:r_i + self.local_win_len]
        main_sum = local_win[:, self.main_in_local_st:self.main_in_local_st + self.main_win_i].sum(dim=-1, keepdim=True)
        bg_cnt = valid_cnt - vg_pad[:, r_i:r_i + self.main_win_i].sum(dim=-1, keepdim=True)
        short_hist = (valid_cnt < self.short_hist_thresh) & (bg_cnt >= float(self.sub_grid))
        floor = torch.where(
            short_hist,
            (surf_sum - main_sum) / torch.clamp(bg_cnt, min=float(self.sub_grid)),
            surf_sum / valid_cnt,
        )

        if self.pre_echo_ratio < 1.0 and self.num_lags > 4:
            win = local_win[:, self.early_in_local_st:self.early_in_local_st + self.early_win_len]
            mid = win[:, 1:-1]
            is_loc = mid >= F.max_pool1d(win.unsqueeze(1), 3, stride=1, padding=0).squeeze(1)
            early_thresh = torch.maximum(raw_val * self.pre_echo_ratio, floor * 3.35 + self.conf_bias)
            early = is_loc & ((raw_idx.to(dtype) + self.early_neg_f) >= 0.0) & (mid >= early_thresh)
            cand_off = torch.where(early, self.early_neg_f, 0.0).amin(dim=-1, keepdim=True).to(torch.int64)
            peak_idx = raw_idx + cand_off
            peak_val = surf.gather(-1, peak_idx)
        else:
            peak_idx, peak_val = raw_idx, raw_val

        p_i = peak_idx.squeeze()
        left_end = torch.clamp(p_i + (self.surf_pad_l - self.rir_left_i), min=1)
        right_start = torch.clamp(p_i + (self.surf_pad_l + self.rir_right_i + 1), max=self.surf_pad_l + self.total_grid)
        second_val = torch.maximum(
            surf_p[:, :left_end].amax(dim=-1, keepdim=True),
            surf_p[:, right_start:].amax(dim=-1, keepdim=True),
        )

        ok_pair = (
            has_min_grid
            & (peak_val > floor * fl_pair + self.conf_bias)
            & (peak_val > second_val * sec_pair + self.conf_bias)
        )
        coarse, refined = ok_pair.split(1, dim=-1)
        return peak_idx, coarse, refined

    def _peak_stats(self, surf, valid_grid, valid_cnt, fl_pair, sec_pair, has_min_grid):
        """RTAEC coherent analytic peak detection with RIR onset preference and RIR-tail exclusion."""
        dtype = surf.dtype
        raw_val, raw_idx = surf.max(dim=-1, keepdim=True)
        g_f = self.grid_axis_f
        r_f = raw_idx.to(dtype)
        outside_main_f = ((g_f - (r_f + self.main_mid_g)).abs() > self.main_hw_g).to(dtype)
        bg_cnt = (valid_grid * outside_main_f).sum(dim=-1, keepdim=True)
        short_hist = (valid_cnt < self.short_hist_thresh) & (bg_cnt >= float(self.sub_grid))
        floor = torch.where(
            short_hist,
            (surf * outside_main_f).sum(dim=-1, keepdim=True) / torch.clamp(bg_cnt, min=float(self.sub_grid)),
            surf.sum(dim=-1, keepdim=True) / valid_cnt,
        )

        if self.pre_echo_ratio < 1.0 and self.num_lags > 4:
            is_loc = surf >= F.max_pool1d(surf.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
            early_thresh = torch.maximum(raw_val * self.pre_echo_ratio, floor * 3.35 + self.conf_bias)
            in_early = (g_f - (r_f - self.early_mid_g)).abs() <= self.early_hw_g
            early = is_loc & in_early & (surf >= early_thresh)
            peak_idx = torch.where(early, g_f, r_f).amin(dim=-1, keepdim=True).to(torch.int64)
            peak_val = surf.gather(-1, peak_idx)
        else:
            peak_idx, peak_val = raw_idx, raw_val

        outside_rir = (g_f - (peak_idx.to(dtype) + self.rir_mid_g)).abs() > self.rir_hw_g
        second_val = torch.where(outside_rir, surf, 0.0).amax(dim=-1, keepdim=True)

        ok_pair = (
            has_min_grid
            & (peak_val > floor * fl_pair + self.conf_bias)
            & (peak_val > second_val * sec_pair + self.conf_bias)
        )
        coarse, refined = ok_pair.split(1, dim=-1)
        return peak_idx, coarse, refined

    def _fine_envelope(self, vec2):
        """Mirror-symmetric broadband complex analytic envelope (polarity- & phase-invariant)."""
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
            torch.clamp(torch.cat([sq_neg, sq_zero, sq_pos], dim=-1), min=0.0) + self.phat_eps_sq
        )

    def _decode_grid_peaks(self, peak_idx, dtype):
        """Decode sub-hop grid index into (integer_lag, local_sub_offset in (-hop/2, +hop/2))."""
        lag_i64 = torch.div(peak_idx, self.sub_grid, rounding_mode='floor')
        sub_bin = (peak_idx - lag_i64 * self.sub_grid).to(dtype)
        sub_off = (sub_bin - self.half_g_offset) * self.step_p
        sub_off = torch.where(lag_i64 == 0, torch.clamp(sub_off, min=0.0), sub_off)
        sub_off = torch.where(lag_i64 == self.num_lags - 1, torch.clamp(sub_off, max=0.0), sub_off)
        return lag_i64.to(torch.int32), sub_off

    def _refine_subhop_one(self, mic_norm_row, far_norm_pad_row, mic_act_row,
                           seg_lags_row, seg_sub_row, seg_far_w,
                           global_lag_b, global_sub_b, global_ok_b, seen_last):
        """Stage-B broadband analytic envelope + parabolic sub-sample refinement for one batch row."""
        dtype = mic_norm_row.dtype
        lag_compat = ((seg_lags_row.unsqueeze(1) - seg_lags_row.unsqueeze(0)).abs() <= 1).to(dtype)
        consensus = torch.matmul(seg_far_w.reshape(1, self.num_segments), lag_compat).reshape(self.num_segments)
        maj_idx = consensus.argmax().unsqueeze(0)
        maj_lag = seg_lags_row.gather(0, maj_idx)[0]
        maj_sub = seg_sub_row.gather(0, maj_idx)[0]
        dom_lag = torch.where(global_ok_b, global_lag_b, maj_lag)
        dom_coarse_sub = torch.where(global_ok_b, global_sub_b, maj_sub)

        valid_f = (self.frame_idx >= dom_lag).to(dtype).reshape(1, -1)
        seg_match = ((seg_lags_row - dom_lag).abs() <= 1).to(dtype).reshape(1, self.num_segments)
        same_dom = torch.matmul(seg_match, self.dom_selector)
        frame_w = valid_f * same_dom * mic_act_row.reshape(1, -1)

        # Zero-gather contiguous slice instead of index_select over (2, bands, T).
        far_start = torch.clamp((self.num_lags - 1) - dom_lag.to(torch.int64), 0, self.num_lags - 1)
        f_aln = far_norm_pad_row[:, :, far_start:far_start + self.signal_length]
        m_v = mic_norm_row * frame_w.unsqueeze(0)
        m0, m1 = m_v[0], m_v[1]
        fa0, fa1 = f_aln[0], f_aln[1]
        gr = (m0 * fa0 + m1 * fa1).sum(dim=-1)
        gi = (m1 * fa0 - m0 * fa1).sum(dim=-1)
        g_norm = torch.stack([gr, gi], dim=0) * torch.rsqrt(gr * gr + gi * gi + self.phat_eps)

        fine_cc = self._fine_envelope(g_norm)
        f_val, f_idx = fine_cc.max(dim=-1)
        floc = fine_cc >= F.max_pool1d(fine_cc.unsqueeze(1), 3, stride=1, padding=1).squeeze(1)
        f_idx_f = f_idx.to(dtype).unsqueeze(-1)
        in_fearly = (self.fine_axis_f - (f_idx_f - self.fine_early_mid)).abs() <= self.fine_early_hw
        fearly = floc & in_fearly & (fine_cc >= f_val.unsqueeze(-1) * 0.80)
        f_idx = torch.where(fearly, self.fine_axis_f, f_idx_f).amin(dim=-1).to(torch.int64)
        f_idx_2d = f_idx.unsqueeze(-1)
        f_val = fine_cc.gather(-1, f_idx_2d)[:, 0]

        f_dist = (self.fine_axis_f - f_idx.to(dtype).unsqueeze(-1)).abs()
        f_sec = torch.where(f_dist > self.fine_excl, fine_cc, 0.0).amax(dim=-1)

        ym1 = fine_cc.gather(-1, torch.clamp(f_idx_2d - 1, min=0))[:, 0]
        yp1 = fine_cc.gather(-1, torch.clamp(f_idx_2d + 1, max=self.num_fine - 1))[:, 0]
        denom = ym1 - 2.0 * f_val + yp1
        frac = torch.where(
            (f_idx > 0) & (f_idx < self.num_fine - 1) & (denom < -self.phat_eps),
            0.5 * (ym1 - yp1) / torch.clamp(denom, max=-self.phat_eps),
            0.0,
        )
        tau_sub = (self.fine_taus.gather(0, f_idx) + torch.clamp(frac, -0.5, 0.5) * self.fine_step)[0]

        fine_rms = torch.sqrt(fine_cc.square().mean() + self.phat_eps)
        f_val_s, f_sec_s = f_val[0], f_sec[0]
        fine_ok = (
            seen_last
            & (frame_w.sum() > 4.0)
            & (f_val_s > 2.15 * fine_rms)
            & (f_val_s > 1.16 * f_sec_s)
        )

        # Keep tau_rel strictly local in [-0.85*hop, +0.85*hop] for exact FP16 precision up to 950 ms.
        hop_f = float(self.hop_length)
        tau_rel = torch.where(fine_ok, tau_sub, dom_coarse_sub)
        tau_rel = torch.where(tau_rel.abs() < 0.5, torch.zeros_like(tau_rel), tau_rel)
        d_hop = torch.floor(tau_rel * self.inv_hop_f)
        raw_floor_lag = dom_lag + d_hop.to(torch.int32)
        in_bounds = seen_last & (raw_floor_lag >= 0) & (raw_floor_lag < self.num_lags - 1)
        at_max_exact = seen_last & (raw_floor_lag == self.num_lags - 1) & (tau_rel <= 0.0)
        dom_floor_lag = torch.where(
            seen_last, torch.clamp(raw_floor_lag, 0, self.num_lags - 1), torch.zeros_like(dom_lag)
        )
        subhop_raw = torch.clamp(tau_rel - d_hop * hop_f, 0.0, hop_f)
        subhop_shift = torch.where(in_bounds | at_max_exact, subhop_raw, torch.zeros_like(subhop_raw))
        if self.residual_delay > 0:
            subhop_shift = torch.where(
                dom_floor_lag >= self.residual_delay, subhop_shift, torch.zeros_like(subhop_shift)
            )

        # Optimal non-dominant integer lag given global subhop_shift (<= 0.5 hop error on jumps).
        non_dom_lag = torch.clamp(
            seg_lags_row + torch.round((seg_sub_row - subhop_shift) * self.inv_hop_f).to(torch.int32),
            0, self.num_lags - 1,
        )
        near_dom = (seg_lags_row - dom_lag).abs() <= 1
        unified_row = torch.where(near_dom, dom_floor_lag, non_dom_lag)

        if self.target_lag != 0:
            shifted_floor = dom_floor_lag + self.target_lag
            if self.target_lag < 0:
                subhop_shift = torch.where(shifted_floor >= 0, subhop_shift, torch.zeros_like(subhop_shift))
            else:
                subhop_shift = torch.where(shifted_floor < self.num_lags - 1, subhop_shift, torch.zeros_like(subhop_shift))
            unified_row = torch.clamp(unified_row + self.target_lag, 0, self.num_lags - 1)
        return unified_row, subhop_shift

    def forward(self, mix_comp, far_comp, peak=None):
        batch = self.batch
        band = torch.cat(
            [mix_comp[:, :, self.lo:self.hi, :], far_comp[:, :, self.lo:self.hi, :]], dim=0
        )
        dtype = band.dtype

        # Keep internal GCC-PHAT arithmetic strictly FP16-safe even when callers pass unnormalized spectra.
        if peak is None or self.level_target is None:
            row_peak = torch.clamp(band.abs().amax(dim=(1, 2, 3), keepdim=True), min=TDE_POWER_EPS)
            band_n = band * (1.0 / row_peak)
            rms_scale = row_peak.reshape(2 * batch, 1)
        else:
            band_n = band
            rms_scale = peak.reshape(2 * batch, 1)

        power = band_n.square().sum(dim=1, keepdim=True)  # (2*batch, 1, bands, T)

        # Reuse frame_pow for both frame_rms and span_rms (eliminates redundant ReduceSum & FP16 subnormals).
        frame_pow = power.mean(dim=2)  # (2*batch, 1, T)
        frame_rms = torch.sqrt(frame_pow) * rms_scale.unsqueeze(-1)
        mic_f_rms, far_f_rms = frame_rms.split(batch, dim=0)
        span_rms = torch.sqrt(torch.matmul(frame_pow.reshape(2 * batch, self.signal_length), self.mean_selector)) * rms_scale
        mic_span_rms, far_span_rms = span_rms.split(batch, dim=0)
        far_block_rms = far_span_rms[:, self.num_segments:self.num_segments + 1].unsqueeze(-1)
        far_any_active = far_block_rms > self.rms_floor
        mic_act = (
            far_any_active
            & (mic_f_rms > self.mic_rms_floor)
            & (mic_f_rms > far_block_rms * self.mic_rms_ratio)
        ).to(dtype)  # (batch, 1, T)
        far_act = (far_f_rms > self.rms_floor * 0.5).to(dtype)  # (batch, 1, T)

        active_mat = (
            (far_span_rms > self.rms_floor)
            & (mic_span_rms > self.mic_rms_floor)
            & (mic_span_rms > far_span_rms * self.mic_rms_ratio)
        )  # (batch, S + 1)

        # SNR-gated + spectral-onset-weighted PHAT normalization.
        prev_pow = F.pad(power[..., :-1], (1, 0))
        flux = torch.clamp(power - prev_pow, min=0.0) * torch.rsqrt(power + prev_pow + self.phat_eps)
        bin_mean = power.mean(dim=-1, keepdim=True)
        phat_gain = (
            torch.sqrt(power)
            * torch.rsqrt(power + self.phat_eps)
            * torch.rsqrt(power + 0.05 * bin_mean + self.phat_eps)
            * (1.0 + 0.45 * flux)
        )
        normalized = band_n * phat_gain
        mic_norm, far_norm = normalized.split(batch, dim=0)
        bc = self.coarse_bands
        if not self.return_subhop:
            far_norm = far_norm[:, :, :bc, :]
        far_norm = far_norm * far_act.unsqueeze(1)
        far_padded = F.pad(far_norm, (self.num_lags - 1, 0))

        # Stage A: low-band coherent complex correlations + causal active-frame overlap counts.
        groups = batch * bc
        mic_c = mic_norm[:, :, :bc, :] * mic_act.unsqueeze(1)
        mr_c, mi_c = mic_c.split(1, dim=1)
        filt_full = torch.stack(
            [mic_c, torch.cat([mi_c, -mr_c], dim=1)], dim=3
        ).permute(0, 2, 3, 1, 4).reshape(2 * groups, 2, self.signal_length)
        far_inter_full = far_padded[:, :, :bc, :].transpose(1, 2).reshape(
            1, 2 * groups, self.signal_length + self.num_lags - 1
        )
        far_act_row = F.pad(far_act, (self.num_lags - 1, 0)).reshape(1, batch, -1)

        seg_cc_list = []
        seg_ovlp_rev_list = []
        seg_act_list = []
        for _, _, core_start, core_end in self.bounds:
            cc_s = F.conv1d(
                far_inter_full[..., core_start:core_end + self.num_lags - 1],
                filt_full[..., core_start:core_end],
                groups=groups,
            ).reshape(batch, bc, 2, self.num_lags)
            m_act_s = mic_act[..., core_start:core_end]
            seg_act_list.append(m_act_s.sum(dim=-1))  # (batch, 1)
            seg_ovlp_rev_list.append(F.conv1d(
                far_act_row[..., core_start:core_end + self.num_lags - 1],
                m_act_s.reshape(batch, 1, -1),
                groups=batch,
            ).reshape(batch, self.num_lags))
            seg_cc_list.append(cc_s)

        seg_cc_stack = torch.stack(seg_cc_list, dim=1)           # (batch, S, bc, 2, L)
        seg_ovlp_rev_stack = torch.stack(seg_ovlp_rev_list, dim=1)  # (batch, S, L)
        seg_act_stack = torch.stack(seg_act_list, dim=1)         # (batch, S, 1)

        raw_cc_all = torch.cat([seg_cc_stack.sum(dim=1, keepdim=True), seg_cc_stack], dim=1)
        ovlp_rev_all = torch.cat([seg_ovlp_rev_stack.sum(dim=1, keepdim=True), seg_ovlp_rev_stack], dim=1)
        act_all = torch.cat([seg_act_stack.sum(dim=1, keepdim=True), seg_act_stack], dim=1)  # (batch, S+1, 1)

        # Single batched normalization & single flip_lag_idx across all S+1 rows (and clamp min=1.0 on global too).
        cc_all = (raw_cc_all * (1.0 / torch.clamp(act_all, min=1.0)).unsqueeze(-1).unsqueeze(-1)).reshape(
            batch * (self.num_segments + 1), bc, 2, self.num_lags
        )
        ovlp_all = ovlp_rev_all.index_select(-1, self.flip_lag_idx)
        min_ovlp = torch.clamp(torch.minimum(torch.minimum(act_all, self.vote_caps), 0.50 * act_all), min=1.0)
        valid_lag_all = (ovlp_all >= min_ovlp).to(dtype).reshape(batch * (self.num_segments + 1), self.num_lags)

        surf_all, valid_grid_all = self._project_surfaces(cc_all, valid_lag_all)
        vcnt_all, th4_all, has_min_all = self._prep_grid_stats(valid_lag_all)
        fl_pair_all, sec_pair_all = th4_all.split(2, dim=-1)
        pk_all, coarse_all, _ = self._peak_stats(
            surf_all, valid_grid_all, vcnt_all, fl_pair_all, sec_pair_all, has_min_all
        )

        # Split along the row axis (zero Squeeze/Gather ops for batch==1).
        if batch == 1:
            surfs = surf_all.split(1, dim=0)
            vg_pad_all = F.pad(valid_grid_all, (self.main_left_i, self.main_right_i), value=0.0)
            vgrids = vg_pad_all.split(1, dim=0)
            vcnts = vcnt_all.split(1, dim=0)
            fl_pairs = fl_pair_all.split(1, dim=0)
            sec_pairs = sec_pair_all.split(1, dim=0)
            has_mins = has_min_all.split(1, dim=0)
        else:
            surfs = surf_all.reshape(batch, self.num_segments + 1, self.total_grid).unbind(dim=1)
            vgrids = valid_grid_all.reshape(batch, self.num_segments + 1, self.total_grid).unbind(dim=1)
            vcnts = vcnt_all.reshape(batch, self.num_segments + 1, 1).unbind(dim=1)
            fl_pairs = fl_pair_all.reshape(batch, self.num_segments + 1, 2).unbind(dim=1)
            sec_pairs = sec_pair_all.reshape(batch, self.num_segments + 1, 2).unbind(dim=1)
            has_mins = has_min_all.reshape(batch, self.num_segments + 1, 1).unbind(dim=1)
        pk_b = pk_all.reshape(batch, self.num_segments + 1)
        coarse_b = coarse_all.reshape(batch, self.num_segments + 1)

        # Precompute bilateral neighbour consensus once across all segments before the loop.
        global_peak, seg_pk = pk_b.split([1, self.num_segments], dim=1)
        global_coarse, seg_coarse = coarse_b.split([1, self.num_segments], dim=1)
        seg_act, global_act_m = active_mat.split([self.num_segments, 1], dim=1)
        if self.num_segments > 1:
            adj_ok = (
                seg_act[:, :-1] & seg_act[:, 1:]
                & seg_coarse[:, :-1] & seg_coarse[:, 1:]
                & ((seg_pk[:, 1:] - seg_pk[:, :-1]).abs() <= self.refined_radius_g)
            )
            bilateral_mat = F.pad(adj_ok, (1, 0), value=False) | F.pad(adj_ok, (0, 1), value=False)
        else:
            bilateral_mat = torch.zeros_like(seg_act)

        # Keep all per-segment loop scalars uniformly (batch, 1) to eliminate Squeeze/Reshape churn.
        seg_pks = seg_pk.split(1, dim=1)
        seg_acts = seg_act.split(1, dim=1)
        bilaterals = bilateral_mat.split(1, dim=1)
        global_trusted = global_coarse & global_act_m

        previous = torch.where(global_trusted, global_peak, torch.zeros_like(global_peak))
        has_trusted = global_trusted
        peaks = []
        seen = []
        peak_fn = self._peak_stats_b1 if batch == 1 else self._peak_stats
        for index in range(self.num_segments):
            surface = surfs[index + 1]
            vgrid = vgrids[index + 1]
            cand_pk = seg_pks[index]
            act_cand = seg_acts[index]
            bilateral_ok = bilaterals[index]

            if self.prior_weight > 0.0:
                distance = ((self.grid_axis_f - previous.to(dtype)) * self.inv_prior_scale_g).square()
                w_p = (has_trusted & (~bilateral_ok)).to(dtype) * self.prior_weight
                surface = surface * ((1.0 - w_p) + w_p * torch.exp(-distance))

            peak_index, coarse, refined = peak_fn(
                surface, vgrid, vcnts[index + 1],
                fl_pairs[index + 1], sec_pairs[index + 1],
                has_mins[index + 1],
            )
            small_move = (peak_index - previous).abs() <= self.refined_radius_g
            refined_accept = refined if index == 0 else refined & small_move
            global_support = global_trusted & ((peak_index - global_peak).abs() <= self.refined_radius_g)
            accept = (act_cand & (refined_accept | (coarse & global_support))) | bilateral_ok
            chosen = torch.where(bilateral_ok & (~small_move), cand_pk, peak_index)
            previous = torch.where(accept, chosen, previous)
            has_trusted = has_trusted | accept
            peaks.append(previous)
            seen.append(has_trusted)

        if self.backfill:
            for index in range(self.num_segments - 2, -1, -1):
                peaks[index] = torch.where(seen[index], peaks[index], peaks[index + 1])
                seen[index] = seen[index] | seen[index + 1]

        peaks_mat = torch.cat(peaks, dim=1)  # (batch, num_segments)
        seen_mat = torch.cat(seen, dim=1)
        lags_raw, sub_raw = self._decode_grid_peaks(peaks_mat, dtype)
        lags_mat = torch.where(seen_mat, lags_raw, torch.zeros_like(lags_raw))
        sub_mat = torch.where(seen_mat, sub_raw, torch.zeros_like(sub_raw))

        if not self.return_subhop:
            if self.target_lag != 0:
                lags_mat = torch.clamp(lags_mat + self.target_lag, 0, self.num_lags - 1)
            return [lags_mat[:, s] for s in range(self.num_segments)]

        # Stage B: whole-block broadband analytic envelope + parabolic sub-sample refinement
        # runs at physical unshifted lags; target_lag is applied cleanly afterward.
        far_seg_w = far_span_rms[:, :self.num_segments] + self.phat_eps
        global_lag_vec, global_sub_vec = self._decode_grid_peaks(global_peak[:, 0], dtype)
        global_trusted_1d = global_trusted[:, 0]
        seen_last_1d = seen[-1][:, 0]

        unified_rows = []
        subhop_rows = []
        for b_idx in range(batch):
            u_row, sub_b = self._refine_subhop_one(
                mic_norm[b_idx],
                far_padded[b_idx],
                mic_act[b_idx, 0],
                lags_mat[b_idx],
                sub_mat[b_idx],
                far_seg_w[b_idx],
                global_lag_vec[b_idx],
                global_sub_vec[b_idx],
                global_trusted_1d[b_idx],
                seen_last_1d[b_idx],
            )
            unified_rows.append(u_row)
            subhop_rows.append(sub_b)
        unified_mat = torch.stack(unified_rows, dim=0)
        subhop_vec = torch.stack(subhop_rows, dim=0)
        return [unified_mat[:, s] for s in range(self.num_segments)], subhop_vec


class SubHopWaveformAligner(nn.Module):
    """
    Causal global fractional-sample waveform delay via contiguous `Slice` + 4-tap Hermite
    cubic `Conv1d` (zero `[L]` index buffers, zero `Gather` ops, zero Doppler warping).
    """
    def __init__(self, audio_length, max_shift=160, batch=1):
        super().__init__()
        self.audio_length = int(audio_length)
        self.pad_left = int(max_shift) + 4
        self.batch = int(batch)

    def _shift_one(self, row, shift_scalar):
        i0_f = torch.floor(shift_scalar)
        i0 = i0_f.to(torch.int64)
        frac = shift_scalar - i0_f
        f2 = frac * frac
        f3 = f2 * frac
        w_y0 = -0.5 * frac + f2 - 0.5 * f3
        w_y1 = 1.0 - 2.5 * f2 + 1.5 * f3
        w_y2 = 0.5 * frac + 2.0 * f2 - 1.5 * f3
        w_y3 = -0.5 * f2 + 0.5 * f3
        kernel = torch.stack([w_y3, w_y2, w_y1, w_y0]).unsqueeze(0).unsqueeze(0)
        padded = F.pad(row, (self.pad_left, 2))
        start = torch.clamp(self.pad_left - i0 - 2, 0, self.pad_left - 2)
        window = padded[:, :, start:start + self.audio_length + 3]
        return F.conv1d(window, kernel)

    def forward(self, audio, subhop_shift):
        if self.batch == 1:
            return self._shift_one(audio, subhop_shift[0])
        parts = [self._shift_one(audio[b:b + 1], subhop_shift[b]) for b in range(self.batch)]
        return torch.cat(parts, dim=0)


class DelayWarp(nn.Module):
    """
    Shift a far-end spectrum by the per-segment lags of `BulkDelayAlign`.

    Each segment reads the reference via a zero-gather contiguous `Slice` at its own
    constant lag, and neighbouring segments are joined only across their short overlap
    ramp (`cur + (next - cur) * w`) with zero full-frame zero-padding or full-frame
    additions. `residual_delay` frames of the natural delay are kept, so the aligned
    reference still leads the echo slightly instead of being advanced past it; it never
    advances an unaligned (lag 0) reference.
    """
    def __init__(self, num_lags, signal_length, num_segments, crossfade, residual_delay=0, batch=1):
        super().__init__()
        self.pad_left = int(num_lags) - 1
        self.signal_length = int(signal_length)
        self.residual_delay = int(residual_delay)
        self.batch = int(batch)
        profile = _crossfade_profile(self.signal_length, num_segments, crossfade)
        self.bounds = []
        for index in range(num_segments):
            support = torch.nonzero(profile[index] > 0.0).reshape(-1)
            self.bounds.append((int(support[0]), int(support[-1]) + 1))

        self._pairwise_overlap = all(
            self.bounds[i + 2][0] >= self.bounds[i][1] for i in range(len(self.bounds) - 2)
        )
        # Share identical ramp buffers so the ONNX exporter emits zero duplicate/Identity aliases.
        ramp_lookup = {}
        if self._pairwise_overlap:
            self.ov_ramp_names = []
            for index in range(num_segments - 1):
                ov_st = self.bounds[index + 1][0]
                ov_en = self.bounds[index][1]
                if ov_en > ov_st:
                    w = profile[index + 1, ov_st:ov_en].reshape(1, 1, ov_en - ov_st)
                    key = tuple(w.reshape(-1).tolist())
                    if key not in ramp_lookup:
                        ramp_lookup[key] = f'ov_ramp_{index}'
                        self.register_buffer(ramp_lookup[key], w)
                    self.ov_ramp_names.append(ramp_lookup[key])
                else:
                    self.ov_ramp_names.append(None)
        else:
            self.blend_names = []
            for index, (start, end) in enumerate(self.bounds):
                blend = profile[index, start:end].reshape(1, 1, end - start)
                key = tuple(blend.reshape(-1).tolist())
                if key not in ramp_lookup:
                    ramp_lookup[key] = f'blend_{index}'
                    self.register_buffer(ramp_lookup[key], blend)
                self.blend_names.append(ramp_lookup[key])

    def _slice_seg(self, padded, start, end, shift):
        span = end - start
        base = start + self.pad_left
        if self.batch == 1:
            s = torch.clamp(base - shift.squeeze(0).to(torch.int64), 0, base)
            return padded[:, :, s:s + span]
        rows = [
            padded[b:b + 1, :, torch.clamp(base - shift[b].to(torch.int64), 0, base):
                   torch.clamp(base - shift[b].to(torch.int64), 0, base) + span]
            for b in range(self.batch)
        ]
        return torch.cat(rows, dim=0)

    def forward(self, far_comp, lags):
        shape = far_comp.shape
        frames = self.signal_length
        rows = shape[1] * shape[2]
        padded = F.pad(far_comp, (self.pad_left, 0)).reshape(self.batch, rows, frames + self.pad_left)
        pieces = []
        for index, (start, end) in enumerate(self.bounds):
            shift = lags[index]
            if self.residual_delay > 0:
                shift = torch.clamp(shift - self.residual_delay, min=0)
            pieces.append(self._slice_seg(padded, start, end, shift))

        if self._pairwise_overlap:
            chunks = []
            num_seg = len(self.bounds)
            prev_ov_in = None
            for index in range(num_seg):
                sup_st, sup_en = self.bounds[index]
                ov_in = (self.bounds[index - 1][1] - sup_st) if index > 0 else 0
                ov_out = (sup_en - self.bounds[index + 1][0]) if index + 1 < num_seg else 0
                mid_len = (sup_en - sup_st) - ov_in - ov_out
                sizes = [s for s in (ov_in, mid_len, ov_out) if s > 0]
                parts = pieces[index].split(sizes, dim=-1) if len(sizes) > 1 else (pieces[index],)
                p_idx = 0
                if ov_in > 0:
                    w = getattr(self, self.ov_ramp_names[index - 1])
                    chunks.append(prev_ov_in + (parts[p_idx] - prev_ov_in) * w)
                    p_idx += 1
                if mid_len > 0:
                    chunks.append(parts[p_idx])
                    p_idx += 1
                if ov_out > 0:
                    prev_ov_in = parts[p_idx]
            total = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
            return total.reshape(shape)

        total = None
        for index, (start, end) in enumerate(self.bounds):
            part = F.pad(pieces[index] * getattr(self, self.blend_names[index]), (start, frames - end))
            total = part if total is None else total + part
        return total.reshape(shape)


class DynamicDelayAlign(nn.Module):
    """
    Estimate per-segment near/far bulk delay and sub-sample fractional shift, and
    optionally align the far-end waveform (sub-hop) and spectrum (integer per-segment).

    The tracker settings are RTAEC's, converted from physical units to this STFT grid.
    """
    def __init__(self, nfft, hop_length, sample_rate, signal_length, batch=1,
                 residual_delay=0, num_lags=None, estimate_only=False, crossfade=None,
                 return_subhop=False, audio_length=None, **tracker_overrides):
        super().__init__()
        frame_seconds = hop_length / sample_rate
        bin_hz = sample_rate / nfft
        freq_bins = nfft // 2 + 1
        if num_lags is None:
            num_lags = int(MAX_DELAY_SECONDS / frame_seconds + 1e-9) + 1
        radius = max(1, round(TDE_RADIUS_SECONDS / frame_seconds))
        tracker_args = dict(
            target_lag=0,
            lo=max(2, round(TDE_BAND_LO_HZ / bin_hz)),
            hi=min(freq_bins, round(TDE_BAND_HI_HZ / bin_hz)),
            num_segments=max(1, min(8, round(signal_length * frame_seconds / SEGMENT_SECONDS))),
            overlap=max(1, round(SEGMENT_OVERLAP_SECONDS / frame_seconds)),
            prior_sigma=TDE_PRIOR_SIGMA_SECONDS / frame_seconds,
            peak_exclusion=radius,
            refined_radius=radius,
            return_subhop=return_subhop,
            nfft=nfft,
            hop_length=hop_length,
            sample_rate=sample_rate,
            residual_delay=residual_delay,
        )
        tracker_args.update(tracker_overrides)
        self.num_lags = num_lags
        self.num_segments = tracker_args['num_segments']
        self.estimate_only = estimate_only
        self.return_subhop = return_subhop
        self.tracker = BulkDelayAlign(
            num_lags=num_lags, freq_bins=freq_bins, signal_length=signal_length,
            batch=batch, **tracker_args,
        )
        if return_subhop and audio_length is not None:
            self.subhop_aligner = SubHopWaveformAligner(
                audio_length, max_shift=hop_length, batch=batch
            )
        else:
            self.subhop_aligner = None
        # Estimate-only callers (RTAEC) consume per-segment lags instead of a warped reference.
        if not estimate_only:
            self.warp = DelayWarp(
                num_lags=num_lags,
                signal_length=signal_length,
                num_segments=self.num_segments,
                crossfade=crossfade or max(2, round(SEGMENT_CROSSFADE_SECONDS / frame_seconds)),
                residual_delay=residual_delay,
                batch=batch,
            )

    def estimate(self, mix_comp, far_comp, peak=None):
        """Run Stage A (+ Stage B when `return_subhop=True`) without warping."""
        return self.tracker(mix_comp, far_comp, peak)

    def align_waveform(self, far_wav, subhop_shift):
        """Apply global fractional-sample waveform delay via Hermite cubic Conv1d."""
        if self.subhop_aligner is None:
            raise RuntimeError("Sub-hop waveform alignment requires return_subhop=True and audio_length.")
        return self.subhop_aligner(far_wav, subhop_shift)

    def forward(self, mix_comp, far_comp, peak=None):
        result = self.tracker(mix_comp, far_comp, peak)
        if self.estimate_only:
            return result
        lags = result[0] if self.return_subhop else result
        return self.warp(far_comp, lags)
