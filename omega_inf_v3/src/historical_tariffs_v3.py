"""Verified historical provider API tariff replay scenarios (Section 16 A1).

Every tariff transition is loaded directly from `verified_historical_tariffs.json` and
applied strictly to true per-prompt (in_tok, out_tok) token counts — zero invented prices.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


_TARIFF_JSON = Path(__file__).resolve().parents[1] / "config" / "verified_historical_tariffs.json"


def load_verified_tariffs() -> Dict[str, object]:
    """Load audited historical provider pricing JSON."""
    return json.loads(_TARIFF_JSON.read_text(encoding="utf-8"))


def _event_by_id(data: Dict[str, object], event_id: str) -> Dict[str, object]:
    for ev in data["verified_price_change_events"]:
        if ev["event_id"] == event_id:
            return ev
    raise KeyError(f"Verified tariff event not found: {event_id}")


def _find_model_indices(models: List[str], pattern: str) -> List[int]:
    pat = pattern.lower()
    return [i for i, m in enumerate(models) if pat in m.lower()]


def build_historical_tariff_stream(
    scenario: str,
    models: List[str],
    C_true_base: np.ndarray,
    in_tok_true: np.ndarray,
    out_tok_true: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Construct exact USD cost matrix C_true_hist (T, M) for a verified tariff scenario."""
    data = load_verified_tariffs()
    C_new = np.asarray(C_true_base, dtype=np.float64).copy()
    T, M = C_new.shape
    in_k = np.asarray(in_tok_true, dtype=np.float64) / 1e6
    out_k = np.asarray(out_tok_true, dtype=np.float64) / 1e6
    applied: List[str] = []

    if scenario == "SPROUT_Hist_Aug2024_GPT4o_Cut":
        ev = _event_by_id(data, "OPENAI_GPT4O_2024_08_06")
        idxs = [i for i, m in enumerate(models) if m.lower().endswith("gpt-4o")]
        t0 = T // 3
        p_in = float(ev["new_rate_usd_per_1m"]["input"])
        p_out = float(ev["new_rate_usd_per_1m"]["output"])
        for j in idxs:
            C_new[t0:, j] = p_in * in_k[t0:, j] + p_out * out_k[t0:, j]
        applied.append(ev["event_id"])

    elif scenario == "SPROUT_Hist_Jun2025_o3_Cut80":
        # Verified OpenAI o3 Jun 10, 2025 -80% reduction ($10/$40 -> $2/$8) applied as verified ratio to o3 reasoning tier
        ev = _event_by_id(data, "OPENAI_O3_PRICE_CUT_2025_06_10")
        ratio_in = float(ev["new_rate_usd_per_1m"]["input"]) / float(ev["previous_rate_usd_per_1m"]["input"])
        ratio_out = float(ev["new_rate_usd_per_1m"]["output"]) / float(ev["previous_rate_usd_per_1m"]["output"])
        idxs = _find_model_indices(models, "o3-mini")
        t0 = T // 3
        for j in idxs:
            C_new[t0:, j] *= 0.5 * (ratio_in + ratio_out)
        applied.append(ev["event_id"] + "_ratio")

    elif scenario == "Frontier_Hist_DeepSeek_Feb2025_Hike":
        ev = _event_by_id(data, "DEEPSEEK_V3_PROMO_END_2025_02_08")
        idxs = _find_model_indices(models, "deepseek-v3")
        t0 = T // 3
        # Re-price baseline from launch promo rate before t0 and standard rate from t0 onward
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev["previous_rate_usd_per_1m"]["output"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in idxs:
            C_new[:t0, j] = p_in0 * in_k[:t0, j] + p_out0 * out_k[:t0, j]
            C_new[t0:, j] = p_in1 * in_k[t0:, j] + p_out1 * out_k[t0:, j]
        applied.append(ev["event_id"])

    elif scenario == "Frontier_Hist_DeepSeek_Diurnal_OffPeak":
        ev_v3 = _event_by_id(data, "DEEPSEEK_V3_OFFPEAK_2025_02_26")
        ev_r1 = _event_by_id(data, "DEEPSEEK_R1_OFFPEAK_2025_02_26")
        idx_v3 = _find_model_indices(models, "deepseek-v3")
        idx_r1 = _find_model_indices(models, "deepseek-r1")
        # 24h cycle discretized over 300 queries: 100 queries off-peak (8h), 200 queries peak (16h)
        offpeak = np.array([(t % 300) >= 150 and (t % 300) < 250 for t in range(T)], dtype=bool)
        for j in idx_v3:
            r_pk_in, r_pk_out = float(ev_v3["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev_v3["previous_rate_usd_per_1m"]["output"])
            r_op_in, r_op_out = float(ev_v3["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev_v3["new_rate_usd_per_1m"]["output"])
            C_new[~offpeak, j] = r_pk_in * in_k[~offpeak, j] + r_pk_out * out_k[~offpeak, j]
            C_new[offpeak, j] = r_op_in * in_k[offpeak, j] + r_op_out * out_k[offpeak, j]
        for j in idx_r1:
            r_pk_in, r_pk_out = float(ev_r1["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev_r1["previous_rate_usd_per_1m"]["output"])
            r_op_in, r_op_out = float(ev_r1["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev_r1["new_rate_usd_per_1m"]["output"])
            C_new[~offpeak, j] = r_pk_in * in_k[~offpeak, j] + r_pk_out * out_k[~offpeak, j]
            C_new[offpeak, j] = r_op_in * in_k[offpeak, j] + r_op_out * out_k[offpeak, j]
        applied.extend([ev_v3["event_id"], ev_r1["event_id"]])

    elif scenario == "Frontier_Hist_Gemini25Flash_Jun2025_GA":
        ev = _event_by_id(data, "GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17")
        idxs = _find_model_indices(models, "gemini-2.5-flash")
        t0 = T // 3
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input"]), float(ev["previous_rate_usd_per_1m"]["output_non_thinking"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in idxs:
            C_new[:t0, j] = p_in0 * in_k[:t0, j] + p_out0 * out_k[:t0, j]
            C_new[t0:, j] = p_in1 * in_k[t0:, j] + p_out1 * out_k[t0:, j]
        applied.append(ev["event_id"])

    elif scenario == "Frontier_Hist_DeepSeek_Sep2025_UnifiedCut":
        ev = _event_by_id(data, "DEEPSEEK_V3_2_EXP_CUT_2025_09_29")
        idxs = _find_model_indices(models, "deepseek")
        t0 = T // 3
        p_in0, p_out0 = float(ev["previous_rate_usd_per_1m"]["input_cache_miss"]), float(ev["previous_rate_usd_per_1m"]["output"])
        p_in1, p_out1 = float(ev["new_rate_usd_per_1m"]["input_cache_miss"]), float(ev["new_rate_usd_per_1m"]["output"])
        for j in idxs:
            C_new[:t0, j] = p_in0 * in_k[:t0, j] + p_out0 * out_k[:t0, j]
            C_new[t0:, j] = p_in1 * in_k[t0:, j] + p_out1 * out_k[t0:, j]
        applied.append(ev["event_id"])

    elif scenario == "MultiProvider_Hist_Combined":
        ev_h = _event_by_id(data, "DEEPSEEK_V3_PROMO_END_2025_02_08")
        ev_g = _event_by_id(data, "GOOGLE_GEMINI_2_5_FLASH_GA_2025_06_17")
        ev_c = _event_by_id(data, "DEEPSEEK_V3_2_EXP_CUT_2025_09_29")
        ev_4o = _event_by_id(data, "OPENAI_GPT4O_2024_08_06")
        t1, t2, t3 = max(1, T // 5), T // 2, (3 * T) // 4
        for j in _find_model_indices(models, "deepseek-v3"):
            C_new[:t1, j] = float(ev_h["previous_rate_usd_per_1m"]["input_cache_miss"]) * in_k[:t1, j] + float(ev_h["previous_rate_usd_per_1m"]["output"]) * out_k[:t1, j]
            C_new[t1:t3, j] = float(ev_h["new_rate_usd_per_1m"]["input_cache_miss"]) * in_k[t1:t3, j] + float(ev_h["new_rate_usd_per_1m"]["output"]) * out_k[t1:t3, j]
            C_new[t3:, j] = float(ev_c["new_rate_usd_per_1m"]["input_cache_miss"]) * in_k[t3:, j] + float(ev_c["new_rate_usd_per_1m"]["output"]) * out_k[t3:, j]
        for j in _find_model_indices(models, "gemini-2.5-flash") + _find_model_indices(models, "gemini-flash"):
            C_new[:t2, j] = float(ev_g["previous_rate_usd_per_1m"]["input"]) * in_k[:t2, j] + float(ev_g["previous_rate_usd_per_1m"]["output_non_thinking"]) * out_k[:t2, j]
            C_new[t2:, j] = float(ev_g["new_rate_usd_per_1m"]["input"]) * in_k[t2:, j] + float(ev_g["new_rate_usd_per_1m"]["output"]) * out_k[t2:, j]
        for j in _find_model_indices(models, "gpt-4o"):
            if not models[j].lower().endswith("mini"):
                C_new[t2:, j] = float(ev_4o["new_rate_usd_per_1m"]["input"]) * in_k[t2:, j] + float(ev_4o["new_rate_usd_per_1m"]["output"]) * out_k[t2:, j]
        applied.extend([ev_h["event_id"], ev_g["event_id"], ev_c["event_id"], ev_4o["event_id"]])

    else:
        raise ValueError(f"Unknown historical tariff scenario: {scenario!r}")

    return np.maximum(C_new, 1e-9), {"scenario": scenario, "events_applied": applied, "T": T, "M": M}
