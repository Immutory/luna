# Copyright (C) 2026 Miqdad
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of Luna. See LICENSE and NOTICE at the repository root.

"""Zero-API local highlight detection using YouTube heatmap, audio dynamics, reactions, and transcript cues.

Runs offline without any LLM API key by scoring transcript windows across independent signals:
  1. YouTube Most Replayed heatmap peaks (when present).
  2. Audio loudness jumps relative to a 90s rolling median baseline + 2-4 kHz vocal excitement.
  3. YouTube ASR reaction markers (screaming, laughter, cheering, gasps) preserved before caption cleanup.
  4. Language-aware high-signal emotional/hook cues, repeated-word bursts, and relative speech-rate spikes.
  5. Timeline zone stratification, strict zero-overlap spacing, and lexical diversity to prevent repetition.
"""
import math
import os
import re
import subprocess
from typing import Dict, List, Optional, Set, Tuple

from .text_boundaries import (
    detect_content_type,
    ends_sentence,
    has_hanging_ending,
    is_orphan_tail_fragment,
    is_question_ending,
    is_short_setup_ending,
    next_segment_continues_thought,
    refine_clip_segment_bounds,
    segment_topics_texttiling,
)


_ID_STRONG_HOOK_RE = re.compile(
    r"\b("
    r"anjir|anjay|astaga|astagfirullah|gila|parah|kocak|ngakak|buset|waduh|gokil|kaget|"
    r"rahasia|ternyata|beneran|seriusan|ketipu|nyesel|bahaya|tolong|kabur|mati|hancur|"
    r"meledak|curiga|marah|berantem|aneh|sumpah|ya\s+ampun|ampun|woy|wei|serem|ngeri|"
    r"panik|curang|kalah|menang|plot\s+twist|kok\s+bisa|kenapa\s+bisa|bisa[- ]bisanya|"
    r"haha+|wkwk+|hehe+|fatal|mustahil|bongkar|ketahuan|gagal\s+total|luar\s+biasa"
    r")\b",
    re.IGNORECASE,
)

_EN_STRONG_HOOK_RE = re.compile(
    r"\b("
    r"oh\s+my\s+god|omg|wtf|what\s+the\s+(?:hell|heck|actual)|no\s+way|holy\s+(?:cow|moly|smoke)|"
    r"insane|crazy|unbelievable|hilarious|shocking|plot\s+twist|ridiculous|betrayed|"
    r"secret|exposed|disaster|ruined|impossible|terrifying|screaming|clutch|jackpot|"
    r"scam|freaking|massive|worst\s+mistake|mind\s+blown|are\s+you\s+kidding|wait\s+a\s+second"
    r")\b",
    re.IGNORECASE,
)

_ID_LANG_MARKER_RE = re.compile(
    r"\b("
    r"yang|ini|itu|aku|gua|gue|lu|lo|kita|kamu|enggak|gak|ga|nggak|udah|sudah|banget|"
    r"nih|sih|dong|kan|kok|buat|sama|kalau|kalo|tapi|terus|bisa|ada|orang|gimana|"
    r"kenapa|bukan|jangan|mau|lagi|aja|saja|bang|mas|cuy|bro|yuk|emang|memang|jadi"
    r")\b",
    re.IGNORECASE,
)

_EN_LANG_MARKER_RE = re.compile(
    r"\b("
    r"the|this|that|you|your|with|from|have|has|was|were|are|they|them|their|"
    r"would|could|should|about|what|when|where|here|there|because|going|"
    r"don't|can't|won't|it's|you're|we're|they're|didn't|doesn't|isn't|aren't"
    r")\b",
    re.IGNORECASE,
)

_REPEATED_WORD_BURST_RE = re.compile(r"\b([a-zA-Z]{2,12})(?:[\s,!?.]+\1){1,}\b", re.IGNORECASE)

_INLINE_REACTION_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\[\s*(?:berteriak|teriak|jerit|scream(?:ing)?|shout(?:ing)?|yell(?:ing)?)\s*\]", re.IGNORECASE), "scream"),
    (re.compile(r"\[\s*(?:tertawa|tawa|ketawa|laugh(?:ter|ing)?|giggle|chuckle)\s*\]", re.IGNORECASE), "laugh"),
    (re.compile(r"\[\s*(?:bersorak|sorak|tepuk\s*tangan|cheer(?:ing)?|applause|clap(?:ping)?)\s*\]", re.IGNORECASE), "cheer"),
    (re.compile(r"\[\s*(?:terkesiap|kaget|gasp(?:ing)?)\s*\]", re.IGNORECASE), "gasp"),
)

_REACTION_WEIGHTS: Dict[str, float] = {
    "scream": 1.35,
    "laugh": 1.15,
    "cheer": 1.00,
    "gasp": 0.95,
}

_FOCUS_STOPWORDS = frozenset({
    "yang", "dan", "atau", "dari", "untuk", "dengan", "pada", "dalam", "ada", "ini", "itu",
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "have", "has",
    "clip", "clips", "klip", "video", "moment", "momen", "bagian", "part", "find", "cari",
})

_CONTENT_STOPWORDS = _FOCUS_STOPWORDS | frozenset({
    "aku", "gua", "gue", "kamu", "kita", "mereka", "sama", "tapi", "kalau", "kalo", "terus",
    "udah", "sudah", "bisa", "lagi", "aja", "saja", "gak", "enggak", "nggak", "bukan", "jangan",
    "you", "your", "they", "them", "their", "what", "when", "where", "here", "there", "just",
    "like", "yeah", "okay", "guys", "bro", "nih", "sih", "kan", "kok", "dong", "banget",
})


def _compute_audio_timeline(media_path: Optional[str], duration: float) -> Tuple[List[float], List[float]]:
    """Return per-second normalized (loudness_jump, excite_2_4k_score) arrays via FFmpeg + NumPy."""
    n_secs = max(1, int(math.ceil(max(1.0, duration))))
    zeros = [0.0] * n_secs
    # Long multi-hour streams skip full 1GB PCM decode; transcript reactions + heatmap drive scoring
    if not media_path or not os.path.isfile(media_path) or duration > 2400.0:
        return zeros, list(zeros)

    try:
        import numpy as np  # type: ignore

        sr = 8000
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", media_path,
            "-vn", "-ac", "1", "-ar", str(sr),
            "-f", "f32le", "-",
        ]
        fft_timeout = max(20, min(60, int(max(1.0, duration) * 0.06)))
        res = subprocess.run(cmd, capture_output=True, timeout=fft_timeout)
        if res.returncode != 0 or len(res.stdout) < sr * 4:
            return zeros, list(zeros)

        pcm = np.frombuffer(res.stdout, dtype=np.float32)
        actual_secs = min(n_secs, len(pcm) // sr)
        if actual_secs < 2:
            return zeros, list(zeros)

        frames = pcm[: actual_secs * sr].reshape(actual_secs, sr)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-9)

        # Compare each second against a local 90s median so steadily loud songs do not dominate.
        med_all = max(float(np.median(rms)), 1e-4)
        jumps = np.zeros(actual_secs, dtype=np.float32)
        half_win = 45
        for i in range(actual_secs):
            lo = max(0, i - half_win)
            hi = min(actual_secs, i + half_win + 1)
            base = max(float(np.median(rms[lo:hi])), med_all * 0.5, 1e-4)
            jumps[i] = max(0.0, (float(rms[i]) - base) / base)

        # Vocal excitement energy (2-4 kHz band power) normalized by 65th percentile
        spec = np.abs(np.fft.rfft(frames, axis=1))
        freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
        band_mask = (freqs >= 2000.0) & (freqs <= 4000.0)
        band_rms = np.mean(spec[:, band_mask], axis=1) if np.any(band_mask) else np.zeros(actual_secs)
        band_base = max(float(np.percentile(band_rms, 65)), 1e-4)
        excite = np.clip((band_rms / band_base) - 1.0, 0.0, 3.0) / 3.0

        j_norm = float(np.percentile(jumps, 95)) or 1.0
        jump_norm = np.clip(jumps / max(j_norm, 0.4), 0.0, 1.0)

        out_j = jump_norm.tolist() + [0.0] * max(0, n_secs - actual_secs)
        out_e = excite.tolist() + [0.0] * max(0, n_secs - actual_secs)
        return out_j[:n_secs], out_e[:n_secs]
    except Exception:
        return zeros, list(zeros)


def _window_audio_score(series: List[float], s: float, e: float) -> Tuple[float, float]:
    """Return (mean_top_quarter_score, peak_second) for [s, e]."""
    if not series:
        return 0.0, 0.5 * (s + e)
    lo = max(0, int(math.floor(s)))
    hi = min(len(series), max(lo + 1, int(math.ceil(e))))
    sl = series[lo:hi]
    if not sl:
        return 0.0, 0.5 * (s + e)
    best_rel = max(range(len(sl)), key=lambda i: sl[i])
    top_k = max(1, len(sl) // 4)
    mean_top = sum(sorted(sl, reverse=True)[:top_k]) / float(top_k)
    return float(mean_top), float(lo + best_rel) + 0.5


def _heatmap_window_stats(heatmap: Optional[List[Dict]], s: float, e: float) -> Tuple[float, Optional[float]]:
    if not heatmap:
        return 0.0, None
    best_v = 0.0
    best_mid: Optional[float] = None
    for b in heatmap:
        bs, be, bv = float(b.get("start", 0.0)), float(b.get("end", 0.0)), float(b.get("value", 0.0))
        if be <= s or bs >= e:
            continue
        if bv > best_v:
            best_v = bv
            best_mid = 0.5 * (max(s, bs) + min(e, be))
    return best_v, best_mid


def _detect_dominant_language(segments: List[Dict]) -> str:
    """Detect whether the creator primarily speaks Indonesian ('id'), English ('en'), or 'mixed'."""
    sample_step = max(1, len(segments) // 800)
    id_hits = 0
    en_hits = 0
    for seg in segments[::sample_step]:
        txt = str(seg.get("text") or "")
        if not txt:
            continue
        id_hits += len(_ID_LANG_MARKER_RE.findall(txt))
        en_hits += len(_EN_LANG_MARKER_RE.findall(txt))
    if id_hits >= 15 and id_hits >= en_hits * 1.25:
        return "id"
    if en_hits >= 15 and en_hits >= id_hits * 1.25:
        return "en"
    return "mixed"


def _window_language_multiplier(text: str, dom_lang: str, has_reactions: bool, has_focus: bool) -> float:
    """Downweight passive foreign game-cutscene dialogue when the creator speaks another language."""
    if has_focus or dom_lang == "mixed":
        return 1.0
    id_hits = len(_ID_LANG_MARKER_RE.findall(text))
    en_hits = len(_EN_LANG_MARKER_RE.findall(text))
    if dom_lang == "id":
        if en_hits >= 6 and id_hits <= 1 and not has_reactions:
            return 0.42
        if en_hits >= 10 and en_hits > id_hits * 3 and not has_reactions:
            return 0.65
    elif dom_lang == "en":
        if id_hits >= 6 and en_hits <= 1 and not has_reactions:
            return 0.48
    return 1.0


def _collect_reaction_events(segments: List[Dict], reactions: Optional[List[Dict]]) -> List[Tuple[float, str, float]]:
    """Merge explicit reaction events from transcriber with any inline bracket tags in segments."""
    seen: Set[Tuple[int, str]] = set()
    events: List[Tuple[float, str, float]] = []
    for item in reactions or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").lower().strip()
        weight = _REACTION_WEIGHTS.get(kind)
        if not weight:
            continue
        try:
            ts = max(0.0, float(item.get("time", 0.0)))
        except (TypeError, ValueError):
            continue
        key = (int(round(ts * 2.0)), kind)
        if key not in seen:
            seen.add(key)
            events.append((ts, kind, weight))
    for seg in segments:
        txt = str(seg.get("text") or "")
        if "[" not in txt:
            continue
        ts = max(0.0, float(seg.get("start", 0.0)))
        for pat, kind in _INLINE_REACTION_PATTERNS:
            if pat.search(txt):
                key = (int(round(ts * 2.0)), kind)
                if key not in seen:
                    seen.add(key)
                    events.append((ts, kind, _REACTION_WEIGHTS[kind]))
    events.sort(key=lambda x: x[0])
    return events


def _window_reaction_stats(
    reaction_events: List[Tuple[float, str, float]], s: float, e: float
) -> Tuple[float, Optional[float], int]:
    """Return (diminishing_returns_score, peak_time, count) for reactions inside [s, e]."""
    if not reaction_events:
        return 0.0, None, 0
    total_w = 0.0
    count = 0
    best_w = 0.0
    best_t: Optional[float] = None
    for ts, _kind, weight in reaction_events:
        if ts < s - 0.5:
            continue
        if ts > e + 0.5:
            break
        total_w += weight
        count += 1
        if weight > best_w:
            best_w = weight
            best_t = ts
    if count == 0:
        return 0.0, None, 0
    score = 1.0 - math.exp(-0.55 * total_w)
    return score, best_t, count


def _segment_excitement_score(text: str, dom_lang: str) -> float:
    """Compute a per-segment excitement score used to pick the real climax peak and title."""
    if not text:
        return 0.0
    id_h = len(_ID_STRONG_HOOK_RE.findall(text))
    en_h = len(_EN_STRONG_HOOK_RE.findall(text))
    if dom_lang == "id":
        hook_val = id_h * 1.2 + en_h * 0.45
    elif dom_lang == "en":
        hook_val = en_h * 1.2 + id_h * 0.45
    else:
        hook_val = (id_h + en_h) * 1.0
    excl = text.count("!")
    quest = text.count("?")
    rep = len(_REPEATED_WORD_BURST_RE.findall(text))
    return hook_val + excl * 0.85 + quest * 0.30 + rep * 0.90


def _content_word_set(text: str) -> Set[str]:
    tokens = re.findall(r"[^\W_\d]{3,}", text.lower(), flags=re.UNICODE)
    return {t for t in tokens if t not in _CONTENT_STOPWORDS}


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _derive_title(window_segs: List[Dict], language: str, dom_lang: str = "mixed") -> str:
    """Create a clean, readable title from the strongest complete hook sentence in the window."""
    if not window_segs:
        return "Momen Pilihan" if language == "id" else "Key Moment"
    best_txt = ""
    best_sc = -1e9
    for idx, seg in enumerate(window_segs):
        txt = " ".join(str(seg.get("text") or "").split()).strip()
        if not txt or len(txt.split()) < 3 or is_orphan_tail_fragment(txt):
            continue
        sc = _segment_excitement_score(txt, dom_lang)
        lang_m = _window_language_multiplier(txt, dom_lang, has_reactions=False, has_focus=False)
        complete_bonus = 0.35 if ends_sentence(txt) else 0.0
        hanging_pen = -0.35 if has_hanging_ending(txt) else 0.0
        pos_bonus = 0.25 if idx == 0 else (0.15 if idx < 3 else 0.0)
        sc = (sc + complete_bonus + pos_bonus + hanging_pen) * lang_m
        if sc > best_sc:
            best_sc = sc
            best_txt = txt
    if not best_txt:
        for seg in window_segs:
            cand = " ".join(str(seg.get("text") or "").split()).strip()
            if cand and not is_orphan_tail_fragment(cand):
                best_txt = cand
                break
    if not best_txt:
        best_txt = " ".join(str(window_segs[0].get("text") or "").split()).strip()

    # Keep the first complete sentence if the segment contains multiple sentences
    first_sent = re.split(r"(?<=[.!?])\s+", best_txt, maxsplit=1)[0].strip()
    if len(first_sent.split()) >= 3:
        best_txt = first_sent

    words = best_txt.split()
    if len(words) > 8:
        trimmed = words[:8]
        while len(trimmed) > 4 and has_hanging_ending(" ".join(trimmed)):
            trimmed.pop()
        title = " ".join(trimmed).rstrip(",.;:-")
    else:
        title = best_txt.rstrip(",.;:-")
    if title and title[0].islower():
        title = title[0].upper() + title[1:]
    return title[:80] or ("Momen Pilihan" if language == "id" else "Key Moment")


def _extract_focus_terms(focus_prompt: Optional[str]) -> List[str]:
    tokens = [
        tok.lower()
        for tok in re.findall(r"[^\W_]{3,}", str(focus_prompt or ""), flags=re.UNICODE)
    ]
    filtered = [t for t in tokens if t not in _FOCUS_STOPWORDS]
    base = filtered or tokens
    expanded: List[str] = []
    for tok in base:
        if tok not in expanded:
            expanded.append(tok)
        # Add Indonesian/English morphological stem so e.g. "marahan" also matches "marah"/"marahin"
        for suf in ("kannya", "annya", "nya", "kan", "lah", "kah", "ing", "an", "in"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 4:
                stem = tok[: -len(suf)]
                if stem not in _FOCUS_STOPWORDS and stem not in expanded:
                    expanded.append(stem)
                break
    return expanded


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * max(0.0, min(1.0, pct))
    lo = int(math.floor(k))
    hi = min(len(ordered) - 1, lo + 1)
    frac = k - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def score_segments_locally(
    segments: List[Dict],
    *,
    duration: float,
    num_clips: int = 3,
    min_clip_s: float = 40.0,
    max_clip_s: float = 55.0,
    heatmap: Optional[List[Dict]] = None,
    media_path: Optional[str] = None,
    focus_prompt: Optional[str] = None,
    compile_mode: bool = False,
    clip_language: str = "id",
    reactions: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Select diverse, non-overlapping highlights locally without saturation or repetition."""
    if not segments:
        return []

    eff_duration = float(duration or 0.0)
    if eff_duration <= 0.0:
        eff_duration = max(float(s.get("end", 0.0)) for s in segments)

    loudness, excite = _compute_audio_timeline(media_path, eff_duration)
    has_audio = any(v > 0.0 for v in loudness)
    has_heatmap = bool(heatmap)
    focus_terms = _extract_focus_terms(focus_prompt)
    clean_focus_low = " ".join(str(focus_prompt or "").lower().split())
    dom_lang = _detect_dominant_language(segments)
    reaction_events = _collect_reaction_events(segments, reactions)
    topic_bounds = segment_topics_texttiling(segments)
    content_type = detect_content_type(
        segments, eff_duration, heatmap=heatmap, topic_boundaries=topic_bounds
    )

    # Precompute topic region [t_lo, t_hi) for each segment index so talk/listicle clips stay inside one topic
    n_total = len(segments)
    topic_spans: List[Tuple[int, int]] = []
    for bi, b_start in enumerate(topic_bounds):
        b_stop = topic_bounds[bi + 1] if bi + 1 < len(topic_bounds) else n_total
        topic_spans.append((b_start, b_stop))
    seg_topic_span: List[Tuple[int, int]] = [(0, n_total)] * n_total
    for t_lo, t_hi in topic_spans:
        for si in range(t_lo, t_hi):
            seg_topic_span[si] = (t_lo, t_hi)

    def _is_natural_break(seg_idx: int) -> bool:
        if str(segments[seg_idx].get("text") or "").rstrip().endswith((".", "!", "?", "\u3002", "\uff01", "\uff1f")):
            return True
        if seg_idx + 1 < len(segments):
            gap = float(segments[seg_idx + 1]["start"]) - float(segments[seg_idx]["end"])
            if gap >= 0.55:
                return True
        return False

    def _window_text_features(win_segs: List[Dict], span_dur: float) -> Tuple[float, float, float, int, float, Optional[float]]:
        """Return (hook_score, punct_score, wps, focus_hits, end_bonus, best_seg_peak_t)."""
        text = " ".join(str(s.get("text") or "") for s in win_segs)
        words = text.split()
        wps = len(words) / max(1.0, span_dur)

        id_hits = len(_ID_STRONG_HOOK_RE.findall(text))
        en_hits = len(_EN_STRONG_HOOK_RE.findall(text))
        rep_hits = len(_REPEATED_WORD_BURST_RE.findall(text))
        if dom_lang == "id":
            weighted_hooks = id_hits * 1.15 + en_hits * 0.40 + rep_hits * 1.10
        elif dom_lang == "en":
            weighted_hooks = en_hits * 1.15 + id_hits * 0.40 + rep_hits * 1.10
        else:
            weighted_hooks = (id_hits + en_hits) * 0.90 + rep_hits * 1.10

        excl_hits = text.count("!")
        quest_hits = text.count("?")
        focus_hits = sum(text.lower().count(t) for t in focus_terms) if focus_terms else 0

        # Smooth diminishing returns (never hard-clamps multiple windows to identical ceiling)
        hook_score = 1.0 - math.exp(-0.28 * weighted_hooks)
        punct_score = 1.0 - math.exp(-0.38 * (excl_hits * 1.45 + quest_hits * 0.55))
        end_bonus = 0.03 if str(win_segs[-1].get("text") or "").rstrip().endswith((".", "!", "?")) else 0.0

        best_seg_sc = 0.0
        best_seg_t: Optional[float] = None
        for seg in win_segs:
            stxt = str(seg.get("text") or "")
            sc = _segment_excitement_score(stxt, dom_lang)
            if focus_terms:
                sc += 2.5 * sum(stxt.lower().count(t) for t in focus_terms)
            if sc > best_seg_sc:
                best_seg_sc = sc
                best_seg_t = float(seg.get("start", 0.0))

        return hook_score, punct_score, wps, focus_hits, end_bonus, best_seg_t

    def _combine_signals(
        heat_v: float,
        aud_j: float,
        aud_e: float,
        react_v: float,
        hook_v: float,
        punct_v: float,
        pace_v: float,
        end_bonus: float,
    ) -> float:
        text_energy = 0.55 * hook_v + 0.25 * pace_v + 0.20 * punct_v + end_bonus
        if content_type == "gaming":
            if has_heatmap and has_audio:
                return 0.34 * heat_v + 0.25 * aud_j + 0.14 * aud_e + 0.17 * react_v + 0.10 * text_energy
            if has_heatmap:
                return 0.48 * heat_v + 0.28 * react_v + 0.24 * text_energy
            if has_audio:
                return 0.40 * aud_j + 0.22 * aud_e + 0.22 * react_v + 0.16 * text_energy
        else:
            # For talk/listicle, prioritize speech narrative/hooks/reactions over misleading thumbnail replay spikes
            if has_heatmap and has_audio:
                return 0.10 * heat_v + 0.16 * aud_j + 0.12 * aud_e + 0.20 * react_v + 0.42 * text_energy
            if has_heatmap:
                return 0.12 * heat_v + 0.24 * react_v + 0.64 * text_energy
            if has_audio:
                return 0.22 * aud_j + 0.16 * aud_e + 0.20 * react_v + 0.42 * text_energy
        # Transcript-only mode (e.g. long VOD without heatmap): lean on reactions, strong hooks, and pace bursts
        if reaction_events:
            return 0.40 * react_v + 0.36 * hook_v + 0.14 * pace_v + 0.10 * punct_v + end_bonus
        return 0.52 * hook_v + 0.28 * pace_v + 0.20 * punct_v + end_bonus

    if compile_mode:
        # Collect compact punchy snippets (4-12s) for compilation mode
        raw_snips: List[Dict] = []
        n = len(segments)
        i = 0
        while i < n:
            s0 = float(segments[i]["start"])
            j = i
            while j + 1 < n and float(segments[j + 1]["end"]) - s0 <= 12.0:
                if float(segments[j]["end"]) - s0 >= 4.0 and _is_natural_break(j):
                    break
                j += 1
            win_segs = segments[i : j + 1]
            e0 = min(eff_duration or float(segments[j]["end"]), float(segments[j]["end"]) + 0.25)
            d = e0 - s0
            if d >= 2.2:
                heat_v, _ = _heatmap_window_stats(heatmap, s0, e0)
                aud_j, _ = _window_audio_score(loudness, s0, e0) if has_audio else (0.0, 0.5 * (s0 + e0))
                aud_e, _ = _window_audio_score(excite, s0, e0) if has_audio else (0.0, 0.5 * (s0 + e0))
                react_v, _, react_cnt = _window_reaction_stats(reaction_events, s0, e0)
                hook_v, punct_v, wps, focus_hits, end_b, _ = _window_text_features(win_segs, d)
                text = " ".join(str(s.get("text") or "") for s in win_segs)
                lang_m = _window_language_multiplier(text, dom_lang, react_cnt > 0, focus_hits > 0)
                raw_snips.append({
                    "start": round(s0, 2),
                    "end": round(e0, 2),
                    "heat": heat_v,
                    "aud_j": aud_j,
                    "aud_e": aud_e,
                    "react_v": react_v,
                    "hook_v": hook_v,
                    "punct_v": punct_v,
                    "wps": wps,
                    "focus_hits": focus_hits,
                    "end_b": end_b,
                    "lang_m": lang_m,
                    "note": text[:70].strip(),
                })
            i = max(i + 1, j + 1)

        if not raw_snips:
            return []
        med_wps = max(0.8, _percentile([x["wps"] for x in raw_snips], 0.50))
        p90_wps = max(med_wps + 0.4, _percentile([x["wps"] for x in raw_snips], 0.90))
        for sp in raw_snips:
            pace_v = max(0.0, min(1.0, (sp["wps"] - med_wps * 0.5) / max(0.5, p90_wps - med_wps * 0.5)))
            base = _combine_signals(
                sp["heat"], sp["aud_j"], sp["aud_e"], sp["react_v"],
                sp["hook_v"], sp["punct_v"], pace_v, sp["end_b"],
            )
            sp["raw_rank"] = base * sp["lang_m"] + (1.8 * math.log1p(sp["focus_hits"]) if sp["focus_hits"] else 0.0)

        ranks = [x["raw_rank"] for x in raw_snips]
        lo_r, hi_r = _percentile(ranks, 0.10), max(ranks)
        r_span = max(0.05, hi_r - lo_r)
        for sp in raw_snips:
            norm = max(0.0, min(1.0, (sp["raw_rank"] - lo_r) / r_span))
            sp["score"] = max(48, min(97, int(round(50 + norm * 47))))

        raw_snips.sort(key=lambda x: x["raw_rank"], reverse=True)
        picked: List[Dict] = []
        total_d = 0.0
        target_d = float(max(35.0, min(90.0, max_clip_s)))
        for sp in raw_snips:
            if any(not (sp["end"] <= p["start"] or sp["start"] >= p["end"]) for p in picked):
                continue
            picked.append(sp)
            total_d += sp["end"] - sp["start"]
            if len(picked) >= 12 or total_d >= target_d:
                break
        if not picked:
            return []
        picked.sort(key=lambda x: x["start"])
        avg_rank = sum(p["raw_rank"] for p in picked) / max(1, len(picked))
        best_p = max(picked, key=lambda x: (x["heat"], x["raw_rank"]))
        return [{
            "start_time": picked[0]["start"],
            "end_time": picked[-1]["end"],
            "peak_time": best_p["start"],
            "score": None,
            "title": "",
            "caption": "",
            "clip_mode": "zero_api",
            "signal_tags": ["Compilation", f"{len(picked)} Parts"],
            "_rank_score": round(float(avg_rank), 4),
            "segments": [{"start": p["start"], "end": p["end"], "note": p["note"]} for p in picked],
            "is_compilation": True,
        }]

    # Standard sliding candidate windows anchored at topic/sentence/pause boundaries
    raw_candidates: List[Dict] = []
    seen_cand_spans: Set[Tuple[int, int]] = set()
    n = len(segments)
    min_req = min(min_clip_s, max(10.0, eff_duration * 0.6))
    eff_max_s = max(min_req + 5.0, float(max_clip_s))
    soft_max_s = min(98.0, eff_max_s + 8.0)
    # Apply hard TextTiling topic walls strictly on listicles (never chop continuous podcasts into ~21s chunks)
    enforce_topics = content_type == "listicle" and len(topic_spans) > 1
    has_punct_global = any(ends_sentence(str(s.get("text") or "")) for s in segments[: min(n, 40)])

    def _build_signal_tags(
        heat_v: float,
        aud_j: float,
        aud_e: float,
        react_v: float,
        hook_v: float,
        focus_hits: int,
    ) -> List[str]:
        tags: List[str] = []
        if focus_hits > 0:
            tags.append("Topic Match")
        if heat_v >= 0.55:
            tags.append("Most Replayed")
        if react_v >= 0.30:
            tags.append("Reaction")
        if aud_j >= 0.45 or aud_e >= 0.45:
            tags.append("Audio Peak")
        if hook_v >= 0.45 and len(tags) < 3:
            tags.append("Strong Hook")
        if not tags:
            tags.append("Moment Peak")
        return tags[:3]

    def _append_candidate(ref_start: int, ref_end: int, *, forced_peak: Optional[float] = None, qa_bonus: float = 0.0) -> float:
        key = (ref_start, ref_end)
        if key in seen_cand_spans:
            return float(segments[ref_end]["end"]) - float(segments[ref_start]["start"])
        seen_cand_spans.add(key)
        win_segs = segments[ref_start : ref_end + 1]
        s0 = float(segments[ref_start]["start"])
        e0 = min(eff_duration or float(segments[ref_end]["end"]), float(segments[ref_end]["end"]) + 0.30)
        span = e0 - s0
        if span < 8.0:
            return span
        heat_v, heat_peak = _heatmap_window_stats(heatmap, s0, e0)
        aud_j, aud_peak = _window_audio_score(loudness, s0, e0) if has_audio else (0.0, 0.5 * (s0 + e0))
        aud_e, _ = _window_audio_score(excite, s0, e0) if has_audio else (0.0, 0.5 * (s0 + e0))
        react_v, react_peak, react_cnt = _window_reaction_stats(reaction_events, s0, e0)
        hook_v, punct_v, wps, focus_hits, end_b, seg_peak = _window_text_features(win_segs, span)
        full_text = " ".join(str(s.get("text") or "") for s in win_segs)
        exact_focus = bool(clean_focus_low and len(clean_focus_low) >= 4 and clean_focus_low in full_text.lower())
        if exact_focus:
            focus_hits += 3
        lang_m = _window_language_multiplier(full_text, dom_lang, react_cnt > 0, focus_hits > 0)

        if forced_peak is not None and s0 <= forced_peak <= e0:
            peak_t = forced_peak
        elif heat_peak is not None and heat_v >= 0.55:
            peak_t = heat_peak
        elif has_audio:
            peak_t = aud_peak
        elif react_peak is not None:
            peak_t = react_peak
        elif seg_peak is not None:
            peak_t = seg_peak
        else:
            peak_t = 0.5 * (s0 + e0)
        peak_t = round(max(s0, min(max(s0, e0 - 5.0), peak_t)), 2)

        raw_candidates.append({
            "start_time": round(max(0.0, s0 - 0.12), 2),
            "end_time": round(e0, 2),
            "peak_time": peak_t,
            "score": None,
            "title": "",
            "caption": "",
            "clip_mode": "zero_api",
            "signal_tags": _build_signal_tags(heat_v, aud_j, aud_e, react_v, hook_v, focus_hits),
            "_heat": heat_v,
            "_aud_j": aud_j,
            "_aud_e": aud_e,
            "_react_v": react_v,
            "_hook_v": hook_v,
            "_punct_v": punct_v,
            "_wps": wps,
            "_focus_hits": focus_hits,
            "_end_b": end_b + qa_bonus,
            "_lang_m": lang_m,
            "_is_full": span >= min_req,
            "_tokens": _content_word_set(full_text),
        })
        return span

    def _build_window_from(start_idx: int) -> float:
        t_lo, t_hi = seg_topic_span[start_idx] if enforce_topics else (0, n)
        topic_dur = float(segments[t_hi - 1]["end"]) - float(segments[t_lo]["start"]) if t_hi > t_lo else 0.0
        win_lo, win_hi = (t_lo, t_hi) if (enforce_topics and topic_dur >= min_req) else (0, n)

        s0 = float(segments[start_idx]["start"])
        end_idx = start_idx
        opens_with_question = is_question_ending(str(segments[start_idx].get("text") or "")) or (
            start_idx + 1 < win_hi and is_question_ending(str(segments[start_idx + 1].get("text") or ""))
        )
        max_expand = soft_max_s if opens_with_question else eff_max_s
        target_sweet_spot = min_req + 0.55 * max(0.0, eff_max_s - min_req)

        while end_idx + 1 < win_hi and float(segments[end_idx + 1]["end"]) - s0 <= max_expand:
            cur_dur = float(segments[end_idx]["end"]) - s0
            cur_txt = str(segments[end_idx].get("text") or "")
            if (
                cur_dur >= target_sweet_spot
                and _is_natural_break(end_idx)
                and not is_question_ending(cur_txt)
                and not is_short_setup_ending(cur_txt)
            ):
                gap_next = float(segments[end_idx + 1]["start"]) - float(segments[end_idx]["end"])
                nxt_txt = str(segments[end_idx + 1].get("text") or "")
                if not next_segment_continues_thought(nxt_txt, gap_next, has_punctuation=has_punct_global):
                    # Q&A rule: if clip opened on a question, ensure we include at least one substantive non-question answer
                    if not opens_with_question or end_idx > start_idx + 1:
                        break
            end_idx += 1

        ref_start, ref_end = refine_clip_segment_bounds(
            segments,
            start_idx,
            end_idx,
            min_s=min_req,
            target_max_s=eff_max_s,
            soft_max_s=soft_max_s,
            window_start=win_lo,
            window_stop=win_hi,
        )
        qa_bonus = (
            0.05
            if opens_with_question
            and ref_end > ref_start
            and not is_question_ending(str(segments[ref_end].get("text") or ""))
            else 0.0
        )
        return _append_candidate(ref_start, ref_end, qa_bonus=qa_bonus)

    # Always evaluate exact topic-start anchors first for listicle videos so every item gets a clean clip
    if enforce_topics:
        for t_lo, _t_hi in topic_spans:
            _build_window_from(t_lo)

    idx = 0
    while idx < n:
        s0 = float(segments[idx]["start"])
        span = _build_window_from(idx)
        step_target = s0 + max(10.0, span * 0.45)
        nxt = idx + 1
        while nxt < n and float(segments[nxt]["start"]) < step_target:
            nxt += 1
        idx = nxt

    # Dedicated Gaming Peak Lead-Up Strategy: build windows scaled cleanly to [min_req, eff_max_s]
    if content_type == "gaming" and n >= 2:
        peak_times: List[Tuple[float, float]] = []
        if heatmap:
            for b in heatmap:
                bv = float(b.get("value", 0.0))
                if bv >= 0.55:
                    mid = 0.5 * (float(b.get("start", 0.0)) + float(b.get("end", 0.0)))
                    peak_times.append((bv, mid))
        if has_audio:
            for sec_i in range(len(loudness)):
                combined_a = 0.65 * loudness[sec_i] + 0.35 * excite[sec_i]
                if combined_a >= 0.45:
                    peak_times.append((combined_a, float(sec_i) + 0.5))
        peak_times.sort(key=lambda x: x[0], reverse=True)
        selected_peaks: List[float] = []
        for _val, pt in peak_times:
            if all(abs(pt - prev) >= 18.0 for prev in selected_peaks):
                selected_peaks.append(pt)
            if len(selected_peaks) >= max(6, num_clips * 3):
                break

        lead_s = min(24.0, max(16.0, min_req * 0.52))
        tail_s = min(22.0, max(10.0, min_req - lead_s + 4.0))
        seg_starts = [float(s["start"]) for s in segments]
        for pt in selected_peaks:
            target_s = max(0.0, pt - lead_s)
            target_e = min(eff_duration or seg_starts[-1] + 5.0, pt + tail_s)
            s_idx = 0
            for k in range(n):
                if seg_starts[k] <= target_s:
                    s_idx = k
                else:
                    break
            e_idx = s_idx
            while e_idx + 1 < n and float(segments[e_idx]["end"]) < target_e:
                e_idx += 1
            ref_s, ref_e = refine_clip_segment_bounds(
                segments,
                s_idx,
                e_idx,
                min_s=min_req,
                target_max_s=eff_max_s,
                soft_max_s=soft_max_s,
            )
            _append_candidate(ref_s, ref_e, forced_peak=pt)

    if not raw_candidates:
        return []

    # Calibrate speech pace relative to the video's own median/p90 so dull average talk never saturates
    wps_vals = [c["_wps"] for c in raw_candidates]
    med_wps = max(0.8, _percentile(wps_vals, 0.50))
    p90_wps = max(med_wps + 0.4, _percentile(wps_vals, 0.90))
    wps_floor = med_wps * 0.65

    has_any_focus_hit = bool(focus_terms) and any(c["_focus_hits"] > 0 for c in raw_candidates)

    def _compute_cand_rank(c: Dict) -> None:
        if c["_wps"] < 0.55:
            pace_v = 0.05
        else:
            pace_v = max(0.0, min(1.0, (c["_wps"] - wps_floor) / max(0.45, p90_wps - wps_floor)))
        base = _combine_signals(
            c["_heat"], c["_aud_j"], c["_aud_e"], c["_react_v"],
            c["_hook_v"], c["_punct_v"], pace_v, c["_end_b"],
        )
        # Suppress dull channel intros in the opening 35s on videos > 3m unless genuinely viral/focused
        intro_mult = 1.0
        if (
            eff_duration > 180.0
            and c["start_time"] < 35.0
            and c["_focus_hits"] == 0
            and c["_heat"] < 0.75
            and c["_react_v"] < 0.50
        ):
            intro_mult = 0.72
        # Keep raw_rank uncapped so true multi-signal climaxes and focus matches always outrank ordinary lines;
        # penalize off-topic windows sharply when Moment Focus has valid hits in the transcript.
        if has_any_focus_hit:
            if c["_focus_hits"] > 0:
                focus_boost = 2.4 * math.log1p(c["_focus_hits"])
                c["_raw_rank"] = base * c["_lang_m"] * intro_mult + focus_boost
            else:
                c["_raw_rank"] = base * c["_lang_m"] * intro_mult * 0.22
        else:
            focus_boost = 2.2 * math.log1p(c["_focus_hits"]) if c["_focus_hits"] else 0.0
            c["_raw_rank"] = base * c["_lang_m"] * intro_mult + focus_boost

    for c in raw_candidates:
        _compute_cand_rank(c)

    # Zero-API does NOT invent arbitrary LLM-style percentages; keep score=None and rank strictly by _raw_rank.
    full_cands = sorted((c for c in raw_candidates if c["_is_full"]), key=lambda x: x["_raw_rank"], reverse=True)
    short_cands = sorted((c for c in raw_candidates if not c["_is_full"]), key=lambda x: x["_raw_rank"], reverse=True)
    ordered_pool = full_cands + short_cands

    # Anti-repetition parameters: strict 0% overlap + proportional temporal spacing + lexical diversity
    if eff_duration >= max(1.0, num_clips * 80.0):
        target_min_gap = max(35.0, min(180.0, eff_duration / max(1.0, num_clips * 4.0)))
    elif eff_duration >= max(1.0, num_clips * 45.0):
        target_min_gap = 15.0
    else:
        target_min_gap = 2.0

    use_zones = eff_duration >= 600.0 and not focus_terms and num_clips >= 2
    num_zones = max(2, min(num_clips, int(eff_duration // 300.0))) if use_zones else 1
    zone_len = max(1.0, eff_duration / float(num_zones))

    def _zone_of(cand: Dict) -> int:
        mid = 0.5 * (cand["start_time"] + cand["end_time"])
        return min(num_zones - 1, max(0, int(mid // zone_len)))

    def _is_eligible(cand: Dict, picked: List[Dict], min_gap: float, max_jaccard: float) -> bool:
        cs, ce = cand["start_time"], cand["end_time"]
        ctoks = cand["_tokens"]
        for k in picked:
            ks, ke = k["start_time"], k["end_time"]
            # Strict 0% overlap + temporal spacing gap
            if cs < ke + min_gap and ks < ce + min_gap:
                return False
            if max_jaccard < 1.0 and _jaccard_similarity(ctoks, k["_tokens"]) > max_jaccard:
                return False
        return True

    chosen: List[Dict] = []
    zone_counts: Dict[int, int] = {}

    if use_zones:
        # Pass 1: pick the single strongest viral climax from each timeline zone (spreads clips across entire VOD)
        zone_buckets: Dict[int, List[Dict]] = {}
        for cand in ordered_pool:
            zone_buckets.setdefault(_zone_of(cand), []).append(cand)
        zones_by_strength = sorted(
            zone_buckets.keys(),
            key=lambda z: zone_buckets[z][0]["_raw_rank"],
            reverse=True,
        )
        for z in zones_by_strength:
            if len(chosen) >= num_clips:
                break
            for cand in zone_buckets[z]:
                if _is_eligible(cand, chosen, target_min_gap, 0.40):
                    chosen.append(cand)
                    zone_counts[z] = zone_counts.get(z, 0) + 1
                    break

    # Pass 2: fill remaining slots with highest-ranked clips (cap 2 per zone on long videos)
    for cand in ordered_pool:
        if len(chosen) >= num_clips:
            break
        if cand in chosen:
            continue
        z = _zone_of(cand)
        if use_zones and zone_counts.get(z, 0) >= 2:
            continue
        if _is_eligible(cand, chosen, target_min_gap, 0.40):
            chosen.append(cand)
            zone_counts[z] = zone_counts.get(z, 0) + 1

    # Pass 3 (short-video fallback): relax spacing/zone cap if still short, while ALWAYS keeping strict 0% overlap
    if len(chosen) < num_clips:
        for cand in ordered_pool:
            if len(chosen) >= num_clips:
                break
            if cand in chosen:
                continue
            if _is_eligible(cand, chosen, 0.0, 0.55):
                chosen.append(cand)

    # Pass 4 (single-topic fallback): relax lexical Jaccard cap while keeping strict 0% overlap
    if len(chosen) < num_clips:
        for cand in ordered_pool:
            if len(chosen) >= num_clips:
                break
            if cand in chosen:
                continue
            if _is_eligible(cand, chosen, 0.0, 1.0):
                chosen.append(cand)

    def _unused_timeline_gaps() -> List[Tuple[float, float]]:
        t_start = float(segments[0]["start"])
        t_end = max(eff_duration, float(segments[-1]["end"]))
        sorted_c = sorted(chosen, key=lambda x: x["start_time"])
        gaps: List[Tuple[float, float]] = []
        cursor = t_start
        for item in sorted_c:
            if float(item["start_time"]) > cursor + 0.5:
                gaps.append((cursor, float(item["start_time"])))
            cursor = max(cursor, float(item["end_time"]))
        if t_end > cursor + 0.5:
            gaps.append((cursor, t_end))
        return gaps

    def _fill_unused_gaps(min_gap_dur: float) -> None:
        if len(chosen) >= num_clips or n < 1:
            return
        min_allowed = max(8.0, float(min_gap_dur))
        gap_cands: List[Dict] = []
        for gap_lo, gap_hi in _unused_timeline_gaps():
            if gap_hi - gap_lo < min_allowed:
                continue
            seg_indices = [
                si
                for si in range(n)
                if float(segments[si]["start"]) >= gap_lo + 0.15
                and float(segments[si]["end"]) <= gap_hi - 0.35
            ]
            if not seg_indices:
                continue
            pos = 0
            while pos < len(seg_indices):
                s_idx = seg_indices[pos]
                e_pos = pos
                start_t = float(segments[s_idx]["start"])
                while (
                    e_pos + 1 < len(seg_indices)
                    and float(segments[seg_indices[e_pos + 1]]["end"]) - start_t <= eff_max_s
                ):
                    e_pos += 1
                    cur_d = float(segments[seg_indices[e_pos]]["end"]) - start_t
                    if cur_d >= min_allowed and _is_natural_break(seg_indices[e_pos]):
                        break
                e_idx = seg_indices[e_pos]
                span = float(segments[e_idx]["end"]) - start_t
                if span >= min_allowed:
                    before_len = len(raw_candidates)
                    _append_candidate(s_idx, e_idx)
                    if len(raw_candidates) > before_len:
                        cand = raw_candidates[-1]
                        cand["start_time"] = round(max(gap_lo, float(cand["start_time"])), 2)
                        cand["end_time"] = round(min(gap_hi, float(cand["end_time"])), 2)
                        if cand["end_time"] - cand["start_time"] >= min_allowed:
                            _compute_cand_rank(cand)
                            gap_cands.append(cand)
                step_next = start_t + max(10.0, span * 0.65)
                nxt_pos = pos + 1
                while nxt_pos < len(seg_indices) and float(segments[seg_indices[nxt_pos]]["start"]) < step_next:
                    nxt_pos += 1
                pos = nxt_pos

        gap_cands.sort(key=lambda x: x["_raw_rank"], reverse=True)
        for cand in gap_cands:
            if len(chosen) >= num_clips:
                break
            if _is_eligible(cand, chosen, 0.0, 1.0):
                chosen.append(cand)

    # Pass 5 (unused gap filler): fill unused stretches strictly without overlapping
    if len(chosen) < num_clips:
        _fill_unused_gaps(min_req)
    if len(chosen) < num_clips:
        short_floor = max(12.0, min(min_req, min_clip_s * 0.6))
        if short_floor < min_req - 0.5:
            _fill_unused_gaps(short_floor)

    chosen.sort(key=lambda x: x["_raw_rank"], reverse=True)
    return [
        {
            "start_time": c["start_time"],
            "end_time": c["end_time"],
            "peak_time": c["peak_time"],
            "score": None,
            "title": "",
            "caption": "",
            "clip_mode": "zero_api",
            "signal_tags": c.get("signal_tags") or ["Moment Peak"],
            "_rank_score": round(float(c["_raw_rank"]), 4),
        }
        for c in chosen[:num_clips]
    ]
