# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.

import argparse
import json
import math
import sys
import time

# Paper Telemetry & Experimental Constants
# Reference: Hong, Yoo, & Park, "Soft Multiaxial Strain Mapping Interface with AI-Driven
# Decoding for Silent Speech in Noise", Cyborg and Bionic Systems (2026), POSTECH.
SAMPLING_RATE_HZ = 50.0  # <60 Hz throat muscle signal bandwidth (Page 16)
FRAME_BUDGET_MS = round(1000.0 / SAMPLING_RATE_HZ, 2)  # 20.0 ms inter-sample budget
DISTILLED_INFERENCE_MS = 3.0  # 0.003 s distilled CNN-Transformer inference latency (Page 9)
CVOS_OPTICAL_SNR_DB = 33.75  # Optical multiaxial strain SNR reference (Page 9)

# Strap Tightness Calibration via Initial Intermarker Distance (Fig. 5C, Page 11)
TIGHTNESS_1_MAX_PX = 34.5  # <= 34.5 px: Loose fit (accuracy drops to 29.41% under loud effort)
TIGHTNESS_2_MIN_PX = 34.6  # 34.6 - 37.8 px: Optimal fit (89.47% accuracy)
TIGHTNESS_2_MAX_PX = 37.8
TIGHTNESS_3_MIN_PX = 37.9  # >= 37.9 px: Tight fit (up to 100.0% accuracy at moderate effort)

# Motion Artifact Accuracy Benchmarks & Dynamic Confidence Thresholds (Fig. 5G, Page 11-12, 16)
MOTION_BENCHMARKS = {
    "static": {"paper_accuracy_pct": 85.80, "confidence_threshold": 0.75},
    "walking": {"paper_accuracy_pct": 62.26, "confidence_threshold": 0.88},
    "head_left_right": {"paper_accuracy_pct": 60.23, "confidence_threshold": 0.88},
    "head_up_down": {"paper_accuracy_pct": 39.72, "confidence_threshold": 0.92},
}

# Deterministic 26-Word NATO Phonetic Alphabet -> Tactile Rhythm + 6-Dot Unicode Braille Bridge
# Pulse symbols: "S" = Short pulse (80 ms @ 190 Hz), "L" = Long pulse (220 ms @ 135 Hz)
# Intra-letter gap = 70 ms, Inter-word pause = 240 ms
NATO_TACTILE_MAP = {
    "ALPHA": {"letter": "A", "braille": "\u2801", "dots": [1], "rhythm": ["S", "L"]},
    "BRAVO": {"letter": "B", "braille": "\u2803", "dots": [1, 2], "rhythm": ["L", "S", "S", "S"]},
    "CHARLIE": {"letter": "C", "braille": "\u2809", "dots": [1, 4], "rhythm": ["L", "S", "L", "S"]},
    "DELTA": {"letter": "D", "braille": "\u2819", "dots": [1, 4, 5], "rhythm": ["L", "S", "S"]},
    "ECHO": {"letter": "E", "braille": "\u2811", "dots": [1, 5], "rhythm": ["S"]},
    "FOXTROT": {"letter": "F", "braille": "\u280b", "dots": [1, 2, 4], "rhythm": ["S", "S", "L", "S"]},
    "GOLF": {"letter": "G", "braille": "\u281b", "dots": [1, 2, 4, 5], "rhythm": ["L", "L", "S"]},
    "HOTEL": {"letter": "H", "braille": "\u2813", "dots": [1, 2, 5], "rhythm": ["S", "S", "S", "S"]},
    "INDIA": {"letter": "I", "braille": "\u280a", "dots": [2, 4], "rhythm": ["S", "S"]},
    "JULIETT": {"letter": "J", "braille": "\u281a", "dots": [2, 4, 5], "rhythm": ["S", "L", "L", "L"]},
    "KILO": {"letter": "K", "braille": "\u2805", "dots": [1, 3], "rhythm": ["L", "S", "L"]},
    "LIMA": {"letter": "L", "braille": "\u2807", "dots": [1, 2, 3], "rhythm": ["S", "L", "S", "S"]},
    "MIKE": {"letter": "M", "braille": "\u280d", "dots": [1, 3, 4], "rhythm": ["L", "L"]},
    "NOVEMBER": {"letter": "N", "braille": "\u281d", "dots": [1, 3, 4, 5], "rhythm": ["L", "S"]},
    "OSCAR": {"letter": "O", "braille": "\u2815", "dots": [1, 3, 5], "rhythm": ["L", "L", "L"]},
    "PAPA": {"letter": "P", "braille": "\u280f", "dots": [1, 2, 3, 4], "rhythm": ["S", "L", "L", "S"]},
    "QUEBEC": {"letter": "Q", "braille": "\u281f", "dots": [1, 2, 3, 4, 5], "rhythm": ["L", "L", "S", "L"]},
    "ROMEO": {"letter": "R", "braille": "\u2817", "dots": [1, 2, 3, 5], "rhythm": ["S", "L", "S"]},
    "SIERRA": {"letter": "S", "braille": "\u280e", "dots": [2, 3, 4], "rhythm": ["S", "S", "S"]},
    "TANGO": {"letter": "T", "braille": "\u281e", "dots": [2, 3, 4, 5], "rhythm": ["L"]},
    "UNIFORM": {"letter": "U", "braille": "\u2825", "dots": [1, 3, 6], "rhythm": ["S", "S", "L"]},
    "VICTOR": {"letter": "V", "braille": "\u2827", "dots": [1, 2, 3, 6], "rhythm": ["S", "S", "S", "L"]},
    "WHISKEY": {"letter": "W", "braille": "\u283a", "dots": [2, 4, 5, 6], "rhythm": ["S", "L", "L"]},
    "XRAY": {"letter": "X", "braille": "\u282d", "dots": [1, 3, 4, 6], "rhythm": ["L", "S", "S", "L"]},
    "YANKEE": {"letter": "Y", "braille": "\u283d", "dots": [1, 3, 4, 5, 6], "rhythm": ["L", "S", "L", "L"]},
    "ZULU": {"letter": "Z", "braille": "\u2835", "dots": [1, 3, 5, 6], "rhythm": ["L", "L", "S", "S"]},
}

LETTER_TO_NATO = {meta["letter"]: word for word, meta in NATO_TACTILE_MAP.items()}


def evaluate_strap_fit(intermarker_px, vocal_effort="moderate"):
    """
    Closed-Loop Haptic Fit-Calibration Guard (Addresses Fig. 5C, Page 11-12).
    Evaluates Velcro choker preload via initial optical intermarker distance (px)
    and subvocal articulatory effort ('soft', 'moderate', 'loud').
    """
    if (
        not isinstance(intermarker_px, (int, float))
        or isinstance(intermarker_px, bool)
        or math.isnan(intermarker_px)
        or math.isinf(intermarker_px)
        or intermarker_px <= 0.0
    ):
        raise ValueError("intermarker_px must be a positive finite number.")

    effort = str(vocal_effort).strip().lower()
    if effort not in ("soft", "moderate", "loud"):
        raise ValueError("vocal_effort must be one of: 'soft', 'moderate', 'loud'.")

    px_val = round(float(intermarker_px), 2)

    if px_val <= TIGHTNESS_1_MAX_PX:
        tier = "Tightness 1"
        fit_state = "loose"
        expected_acc = 29.41 if effort == "loud" else 58.82
        fit_alert = True
        haptic_cue = "two_firm_collar_taps"
        actuator_directive = {
            "cue_id": "two_firm_collar_taps",
            "pulse_sequence_ms": [180, 120, 180],
            "carrier_hz": 160,
            "duty_cycle_pct": 95,
            "wearer_action": "Tighten Velcro choker until intermarker distance reaches >= 34.6 px before speaking.",
        }
    elif px_val < TIGHTNESS_3_MIN_PX:
        tier = "Tightness 2"
        fit_state = "optimal"
        expected_acc = 89.47
        fit_alert = False
        haptic_cue = "single_soft_confirmation_tick"
        actuator_directive = {
            "cue_id": "single_soft_confirmation_tick",
            "pulse_sequence_ms": [60],
            "carrier_hz": 200,
            "duty_cycle_pct": 40,
            "wearer_action": "Optimal strain coupling verified; ready for silent speech decoding.",
        }
    else:
        tier = "Tightness 3"
        fit_state = "tight"
        expected_acc = 100.0 if effort == "moderate" else 94.74
        fit_alert = False
        haptic_cue = "single_soft_confirmation_tick"
        actuator_directive = {
            "cue_id": "single_soft_confirmation_tick",
            "pulse_sequence_ms": [60],
            "carrier_hz": 200,
            "duty_cycle_pct": 40,
            "wearer_action": "High preload strain coupling active.",
        }

    return {
        "intermarker_px": px_val,
        "vocal_effort": effort,
        "tightness_tier": tier,
        "fit_classification": fit_state,
        "paper_benchmark_accuracy_pct": expected_acc,
        "fit_alert_triggered": fit_alert,
        "haptic_cue": haptic_cue,
        "actuator_directive": actuator_directive,
    }


def _tokenize_nato_input(nato_phrase):
    """Normalizes NATO phonetic words or single letters into canonical NATO keys."""
    if not isinstance(nato_phrase, str):
        raise ValueError("nato_phrase must be a string.")
    cleaned = nato_phrase.replace(",", " ").replace("-", " ").replace("_", " ").strip().upper()
    if not cleaned:
        raise ValueError("nato_phrase cannot be empty.")

    tokens = []
    for raw in cleaned.split():
        word = raw.replace(".", "")
        if word in NATO_TACTILE_MAP:
            tokens.append(word)
        elif len(word) == 1 and word in LETTER_TO_NATO:
            tokens.append(LETTER_TO_NATO[word])
        else:
            raise ValueError(
                f"Invalid NATO token '{raw}'. Expected one of the 26 NATO words (Alpha-Zulu) or A-Z."
            )
    return tokens


def encode_nato_tactile(nato_phrase):
    """
    26-Word NATO Phonetic Tactile & Braille Output Bridge (Addresses Page 12 & 15).
    Maps decoded NATO words into deterministic vibrotactile pulse patterns and
    6-dot Unicode Braille cells for silent non-audio reception in >= 90 dB noise.
    """
    tokens = _tokenize_nato_input(nato_phrase)

    word_packets = []
    braille_cells = []
    pulse_timeline = []
    cursor_ms = 0

    for w_idx, word in enumerate(tokens):
        entry = NATO_TACTILE_MAP[word]
        braille_cells.append(entry["braille"])
        word_pulses = []

        for p_idx, symbol in enumerate(entry["rhythm"]):
            duration_ms = 80 if symbol == "S" else 220
            freq_hz = 190 if symbol == "S" else 135
            pulse = {
                "word": word,
                "symbol": symbol,
                "start_ms": cursor_ms,
                "duration_ms": duration_ms,
                "gap_after_ms": 70 if p_idx < len(entry["rhythm"]) - 1 else 0,
                "frequency_hz": freq_hz,
                "intensity_pct": 85,
            }
            word_pulses.append(pulse)
            pulse_timeline.append(pulse)
            cursor_ms += duration_ms
            if p_idx < len(entry["rhythm"]) - 1:
                cursor_ms += 70  # Intra-character gap

        word_packets.append(
            {
                "nato_word": word,
                "letter": entry["letter"],
                "braille_unicode": entry["braille"],
                "braille_dots": list(entry["dots"]),
                "rhythm_pattern": "".join(entry["rhythm"]),
                "pulses": word_pulses,
            }
        )

        if w_idx < len(tokens) - 1:
            cursor_ms += 240  # Inter-word pause

    return {
        "normalized_nato": " ".join(tokens),
        "word_count": len(tokens),
        "braille_unicode_stream": "".join(braille_cells),
        "total_tactile_duration_ms": cursor_ms,
        "words": word_packets,
        "actuator_pulse_timeline": pulse_timeline,
    }


def compile_cvos_packet(
    nato_phrase,
    intermarker_px=36.3,
    motion="static",
    confidence=0.92,
    vocal_effort="moderate",
    noise_db=90.0,
    inference_ms=DISTILLED_INFERENCE_MS,
):
    """
    Motion-Artifact Safety Gating & End-to-End Telemetry Compiler (Addresses Page 11-12, 16).
    Combines strap fit calibration, motion-dependent confidence gating, and tactile/Braille
    synthesis while tracking overhead against the 20.0 ms (50 Hz) frame budget.
    """
    t_start = time.perf_counter()

    motion_key = str(motion).strip().lower()
    if motion_key not in MOTION_BENCHMARKS:
        raise ValueError(
            f"Unsupported motion state '{motion}'. Valid options: {list(MOTION_BENCHMARKS.keys())}."
        )

    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or math.isnan(confidence)
        or math.isinf(confidence)
        or not (0.0 <= float(confidence) <= 1.0)
    ):
        raise ValueError("confidence must be a float between 0.0 and 1.0.")

    fit_eval = evaluate_strap_fit(intermarker_px=intermarker_px, vocal_effort=vocal_effort)
    tactile_payload = encode_nato_tactile(nato_phrase=nato_phrase)

    motion_spec = MOTION_BENCHMARKS[motion_key]
    req_threshold = motion_spec["confidence_threshold"]
    conf_val = round(float(confidence), 3)

    # Server TTS audio becomes masked in high-noise environments (e.g., 90 dB, Page 12 & 15)
    noise_val = round(float(noise_db), 1)
    audio_tts_audible = noise_val < 70.0
    delivery_channel = "tactile_braille_primary" if not audio_tts_audible else "hybrid_audio_tactile"

    block_reasons = []
    if fit_eval["fit_alert_triggered"]:
        block_reasons.append(
            f"Loose choker detected ({fit_eval['tightness_tier']}, {fit_eval['intermarker_px']} px <= "
            f"{TIGHTNESS_1_MAX_PX} px); accuracy drops to {fit_eval['paper_benchmark_accuracy_pct']}%."
        )

    if conf_val < req_threshold:
        block_reasons.append(
            f"Confidence {conf_val:.2f} below '{motion_key}' safety gate {req_threshold:.2f} "
            f"(paper baseline accuracy: {motion_spec['paper_accuracy_pct']}%)."
        )

    if fit_eval["fit_alert_triggered"]:
        status = "needs_strap_recalibration"
        auto_transmit = False
        safety_haptic_cue = fit_eval["actuator_directive"]
    elif conf_val < req_threshold:
        status = "needs_haptic_confirmation"
        auto_transmit = False
        safety_haptic_cue = {
            "cue_id": "double_query_pulse",
            "pulse_sequence_ms": [100, 80, 100],
            "carrier_hz": 150,
            "duty_cycle_pct": 80,
            "wearer_action": "Motion artifact risk detected; repeat silent utterance or confirm via tap.",
        }
    else:
        status = "transmitted_tactile_verified"
        auto_transmit = True
        safety_haptic_cue = None

    compiler_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
    total_latency_ms = round(float(inference_ms) + compiler_ms, 4)

    # Acoustic SNR degrades inversely with ambient noise vs constant 33.75 dB optical strain SNR
    estimated_acoustic_snr_db = round(65.0 - noise_val, 2)
    optical_snr_advantage_db = round(CVOS_OPTICAL_SNR_DB - estimated_acoustic_snr_db, 2)

    return {
        "protocol": "CVOS-NATO-TACTILE-BRIDGE/1.0",
        "paper_telemetry": {
            "paper": "Hong, Yoo, & Park (Cyborg and Bionic Systems, 2026, POSTECH)",
            "sampling_rate_hz": SAMPLING_RATE_HZ,
            "frame_budget_ms": FRAME_BUDGET_MS,
            "distilled_inference_ms": round(float(inference_ms), 3),
            "cvos_optical_snr_db": CVOS_OPTICAL_SNR_DB,
        },
        "status": status,
        "auto_transmit_approved": auto_transmit,
        "fit_calibration_guard": fit_eval,
        "motion_safety_gate": {
            "motion_state": motion_key,
            "paper_motion_accuracy_pct": motion_spec["paper_accuracy_pct"],
            "decoder_confidence": conf_val,
            "required_confidence_threshold": req_threshold,
            "gate_passed": len(block_reasons) == 0,
            "block_reasons": block_reasons,
            "safety_haptic_cue": safety_haptic_cue,
        },
        "acoustic_environment": {
            "ambient_noise_db": noise_val,
            "server_tts_audible": audio_tts_audible,
            "active_output_mode": delivery_channel,
            "optical_snr_advantage_db": optical_snr_advantage_db,
        },
        "timing_telemetry": {
            "distilled_inference_ms": round(float(inference_ms), 3),
            "compiler_ms": compiler_ms,
            "end_to_end_compute_ms": total_latency_ms,
            "within_50hz_20ms_budget": total_latency_ms < FRAME_BUDGET_MS,
        },
        "tactile_braille_output": {
            "dispatched": auto_transmit,
            "active_payload": tactile_payload if auto_transmit else None,
            "held_candidate_payload": tactile_payload if not auto_transmit else None,
        },
    }


def run_demo_suite():
    """Runs the 5 canonical validation cases grounded in the paper's experimental edge cases."""
    cases = [
        {
            "case": 1,
            "title": "Optimal Static 'Oscar' at 90 dB Ambient Noise",
            "args": {
                "nato_phrase": "Oscar",
                "intermarker_px": 36.3,
                "motion": "static",
                "confidence": 0.94,
                "vocal_effort": "moderate",
                "noise_db": 90.0,
            },
        },
        {
            "case": 2,
            "title": "Loose Choker Tightness 1 Fit-Alert under Loud Effort",
            "args": {
                "nato_phrase": "Alpha",
                "intermarker_px": 33.8,
                "motion": "static",
                "confidence": 0.89,
                "vocal_effort": "loud",
                "noise_db": 90.0,
            },
        },
        {
            "case": 3,
            "title": "Multi-Word 'Lima Charlie' Silent Tactile & Braille Bridge at 90 dB Noise",
            "args": {
                "nato_phrase": "Lima Charlie",
                "intermarker_px": 38.5,
                "motion": "static",
                "confidence": 0.96,
                "vocal_effort": "moderate",
                "noise_db": 90.0,
            },
        },
        {
            "case": 4,
            "title": "head_up_down Motion Artifact Safety Gate (39.72% Baseline Risk)",
            "args": {
                "nato_phrase": "Delta",
                "intermarker_px": 36.5,
                "motion": "head_up_down",
                "confidence": 0.81,
                "vocal_effort": "moderate",
                "noise_db": 90.0,
            },
        },
        {
            "case": 5,
            "title": "Walking State NATO Sequence 'Bravo Romeo' Gated Below 0.88 Threshold",
            "args": {
                "nato_phrase": "Bravo Romeo",
                "intermarker_px": 36.2,
                "motion": "walking",
                "confidence": 0.84,
                "vocal_effort": "moderate",
                "noise_db": 90.0,
            },
        },
    ]

    reports = []
    for entry in cases:
        packet = compile_cvos_packet(**entry["args"])
        reports.append(
            {
                "case": entry["case"],
                "title": entry["title"],
                "compiler_ms": packet["timing_telemetry"]["compiler_ms"],
                "report": packet,
            }
        )
    return {"demo_cases_count": len(reports), "results": reports}


def _read_stdin():
    """Reads optional NATO phrase or JSON object from stdin when piped."""
    if sys.stdin is None or sys.stdin.isatty():
        return None
    raw = sys.stdin.read().strip()
    if not raw:
        return None
    if raw.startswith("{"):
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Piped JSON input must be a JSON object.")
        return data
    return {"nato_phrase": raw}


def main():
    parser = argparse.ArgumentParser(
        description="CVOS NATO Tactile & Braille Bridge (Hong, Yoo, & Park 2026 Companion PoC)"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the 5 self-contained validation scenarios and print JSON reports.",
    )
    parser.add_argument(
        "--nato",
        type=str,
        default=None,
        help="NATO phonetic word(s) or letters (e.g., 'Bravo Romeo').",
    )
    parser.add_argument(
        "--intermarker-px",
        type=float,
        default=36.3,
        help="Initial intermarker distance in pixels (Tightness 1 <=34.5, T2 34.6-37.8, T3 >=37.9).",
    )
    parser.add_argument(
        "--motion",
        type=str,
        default="static",
        choices=list(MOTION_BENCHMARKS.keys()),
        help="Wearer kinematic motion state.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.92,
        help="Neural decoder softmax confidence score [0.0 - 1.0].",
    )
    parser.add_argument(
        "--effort",
        type=str,
        default="moderate",
        choices=["soft", "moderate", "loud"],
        help="Articulatory muscle effort level.",
    )
    parser.add_argument(
        "--noise-db",
        type=float,
        default=90.0,
        help="Ambient acoustic noise floor in dB SPL.",
    )

    args = parser.parse_args()

    try:
        if args.demo:
            output = run_demo_suite()
        else:
            piped = _read_stdin()
            if piped is not None:
                phrase = args.nato or piped.get("nato_phrase") or piped.get("nato")
                if not phrase:
                    raise ValueError("Piped JSON must include 'nato_phrase' or 'nato', or pass --nato.")
                output = compile_cvos_packet(
                    nato_phrase=phrase,
                    intermarker_px=float(piped.get("intermarker_px", args.intermarker_px)),
                    motion=str(piped.get("motion", args.motion)),
                    confidence=float(piped.get("confidence", args.confidence)),
                    vocal_effort=str(piped.get("vocal_effort", args.effort)),
                    noise_db=float(piped.get("noise_db", args.noise_db)),
                )
            elif args.nato:
                output = compile_cvos_packet(
                    nato_phrase=args.nato,
                    intermarker_px=args.intermarker_px,
                    motion=args.motion,
                    confidence=args.confidence,
                    vocal_effort=args.effort,
                    noise_db=args.noise_db,
                )
            else:
                parser.print_help()
                sys.exit(1)

        print(json.dumps(output, indent=2, ensure_ascii=False))

    except ValueError as err:
        print(json.dumps({"status": "error", "message": str(err)}, indent=2), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
