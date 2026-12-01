# cvos-nato-tactile-bridge

**Zero-dependency embedded haptics & safety-gating companion Proof-of-Concept** addressing open field-deployment bottlenecks in:
> *"Soft Multiaxial Strain Mapping Interface with AI-Driven Decoding for Silent Speech in Noise"*  
> Sunguk Hong, Junyoung Yoo, and Sung-Min Park — *Cyborg and Bionic Systems* (2026, POSTECH)

---

## Paper Section Mapping & Engineering Gaps Addressed

While the soft multiaxial strain-mapping choker achieves **33.75 dB SNR** at a **50 Hz** sampling rate (`<60 Hz` throat muscle bandwidth, Page 16) and **3.0 ms** (`0.003 s`) distilled CNN-Transformer inference latency (Page 9), the authors document three hardware-to-human interface limitations:

| Paper Reference | Documented Bottleneck | Companion Module Solution |
| :--- | :--- | :--- |
| **Fig. 5C (Pages 11–12)** | Loose choker preload (`Tightness 1`, `<= 34.5 px` initial intermarker distance) drops decoding accuracy as low as **29.41%** under loud effort (vs. **89.47%** at `Tightness 2` [`34.6–37.8 px`] and up to **100.0%** at `Tightness 3` [`>= 37.9 px`]). | **`evaluate_strap_fit()`**: Closed-loop haptic fit-calibration guard that triggers `"fit_alert_triggered": true` with `"two_firm_collar_taps"` whenever `Tightness 1` is detected. |
| **Pages 12 & 15** | Server-side Text-to-Speech (TTS) audio output is masked in `90 dB` ambient noise and inaccessible to deafblind operators. | **`encode_nato_tactile()`**: Deterministic 26-word NATO phonetic (*Alpha*–*Zulu*) vibrotactile pulse-rhythm + 6-dot Unicode Braille output bridge (`\u2801`–`\u283a`). |
| **Fig. 5G (Pages 11–12, 16)** | Non-speech neck kinematics degrade accuracy from **85.80%** (`static`) to **62.26%** (`walking`), **60.23%** (`head_left_right`), and **39.72%** (`head_up_down`). | **`compile_cvos_packet()`**: Motion-aware confidence gating (`static`: `0.75`, `walking`: `0.88`, `head_left_right`: `0.88`, `head_up_down`: `0.92`) that halts auto-transmission (`"needs_haptic_confirmation"`). |

---

## CLI Usage (Python 3.8+ Standard Library Only)

No third-party `pip` packages are required.

### 1. Run the 5-Case Validation Demo Suite
```bash
python cvos_nato_tactile_bridge.py --demo
```

### 2. Decode a Specific NATO Sequence with Telemetry
```bash
python cvos_nato_tactile_bridge.py --nato "Bravo Romeo" --intermarker-px 36.3 --motion static --noise-db 90
```

### 3. Pipe Decoded Tokens via `stdin`
```bash
echo "Alpha Tango" | python cvos_nato_tactile_bridge.py --intermarker-px 36.3
```

### 4. Run Unit Tests
```bash
python -m unittest test_cvos_nato_tactile_bridge.py -v
```

---

## Sample JSON Output (`--nato "Bravo Romeo" --intermarker-px 36.3 --motion static --noise-db 90`)

```json
{
  "protocol": "CVOS-NATO-TACTILE-BRIDGE/1.0",
  "paper_telemetry": {
    "paper": "Hong, Yoo, & Park (Cyborg and Bionic Systems, 2026, POSTECH)",
    "sampling_rate_hz": 50.0,
    "frame_budget_ms": 20.0,
    "distilled_inference_ms": 3.0,
    "cvos_optical_snr_db": 33.75
  },
  "status": "transmitted_tactile_verified",
  "auto_transmit_approved": true,
  "fit_calibration_guard": {
    "intermarker_px": 36.3,
    "vocal_effort": "moderate",
    "tightness_tier": "Tightness 2",
    "fit_classification": "optimal",
    "paper_benchmark_accuracy_pct": 89.47,
    "fit_alert_triggered": false,
    "haptic_cue": "single_soft_confirmation_tick",
    "actuator_directive": {
      "cue_id": "single_soft_confirmation_tick",
      "pulse_sequence_ms": [60],
      "carrier_hz": 200,
      "duty_cycle_pct": 40,
      "wearer_action": "Optimal strain coupling verified; ready for silent speech decoding."
    }
  },
  "motion_safety_gate": {
    "motion_state": "static",
    "paper_motion_accuracy_pct": 85.8,
    "decoder_confidence": 0.92,
    "required_confidence_threshold": 0.75,
    "gate_passed": true,
    "block_reasons": [],
    "safety_haptic_cue": null
  },
  "acoustic_environment": {
    "ambient_noise_db": 90.0,
    "server_tts_audible": false,
    "active_output_mode": "tactile_braille_primary",
    "optical_snr_advantage_db": 58.75
  },
  "timing_telemetry": {
    "distilled_inference_ms": 3.0,
    "compiler_ms": 0.038,
    "end_to_end_compute_ms": 3.038,
    "within_50hz_20ms_budget": true
  },
  "tactile_braille_output": {
    "dispatched": true,
    "active_payload": {
      "normalized_nato": "BRAVO ROMEO",
      "word_count": 2,
      "braille_unicode_stream": "⠃⠗",
      "total_tactile_duration_ms": 1730,
      "words": [
        {
          "nato_word": "BRAVO",
          "letter": "B",
          "braille_unicode": "⠃",
          "braille_dots": [1, 2],
          "rhythm_pattern": "LSSS"
        },
        {
          "nato_word": "ROMEO",
          "letter": "R",
          "braille_unicode": "⠗",
          "braille_dots": [1, 2, 3, 5],
          "rhythm_pattern": "SLS"
        }
      ]
    },
    "held_candidate_payload": null
  }
}
```

---

## Honest Scope & Engineering Caveats

* **Middleware Control Layer Only:** This repository provides the deterministic safety-gating, fit-guard, and tactile/Braille encoding engine. It assumes upstream 50 Hz optical strain-marker tracking and downstream MCU PWM/I2C haptic driver firmware (e.g., DRV2605L LRA driver).
* **Kinematic Thresholding vs. Hardware IMU:** Dynamic confidence gating prevents false transmissions during `head_up_down` (`39.72%` paper baseline) and `walking` (`62.26%`), but software gating alone cannot recover corrupted strain frames without co-located IMU artifact cancellation.
* **Cutaneous Tactile Bandwidth:** While neural decoding and packet compilation execute in `~3.04 ms` (well inside the `20.0 ms` frame budget), physical vibrotactile playback (`80–220 ms` pulses) operates on an asynchronous MCU ring buffer governed by human skin temporal resolution.
