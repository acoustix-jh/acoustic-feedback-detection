cat > detect_mixed_feedback.py <<'PY'
from pathlib import Path
import csv

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks


# ==========================================
# Experiment settings
# ==========================================

DATA_DIR = Path("mixed_dataset")

FEEDBACK_START_SEC = 3.0
FEEDBACK_END_SEC = 8.0

WINDOW_MS = 100.0
OVERLAP = 0.5

# Paper uses multiple candidate spectral peaks.
NUM_CANDIDATES = 4

# Experimentally validated feedback frequencies
TARGET_FREQUENCIES = {
    "fb01": 130.0,
    "fb02": 762.0,
}

# With 100 ms window at 48 kHz:
# FFT resolution = 10 Hz.
TARGET_TOLERANCE_HZ = 15.0

EPS = 1e-20


# ==========================================
# Audio loading
# ==========================================

def load_wav_mono(path):
    fs, x = wavfile.read(path)

    if x.ndim > 1:
        x = np.mean(x, axis=1)

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        scale = max(abs(info.min), abs(info.max))
        x = x.astype(np.float64) / scale
    else:
        x = x.astype(np.float64)

    return fs, x


# ==========================================
# Candidate peak selection
# ==========================================

def select_candidates(magnitude, num_candidates):
    peaks, _ = find_peaks(magnitude)

    # DC 제외
    peaks = peaks[peaks > 0]

    if len(peaks) == 0:
        return np.array([], dtype=int)

    order = np.argsort(
        magnitude[peaks]
    )[::-1]

    return peaks[
        order[:num_candidates]
    ]


# ==========================================
# PAPR / PHPR / PNPR
# ==========================================

def papr_db(magnitude, power, k):
    """
    PAPR implementation used in the previous
    feedback_features.py script.

    This follows the printed equation in the paper
    for traceability.
    """

    average_spectrum = np.mean(magnitude)

    return 10.0 * np.log10(
        (power[k] + EPS)
        /
        (average_spectrum + EPS)
    )


def phpr_db(power, k, m):
    harmonic_bin = m * k

    if harmonic_bin >= len(power):
        return np.nan

    return 10.0 * np.log10(
        (power[k] + EPS)
        /
        (power[harmonic_bin] + EPS)
    )


def pnpr_db(power, k, offset):
    values = []

    left = k - offset
    right = k + offset

    if left >= 0:
        values.append(
            10.0 * np.log10(
                (power[k] + EPS)
                /
                (power[left] + EPS)
            )
        )

    if right < len(power):
        values.append(
            10.0 * np.log10(
                (power[k] + EPS)
                /
                (power[right] + EPS)
            )
        )

    if len(values) == 0:
        return np.nan

    # conservative value:
    # weaker side becomes representative
    return min(values)


# ==========================================
# Analyze one mixed file
# ==========================================

def analyze_file(path, target_frequency):
    fs, x = load_wav_mono(path)

    frame_size = int(
        fs * WINDOW_MS / 1000.0
    )

    hop_size = int(
        frame_size * (1.0 - OVERLAP)
    )

    window = np.hanning(frame_size)

    frequencies = np.fft.rfftfreq(
        frame_size,
        d=1.0 / fs
    )

    rows = []

    for frame_index, start in enumerate(
        range(
            0,
            len(x) - frame_size + 1,
            hop_size
        )
    ):
        frame = x[
            start:start + frame_size
        ]

        time_sec = start / fs

        spectrum = np.fft.rfft(
            frame * window
        )

        magnitude = np.abs(
            spectrum
        )

        power = magnitude ** 2

        candidates = select_candidates(
            magnitude,
            NUM_CANDIDATES
        )

        if len(candidates) == 0:
            continue

        candidate_freqs = frequencies[
            candidates
        ]

        differences = np.abs(
            candidate_freqs
            -
            target_frequency
        )

        closest_index = int(
            np.argmin(differences)
        )

        closest_bin = int(
            candidates[closest_index]
        )

        closest_frequency = float(
            frequencies[closest_bin]
        )

        frequency_error = abs(
            closest_frequency
            -
            target_frequency
        )

        target_found = (
            frequency_error
            <= TARGET_TOLERANCE_HZ
        )

        # rank: 1 = strongest candidate
        target_rank = (
            closest_index + 1
            if target_found
            else None
        )

        if target_found:
            papr = papr_db(
                magnitude,
                power,
                closest_bin
            )

            phpr2 = phpr_db(
                power,
                closest_bin,
                2
            )

            phpr3 = phpr_db(
                power,
                closest_bin,
                3
            )

            # logical conjunction에서 가장 약한 값
            phpr_min = np.nanmin(
                [phpr2, phpr3]
            )

            pnpr_values = []

            for offset in [2, 3, 4]:
                pnpr_values.append(
                    pnpr_db(
                        power,
                        closest_bin,
                        offset
                    )
                )

            pnpr_min = np.nanmin(
                pnpr_values
            )

        else:
            papr = np.nan
            phpr_min = np.nan
            pnpr_min = np.nan

        if (
            FEEDBACK_START_SEC
            <= time_sec
            <
            FEEDBACK_END_SEC
        ):
            section = "feedback"

        else:
            section = "clean"

        rows.append({
            "file": path.name,
            "frame": frame_index,
            "time_sec": time_sec,
            "section": section,
            "target_frequency_hz": target_frequency,
            "candidate_found": target_found,
            "candidate_frequency_hz": (
                closest_frequency
                if target_found
                else ""
            ),
            "candidate_rank": (
                target_rank
                if target_found
                else ""
            ),
            "papr_db": (
                papr
                if target_found
                else ""
            ),
            "phpr_min_db": (
                phpr_min
                if target_found
                else ""
            ),
            "pnpr_min_db": (
                pnpr_min
                if target_found
                else ""
            ),
        })

    return fs, frame_size, rows


# ==========================================
# Summary
# ==========================================

def summarize(rows):
    result = {}

    for section in [
        "clean",
        "feedback"
    ]:
        section_rows = [
            row
            for row in rows
            if row["section"] == section
        ]

        found_rows = [
            row
            for row in section_rows
            if row["candidate_found"]
        ]

        total = len(section_rows)
        found = len(found_rows)

        hit_rate = (
            100.0 * found / total
            if total > 0
            else 0.0
        )

        def median_value(key):
            values = [
                float(row[key])
                for row in found_rows
                if row[key] != ""
            ]

            if len(values) == 0:
                return np.nan

            return float(
                np.median(values)
            )

        result[section] = {
            "total_frames": total,
            "candidate_frames": found,
            "hit_rate_percent": hit_rate,
            "papr_median_db": median_value(
                "papr_db"
            ),
            "phpr_median_db": median_value(
                "phpr_min_db"
            ),
            "pnpr_median_db": median_value(
                "pnpr_min_db"
            ),
        }

    return result


# ==========================================
# Main
# ==========================================

def main():
    mixed_files = sorted(
        DATA_DIR.glob(
            "*_fmr-5dB.wav"
        )
    )

    if len(mixed_files) == 0:
        print(
            "No -5 dB mixed WAV files were found in:",
            DATA_DIR
        )
        return

    all_frame_rows = []
    summary_rows = []

    print()
    print("========================================")
    print(" Mixed Feedback Detection Experiment")
    print("========================================")

    for path in mixed_files:
        if "_fb01_" in path.name:
            feedback_id = "fb01"

        elif "_fb02_" in path.name:
            feedback_id = "fb02"

        else:
            print(
                "Skipping unknown file:",
                path.name
            )
            continue

        target_frequency = (
            TARGET_FREQUENCIES[
                feedback_id
            ]
        )

        fs, frame_size, rows = analyze_file(
            path,
            target_frequency
        )

        summary = summarize(
            rows
        )

        all_frame_rows.extend(
            rows
        )

        clean = summary["clean"]
        feedback = summary["feedback"]

        summary_row = {
            "file": path.name,
            "target_frequency_hz": target_frequency,
            "clean_hit_rate_percent":
                clean["hit_rate_percent"],
            "feedback_hit_rate_percent":
                feedback["hit_rate_percent"],
            "clean_papr_median_db":
                clean["papr_median_db"],
            "feedback_papr_median_db":
                feedback["papr_median_db"],
            "clean_phpr_median_db":
                clean["phpr_median_db"],
            "feedback_phpr_median_db":
                feedback["phpr_median_db"],
            "clean_pnpr_median_db":
                clean["pnpr_median_db"],
            "feedback_pnpr_median_db":
                feedback["pnpr_median_db"],
        }

        summary_rows.append(
            summary_row
        )

        print()
        print(path.name)
        print(
            "Target frequency:",
            target_frequency,
            "Hz"
        )

        print(
            "Clean candidate hit rate:",
            f"{clean['hit_rate_percent']:.1f}%"
        )

        print(
            "Feedback candidate hit rate:",
            f"{feedback['hit_rate_percent']:.1f}%"
        )

        print(
            "PAPR median "
            f"(clean → feedback): "
            f"{clean['papr_median_db']:.2f} "
            "→ "
            f"{feedback['papr_median_db']:.2f} dB"
        )

        print(
            "PHPR median "
            f"(clean → feedback): "
            f"{clean['phpr_median_db']:.2f} "
            "→ "
            f"{feedback['phpr_median_db']:.2f} dB"
        )

        print(
            "PNPR median "
            f"(clean → feedback): "
            f"{clean['pnpr_median_db']:.2f} "
            "→ "
            f"{feedback['pnpr_median_db']:.2f} dB"
        )

    # --------------------------------------
    # Save frame-level CSV
    # --------------------------------------

    frame_csv = DATA_DIR / (
        "detection_frames.csv"
    )

    with open(
        frame_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=all_frame_rows[
                0
            ].keys()
        )

        writer.writeheader()
        writer.writerows(
            all_frame_rows
        )

    # --------------------------------------
    # Save summary CSV
    # --------------------------------------

    summary_csv = DATA_DIR / (
        "detection_summary.csv"
    )

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=summary_rows[
                0
            ].keys()
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    print()
    print("========================================")
    print("Analysis complete")
    print("========================================")

    print(
        "Frame results:",
        frame_csv
    )

    print(
        "Summary:",
        summary_csv
    )


if __name__ == "__main__":
    main()
PY
