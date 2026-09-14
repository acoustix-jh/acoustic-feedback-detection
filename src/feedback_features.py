import argparse
import csv
import numpy as np

from scipy.io import wavfile
from scipy.signal import find_peaks


EPS = 1e-20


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


def select_candidate_peaks(
    magnitude,
    num_candidates
):
    """
    Select the strongest local spectral peaks.

    The paper states that N spectral peaks are selected
    as candidate howling components.

    scipy.signal.find_peaks is used here as the
    peak-picking implementation.
    """

    peaks, _ = find_peaks(magnitude)

    # Exclude DC
    peaks = peaks[peaks > 0]

    if len(peaks) == 0:
        return np.array([], dtype=int)

    order = np.argsort(
        magnitude[peaks]
    )[::-1]

    return peaks[
        order[:num_candidates]
    ]


def calculate_papr(
    magnitude_full,
    power_full,
    candidate_bin
):
    """
    PAPR based on Eq. (3)-(4) as printed in the paper.

    PAPR =
        10 log10(
            |Y(candidate)|^2
            /
            mean(|Y(k)|)
        )

    NOTE:
    Eq. (4) in the paper uses the mean magnitude,
    not mean squared magnitude.
    This implementation follows the printed equation
    literally for traceability.
    """

    average_spectrum = np.mean(
        magnitude_full
    )

    value = 10.0 * np.log10(
        (power_full[candidate_bin] + EPS)
        /
        (average_spectrum + EPS)
    )

    return value


def calculate_phpr(
    power_full,
    candidate_bin,
    harmonic_index
):
    """
    PHPR based on Eq. (5).

    PHPR =
        10 log10(
            |Y(w_i)|^2
            /
            |Y(m * w_i)|^2
        )
    """

    harmonic_bin = (
        harmonic_index
        *
        candidate_bin
    )

    if harmonic_bin >= len(power_full):
        return None

    value = 10.0 * np.log10(
        (power_full[candidate_bin] + EPS)
        /
        (power_full[harmonic_bin] + EPS)
    )

    return value


def calculate_pnpr(
    power_full,
    candidate_bin,
    neighbor_offset
):
    """
    PNPR based on Eq. (6).

    The ratio is calculated for neighboring
    FFT bins around the candidate frequency.
    """

    results = {}

    left_bin = (
        candidate_bin
        -
        neighbor_offset
    )

    right_bin = (
        candidate_bin
        +
        neighbor_offset
    )

    if left_bin >= 0:
        results["minus"] = (
            10.0
            *
            np.log10(
                (
                    power_full[candidate_bin]
                    + EPS
                )
                /
                (
                    power_full[left_bin]
                    + EPS
                )
            )
        )
    else:
        results["minus"] = None

    if right_bin < len(power_full):
        results["plus"] = (
            10.0
            *
            np.log10(
                (
                    power_full[candidate_bin]
                    + EPS
                )
                /
                (
                    power_full[right_bin]
                    + EPS
                )
            )
        )
    else:
        results["plus"] = None

    return results


def analyze_features(
    path,
    window_ms=100.0,
    overlap=0.5,
    num_candidates=4
):
    fs, x = load_wav_mono(path)

    frame_size = int(
        fs
        *
        window_ms
        /
        1000.0
    )

    hop_size = int(
        frame_size
        *
        (1.0 - overlap)
    )

    window = np.hanning(
        frame_size
    )

    frequencies = np.fft.fftfreq(
        frame_size,
        d=1.0 / fs
    )

    positive_size = (
        frame_size // 2
    )

    results = []

    print()
    print("=== Feedback Feature Analysis ===")
    print(f"Sample rate: {fs} Hz")
    print(
        f"Frame length: "
        f"{frame_size} samples"
    )
    print(
        f"FFT resolution: "
        f"{fs / frame_size:.2f} Hz"
    )
    print(
        f"Candidate peaks per frame: "
        f"{num_candidates}"
    )
    print()

    frame_number = 0

    for start in range(
        0,
        len(x) - frame_size + 1,
        hop_size
    ):
        frame = x[
            start:
            start + frame_size
        ]

        spectrum_full = np.fft.fft(
            frame * window
        )

        magnitude_full = np.abs(
            spectrum_full
        )

        power_full = (
            magnitude_full ** 2
        )

        magnitude_positive = (
            magnitude_full[
                :positive_size
            ]
        )

        candidates = select_candidate_peaks(
            magnitude_positive,
            num_candidates
        )

        for rank, candidate_bin in enumerate(
            candidates,
            start=1
        ):
            frequency = frequencies[
                candidate_bin
            ]

            papr = calculate_papr(
                magnitude_full,
                power_full,
                candidate_bin
            )

            phpr_2 = calculate_phpr(
                power_full,
                candidate_bin,
                2
            )

            phpr_3 = calculate_phpr(
                power_full,
                candidate_bin,
                3
            )

            pnpr_2 = calculate_pnpr(
                power_full,
                candidate_bin,
                2
            )

            pnpr_3 = calculate_pnpr(
                power_full,
                candidate_bin,
                3
            )

            pnpr_4 = calculate_pnpr(
                power_full,
                candidate_bin,
                4
            )

            row = {
                "frame": frame_number,
                "time_sec": start / fs,
                "candidate_rank": rank,
                "frequency_hz": frequency,
                "papr_db": papr,
                "phpr_m2_db": phpr_2,
                "phpr_m3_db": phpr_3,
                "pnpr_minus2_db": pnpr_2["minus"],
                "pnpr_plus2_db": pnpr_2["plus"],
                "pnpr_minus3_db": pnpr_3["minus"],
                "pnpr_plus3_db": pnpr_3["plus"],
                "pnpr_minus4_db": pnpr_4["minus"],
                "pnpr_plus4_db": pnpr_4["plus"],
            }

            results.append(row)

        frame_number += 1

    return results


def save_csv(
    results,
    output_path
):
    if len(results) == 0:
        print(
            "No feature results were generated."
        )
        return

    fieldnames = list(
        results[0].keys()
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(
            results
        )

    print()
    print(
        "Saved feature results:",
        output_path
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "PAPR / PHPR / PNPR "
            "feature extraction"
        )
    )

    parser.add_argument(
        "wav",
        help="Input WAV file"
    )

    parser.add_argument(
        "--window-ms",
        type=float,
        default=100.0
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--num-candidates",
        type=int,
        default=4
    )

    parser.add_argument(
        "--output",
        default="feedback_features.csv"
    )

    args = parser.parse_args()

    results = analyze_features(
        args.wav,
        window_ms=args.window_ms,
        overlap=args.overlap,
        num_candidates=args.num_candidates
    )

    save_csv(
        results,
        args.output
    )


if __name__ == "__main__":
    main()
