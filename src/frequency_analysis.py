import argparse
import numpy as np
from scipy.io import wavfile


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


def analyze_frequency(
    path,
    window_sec=1.0,
    overlap=0.5,
    min_frequency=20.0
):
    fs, x = load_wav_mono(path)

    frame_size = int(fs * window_sec)
    hop_size = int(frame_size * (1.0 - overlap))

    window = np.hanning(frame_size)

    frequencies = np.fft.rfftfreq(
        frame_size,
        d=1.0 / fs
    )

    detected_frequencies = []

    print()
    print("=== Frequency Analysis ===")
    print(f"Sample rate: {fs} Hz")
    print(f"Frame length: {frame_size} samples")
    print(f"FFT resolution: {fs / frame_size:.2f} Hz")
    print()

    frame_number = 0

    for start in range(
        0,
        len(x) - frame_size + 1,
        hop_size
    ):
        frame = x[start:start + frame_size]

        spectrum = np.fft.rfft(
            frame * window
        )

        magnitude = np.abs(spectrum)

        valid = frequencies >= min_frequency

        valid_indices = np.where(valid)[0]

        peak_index = valid_indices[
            np.argmax(
                magnitude[valid_indices]
            )
        ]

        peak_frequency = frequencies[
            peak_index
        ]

        detected_frequencies.append(
            peak_frequency
        )

        start_time = start / fs
        end_time = (
            start + frame_size
        ) / fs

        print(
            f"Frame {frame_number:02d} "
            f"({start_time:.1f} ~ {end_time:.1f} s) : "
            f"{peak_frequency:.1f} Hz"
        )

        frame_number += 1

    if len(detected_frequencies) == 0:
        print("No valid frame was found.")
        return

    rounded = np.round(
        detected_frequencies,
        1
    )

    values, counts = np.unique(
        rounded,
        return_counts=True
    )

    dominant = values[
        np.argmax(counts)
    ]

    print()
    print("=== Result ===")
    print(
        "Most frequent dominant frequency:",
        dominant,
        "Hz"
    )


def main():
    parser = argparse.ArgumentParser(
        description="FFT-based dominant frequency analysis"
    )

    parser.add_argument(
        "wav",
        help="Input WAV file"
    )

    parser.add_argument(
        "--window-sec",
        type=float,
        default=1.0,
        help="Frame length in seconds"
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Frame overlap ratio"
    )

    args = parser.parse_args()

    analyze_frequency(
        args.wav,
        window_sec=args.window_sec,
        overlap=args.overlap
    )


if __name__ == "__main__":
    main()
