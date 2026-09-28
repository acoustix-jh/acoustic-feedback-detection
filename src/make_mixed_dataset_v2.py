from pathlib import Path
import csv

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


TARGET_FS = 48000
MUSIC_DURATION_SEC = 11.0

FEEDBACK_INSERT_START_SEC = 5.0
FEEDBACK_INSERT_END_SEC = 6.0

FMR_DB = -5.0

MUSIC_FILES = {
    "classical": "classical.wav",
    "jazz": "jazz.wav",
    "rock": "rock.wav",
}

FEEDBACK_FILES = {
    "fb01": {
        "file": "feedback_case01.wav",
        "start_sec": 0.80,
        "end_sec": 1.80,
        "target_hz": 130.0,
    },

    "fb02": {
        "file": "feedback_case02.wav",
        "start_sec": 4.00,
        "end_sec": 5.00,
        "target_hz": 760.0,
    },
}

OUTPUT_DIR = Path("mixed_dataset_v2")


def load_audio(path):
    fs, x = wavfile.read(path)

    if x.ndim > 1:
        x = np.mean(x, axis=1)

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        scale = max(abs(info.min), abs(info.max))
        x = x.astype(np.float64) / scale
    else:
        x = x.astype(np.float64)

    if fs != TARGET_FS:
        x = resample_poly(
            x,
            TARGET_FS,
            fs
        )
        fs = TARGET_FS

    return fs, x


def rms(x):
    return np.sqrt(
        np.mean(x ** 2)
    )


def main():

    OUTPUT_DIR.mkdir(
        exist_ok=True
    )

    metadata = []

    music_samples = int(
        MUSIC_DURATION_SEC
        * TARGET_FS
    )

    insert_start = int(
        FEEDBACK_INSERT_START_SEC
        * TARGET_FS
    )

    insert_end = int(
        FEEDBACK_INSERT_END_SEC
        * TARGET_FS
    )

    insert_length = (
        insert_end - insert_start
    )

    for genre, music_file in MUSIC_FILES.items():

        fs, music = load_audio(
            music_file
        )

        if len(music) < music_samples:
            raise ValueError(
                f"{music_file} is shorter than 11 seconds."
            )

        music = music[
            :music_samples
        ]

        for fb_id, fb_info in FEEDBACK_FILES.items():

            _, feedback = load_audio(
                fb_info["file"]
            )

            fb_start = int(
                fb_info["start_sec"]
                * TARGET_FS
            )

            fb_end = int(
                fb_info["end_sec"]
                * TARGET_FS
            )

            feedback_segment = feedback[
                fb_start:fb_end
            ]

            if len(feedback_segment) != insert_length:
                raise ValueError(
                    f"Feedback segment length error: {fb_id}"
                )

            music_segment = music[
                insert_start:insert_end
            ]

            music_rms = rms(
                music_segment
            )

            feedback_rms = rms(
                feedback_segment
            )

            target_feedback_rms = (
                music_rms
                * 10 ** (FMR_DB / 20.0)
            )

            feedback_gain = (
                target_feedback_rms
                /
                (feedback_rms + 1e-20)
            )

            scaled_feedback = (
                feedback_segment
                * feedback_gain
            )

            mixed = music.copy()

            mixed[
                insert_start:insert_end
            ] += scaled_feedback

            peak = np.max(
                np.abs(mixed)
            )

            output_gain = 1.0

            if peak > 0.99:
                output_gain = (
                    0.99 / peak
                )

                mixed *= output_gain

            filename = (
                f"{genre}_{fb_id}_"
                f"fmr-5dB_v2.wav"
            )

            output_path = (
                OUTPUT_DIR
                / filename
            )

            wavfile.write(
                output_path,
                TARGET_FS,
                mixed.astype(
                    np.float32
                )
            )

            metadata.append({
                "file": filename,
                "genre": genre,
                "feedback": fb_id,
                "target_frequency_hz":
                    fb_info["target_hz"],
                "feedback_source_start_sec":
                    fb_info["start_sec"],
                "feedback_source_end_sec":
                    fb_info["end_sec"],
                "mixed_feedback_start_sec":
                    FEEDBACK_INSERT_START_SEC,
                "mixed_feedback_end_sec":
                    FEEDBACK_INSERT_END_SEC,
                "fmr_db": FMR_DB,
                "music_rms":
                    music_rms,
                "feedback_original_rms":
                    feedback_rms,
                "feedback_gain":
                    feedback_gain,
                "output_gain":
                    output_gain,
            })

            print(
                "Created:",
                output_path
            )

    metadata_path = (
        OUTPUT_DIR
        / "mix_metadata_v2.csv"
    )

    with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=
            metadata[0].keys()
        )

        writer.writeheader()
        writer.writerows(
            metadata
        )

    print()
    print(
        "Dataset generation complete."
    )

    print(
        "Feedback interval:",
        "5.0 - 6.0 s"
    )

    print(
        "FMR:",
        FMR_DB,
        "dB"
    )

    print(
        "Output:",
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()
