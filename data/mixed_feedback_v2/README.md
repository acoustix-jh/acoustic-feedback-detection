# Mixed Feedback Dataset V2

This dataset was created after identifying a ground-truth problem in the initial mixed dataset.

## Experimental Setup

- Music duration: 11 seconds
- Sample rate: 48 kHz
- FMR: -5 dB
- Clean: 0–5 s
- Feedback: 5–6 s
- Clean: 6–11 s

Only stable portions of the real acoustic feedback recordings were used.

## Feedback Targets

- FB01: approximately 130 Hz
- FB02: approximately 760 Hz FFT bin

This dataset provides clearer ground truth for validating PAPR, PHPR, and PNPR feature behavior.

See Issue #2 for the experiment results and investigation.
