# Real Acoustic Feedback Recordings

This folder contains real acoustic feedback recordings obtained using a microphone-loudspeaker acoustic feedback loop.

## Metadata

| File | Dominant Frequency |
|---|---:|
| `feedback_case01.wav` | approximately 130 Hz |
| `feedback_case02.wav` | approximately 762–774 Hz |

## Validation Notes

### feedback_case01.wav

The dominant frequency was cross-validated using multiple independent methods:

- Python FFT: approximately 131 Hz
- Autocorrelation: approximately 130.79 Hz
- Zero-crossing: approximately 131.15 Hz
- FabFilter Pro-Q 3: approximately 129 Hz

Based on these results, the dominant frequency is recorded as approximately **130 Hz**.

### feedback_case02.wav

The dominant frequency was also cross-validated using multiple methods:

- Python FFT: approximately 762 Hz
- Autocorrelation: approximately 761.9 Hz
- Zero-crossing: approximately 774.19 Hz
- FabFilter Pro-Q 3: approximately 768 Hz

Based on these measurements, the dominant frequency is currently recorded as approximately **762–774 Hz**.

## Notes

Waves PAZ Frequency was used as a supplementary spectrum visualization tool.

The recordings will be used for subsequent implementation and evaluation of the acoustic feedback detection algorithm.
