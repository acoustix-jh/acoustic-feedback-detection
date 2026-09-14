# Acoustic Feedback Detection

Research project for implementing and evaluating acoustic feedback detection algorithms.

## Current Step

- Prepare real acoustic feedback recordings
- Review related methods for synthetic howling generation
- Implement the detection algorithm from:
  "A Multi-Criteria Approach to Optimization of Acoustic Feedback Detection"

## Supervisor

Prof. Bowon Lee, Inha University

# Real Acoustic Feedback Recordings

This folder contains real acoustic feedback recordings obtained using a microphone-loudspeaker loop.

## Metadata

| File | Dominant Frequency | Validation |
|---|---:|---|
| feedback_case01.wav | approximately 130 Hz | Python FFT, autocorrelation, zero-crossing, FabFilter Pro-Q 3 |
| feedback_case02.wav | approximately 762–774 Hz | Python FFT, autocorrelation, zero-crossing, FabFilter Pro-Q 3 |

## Validation Notes

### feedback_case01.wav

The dominant frequency was cross-validated using multiple independent methods:

- Python FFT: approximately 131 Hz
- Autocorrelation: approximately 130.79 Hz
- Zero-crossing: approximately 131.15 Hz
- FabFilter Pro-Q 3: approximately 129 Hz

The dominant frequency is therefore recorded as approximately **130 Hz**.

### feedback_case02.wav

The following measurements were obtained:

- Python FFT: approximately 762 Hz
- Autocorrelation: approximately 761.9 Hz
- Zero-crossing: approximately 774.19 Hz
- FabFilter Pro-Q 3: approximately 768 Hz

The dominant frequency is currently considered to be approximately **762–774 Hz**.

Waves PAZ Frequency was also used as a supplementary spectrum visualization tool.
