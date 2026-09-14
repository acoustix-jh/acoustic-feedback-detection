# Acoustic Feedback Detection

Research project for implementing and evaluating acoustic feedback detection algorithms using real acoustic feedback data.

## Research Goal

Implement and evaluate acoustic feedback detection methods using real microphone-loudspeaker acoustic feedback recordings.

## Main Paper

**A Multi-Criteria Approach to Optimization of Acoustic Feedback Detection**

The implementation will be based on the feedback detection framework described in the paper, including PAPR, PHPR, and PNPR features.

## Current Status

- Real acoustic feedback signals have been recorded.
- The dominant frequencies of the recordings have been cross-validated using multiple analysis methods.
- `feedback_case01.wav`: dominant frequency approximately 130 Hz
- `feedback_case02.wav`: dominant frequency approximately 762–774 Hz
- Basic Python programs for frequency analysis and validation have been tested.
- The next step is to implement the PAPR, PHPR, and PNPR-based feedback detection algorithm described in the paper.

## Repository Structure

- `data/real_feedback/` — real acoustic feedback recordings and metadata
- `src/` — Python analysis and validation programs
- GitHub Issues — experiment progress, problems, validation, and next steps

## Supervisor

Prof. Bowon Lee, Inha University
