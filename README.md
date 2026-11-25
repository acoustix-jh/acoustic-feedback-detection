# Closed-loop acoustic feedback generation — Virtual Venue A (V3)

Preliminary simulation for acoustic howling detection research, 2026-11-26. Unlike additive feedback mixing, this experiment generates feedback through recursive acoustic coupling. No sinusoid or recorded feedback is injected.

## Model

- Virtual shoebox venue: 20 × 10 × 4 m; fixed microphone and loudspeaker; simulated image-source RIRs at 48 kHz, absorption coefficient 0.26.
- Source: rendered solo trumpet. The source-to-microphone RIR models architectural acoustics. The loudspeaker-to-microphone RIR models the acoustic return.
- `y = v + F*u; z = K(t)*y; q = delay(EQ(z)); u = q + send*(r*q)` (convolutions in F and r).
- Forward path: second-order HPF 80 Hz and LPF 12 kHz, peaking EQ at 762 Hz (+3 dB, Q=8), 30-sample processing delay (0.625 ms). EQ and delay were deliberately chosen to target the reference frequency, not inferred from a measured PA system.
- Mixing reverb: measured H-Reverb L-channel impulse response, approximated as a fixed linear filter; assumed send -15 dB and unity return. Preamp gain increases by 7.5 dB between 0.25 and 2.75 s.

## Preliminary results

| Quantity | V3 |
|---|---:|
| Sampling rate | 48 kHz |
| Duration | 5.5 s |
| Estimated maximum stable gain | -19.67 dB |
| Gain crosses estimated MSG | 2.25 s |
| Estimated observable onset | 3.366 s |
| Final observed spectral peak | 763.50 Hz |

Onset is a provisional analysis criterion, not independently validated ground truth: centered 200 ms demodulated envelope at the critical frequency >= -55 dBFS and >= 10 dB above the stable control for 200 ms. See metadata and plots. Gain values are relative model values, not calibrated physical preamp settings.

## Files and reproduction

Install dependencies: `python -m pip install -r requirements.txt`.

The simulated room RIRs are included. To regenerate them: `python generate_rir.py --absorption 0.26 --output Virtual_Venue_A_RIR_calibrated`.

The exact simulation inputs (`01_dry_source.L.wav`, `H-Reverb impulse.L.wav`, `VA_HReverb_test_impulse.wav`, and the two room RIRs) and generated outputs are included. The researcher reports confirming redistribution permission for the rendered audio and extracted reverb response. This package does not include the instrument or plugin software itself. Run `python VA_closed_loop_V3/simulate.py` to regenerate outputs in `VA_closed_loop_V3/`. The supplied results are from the prior run; this packaging step does not rerun the simulation.

Additional Logic reference bounces (`02_source_at_mic.L.wav`, `03_main_output.L.wav`, `H-Reverb 100% Wet.L.wav`) document the initial mixing workflow. They are not inputs to the V3 simulation.

Listening examples: [`feedback`](VA_closed_loop_V3/09_feedback_listening.wav) and [`stable`](VA_closed_loop_V3/10_stable_listening.wav). Use low playback volume. For quantitative analysis use the raw, unnormalized `03_feedback_preamp_raw.wav` and `02_stable_preamp.wav` instead. No FMR or onset ground-truth annotation is claimed as final.

## Limitations and next steps

Idealized omnidirectional room model; no calibrated SPL, transducer responses, or actual room measurement. The reverb is a mono fixed-IR approximation and its exact send level has not been verified. The estimated MSG decreased by 11.70 dB versus V2; this change requires validation. The frequency is intentionally targeted. Ground truth and FMR definitions remain provisional/not finalized. Detection criteria PAPR, PHPR and PNPR have not yet been applied to V3.
