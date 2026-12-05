#!/usr/bin/env python3
"""Generate two seamless, approximately 60-second tone assets for Living Brown Noise.

Save this script beside living-brown-noise-dream-instigator.py and run it.
No reference WAVs, downloaded presets, or tone_synth.py are needed.
Dependencies: NumPy and SciPy (already used by the main app).

Outputs, relative to THIS SCRIPT rather than the terminal's current folder:
    ceremonies/indian/guided-meditation/tones/left-ear-tone-01.wav
    ceremonies/indian/guided-meditation/tones/right-ear-tone-01.wav
    ceremonies/indian/guided-meditation/tones/tones-manifest.json

WAV format: mono, 48 kHz, 16-bit PCM by default. Existing files with these
names are replaced atomically. Other files in the folder are not touched.

LOOP CONSTRUCTION
Every component is periodic over the same sample count: carrier, harmonics,
amplitude modulation, and frequency modulation. No additive broadband noise is included. Sustained narrow tonal components
from each corrected reference are retained. The carrier is rounded to whole cycles per loop;
at 60 seconds the maximum rounding is 1/120 Hz (about 0.00834 Hz).
Frequency modulation is zero-mean and integrated in the Fourier domain,
so its phase excursion also returns smoothly. There is no baked-in fade,
crossfade dip, duplicated endpoint, or artificial equal-first/last-sample fix.
The runtime should fade the layer in/out when starting or stopping playback.

These use the corrected second exports. Left: approximately 298.75 Hz with
weak harmonics and gentle AM/FM, plus the sustained lower tones. Right:
approximately 98.18, 108.32 and 119.47 Hz, much quieter at their fitted levels.
A narrow spectral line cannot establish its original purpose; these are
measured components, not a claim about an intended binaural-beat protocol.
No added noise, channel normalization, or chosen binaural frequency offset.
Actual generated frequencies are recorded in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

try:
    import numpy as np
    from scipy import fft, signal
    from scipy.io import wavfile
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing dependency: {exc.name}\n"
        f"Running Python: {sys.executable}\n"
        "Install numpy and scipy in this same Python environment."
    ) from exc

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
OUTPUT_DIRECTORY = SCRIPT_DIRECTORY / "ceremonies" / "indian" / "guided-meditation" / "tones"
SAMPLE_RATE = 48_000
DURATION_SECONDS = 60.0

# One scales each feature to its measured strength; zero removes that feature.
# These are global settings for now. Individual spectral/harmonic constants
# are in PROFILES below. Seed is per tone and does not depend on output order.
# These vary the oscillator itself; they do not add audible noise underneath it.
PITCH_DRIFT_SCALE = 1.0
AMPLITUDE_VARIATION_SCALE = 1.0
HARMONICS_SCALE = 1.0

TONE_SETTINGS = [
    {
        "name": "left-ear-tone-01",
        "profile": "left",
        "seed": 2026120501,
        "frequency_hz": 298.7499436626384,
        "amplitude": 0.24490941600924726
    },
    {
        "name": "right-ear-tone-01",
        "profile": "right",
        "seed": 2026120502,
        "frequency_hz": 108.31865667758512,
        "amplitude": 0.012631061375489283
    }
]

# Parameters fitted to left-ear-second.wav and right-ear-second.wav.
# The source files are NOT needed to run this script.
# Sustained low-frequency lines are retained; diffuse background is excluded.
# Right-ear lines are stationary fits: noisy short excerpts do not establish
# intentional modulation. Do not normalize channels independently.
PROFILES = json.loads(r'''
{"left":{"carrier_hz":298.7499436626384,"amplitude":0.24490941600924726,"phase_rad":-4.062621099225722,"harmonics":[{"order":2,"relative_amplitude":0.051767314305058605,"phase_rad":2.169134411468774},{"order":3,"relative_amplitude":0.023603488189565158,"phase_rad":1.6015012693850819},{"order":4,"relative_amplitude":0.0015909957979007765,"phase_rad":-2.377137759813086},{"order":5,"relative_amplitude":0.011359302284947918,"phase_rad":0.29217030350153433},{"order":6,"relative_amplitude":0.004650416083979333,"phase_rad":2.8144624765597404},{"order":8,"relative_amplitude":0.0021822111100937482,"phase_rad":-1.7895555264503902}],"frequency_deviation_rms_hz":0.18540214746527625,"amplitude_variation_rms_fraction":0.02150271841975741,"fm_spectrum":{"frequency_hz":[0.0,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0,1.125,1.25,1.375,1.5,1.625,1.75,1.875,2.0,2.125,2.25,2.375,2.5,2.625,2.75,2.875,3.0,3.125,3.25,3.375,3.5,3.625,3.75,3.875,4.0,4.125,4.25,4.375,4.5,4.625,4.75,4.875,5.0,5.125,5.25,5.375,5.5,5.625,5.75,5.875,6.0,6.125,6.25,6.375,6.5,6.625,6.75,6.875,7.0,7.125,7.25,7.375,7.5,7.625,7.75,7.875,8.0,8.125,8.25,8.375,8.5,8.625,8.75,8.875,9.0,9.125,9.25,9.375,9.5,9.625,9.75,9.875,10.0,11.0,12.344827586206897,13.689655172413794,15.03448275862069,16.379310344827587,17.724137931034484,19.06896551724138,20.413793103448278,21.758620689655174,23.10344827586207,24.448275862068968,25.793103448275865,27.137931034482758,28.482758620689655,29.82758620689655,31.17241379310345,32.51724137931035,33.86206896551724,35.20689655172414,36.55172413793103,37.896551724137936,39.241379310344826,40.58620689655173,41.93103448275862,43.275862068965516,44.62068965517241,45.96551724137931,47.310344827586206,48.6551724137931,50.0],"power":[0.0014447541161578903,0.002487322546897766,0.00265544480265094,0.0025853215875162056,0.004881010316766996,0.008728164798407257,0.012337179808172548,0.013957533778588781,0.010454705684874662,0.006226799404825364,0.0021140227180154233,0.0014935321968713763,0.0027489989065308928,0.005498802881117719,0.009256964756198988,0.009078527027122724,0.006877169060485991,0.0032801947575057623,0.0016870733706549313,0.0008282863670682444,0.0006109142059457069,0.0025778346593697344,0.007606865161803297,0.013904686012912596,0.01712530488024337,0.011932162985595813,0.005482954406215684,0.0019295860669575043,0.0009329899067476739,0.0005755544440480462,0.0006383523516504308,0.0009840087683117885,0.0009720750029969752,0.0008637314489110032,0.0012149224349682292,0.0019634409901070514,0.002349339753052867,0.0018456296442240293,0.0011505658799569251,0.0007955560990993787,0.0007808505493929173,0.000512657420246664,0.0003565743365441483,0.00036106555366316527,0.0007178965960548773,0.0011600489060234554,0.002534648619681238,0.005477807827164555,0.011807822950117315,0.014069398479048216,0.011996844538147337,0.006799187996186305,0.0034327931129595024,0.0014219246324522448,0.0007791350919778825,0.0005540876373174953,0.0005798901746277144,0.0008509140124199155,0.0017481433876837755,0.002353694088053311,0.0025746338721102905,0.0019140794164169109,0.0013916984422355568,0.0009826128034984868,0.0007154399855557009,0.0004053655931793861,0.0001879428905167663,0.0001209867555478654,0.00011210563971521611,0.00013346788634213056,0.00017727114117052062,0.00021335919458495827,0.0002801724982366074,0.00031742458003342864,0.00024052314987663283,0.0001806117094809962,0.00020697816554763885,0.00034792339103925825,0.0003972163869817785,0.00035203659322875514,0.00024108260131580918,8.84069343992476e-06,1.5254537075758085e-05,5.986458330509408e-07,1.3072475843303416e-07,3.800891525577404e-08,1.5581021326390672e-08,1.058978492111009e-09,5.991340926175771e-10,1.5308269783982133e-10,2.5207171815664208e-11,2.9676025771259853e-12,1.8215687239763715e-13,8.005312412128169e-14,2.6691501601885493e-14,3.163167984746821e-15,1.3025610739764425e-15,2.92741849054182e-16,1.2639745462800414e-16,3.071210576617513e-17,8.681893858053845e-18,5.356609021023229e-18,3.3574696672903606e-18,4.109558850247137e-18,5.73593333914917e-18,7.179559889617166e-18,8.715795972864026e-18,1.0002105175825079e-17,1.0925178526004468e-17,1.1491165961364213e-17,1.1682219640307734e-17]},"am_spectrum":{"frequency_hz":[0.0,0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0,1.125,1.25,1.375,1.5,1.625,1.75,1.875,2.0,2.125,2.25,2.375,2.5,2.625,2.75,2.875,3.0,3.125,3.25,3.375,3.5,3.625,3.75,3.875,4.0,4.125,4.25,4.375,4.5,4.625,4.75,4.875,5.0,5.125,5.25,5.375,5.5,5.625,5.75,5.875,6.0,6.125,6.25,6.375,6.5,6.625,6.75,6.875,7.0,7.125,7.25,7.375,7.5,7.625,7.75,7.875,8.0,8.125,8.25,8.375,8.5,8.625,8.75,8.875,9.0,9.125,9.25,9.375,9.5,9.625,9.75,9.875,10.0,11.0,12.344827586206897,13.689655172413794,15.03448275862069,16.379310344827587,17.724137931034484,19.06896551724138,20.413793103448278,21.758620689655174,23.10344827586207,24.448275862068968,25.793103448275865,27.137931034482758,28.482758620689655,29.82758620689655,31.17241379310345,32.51724137931035,33.86206896551724,35.20689655172414,36.55172413793103,37.896551724137936,39.241379310344826,40.58620689655173,41.93103448275862,43.275862068965516,44.62068965517241,45.96551724137931,47.310344827586206,48.6551724137931,50.0],"power":[6.781303362031269e-05,5.72304454356029e-05,4.3229236130833916e-05,2.8972971198992223e-05,2.7860946785794487e-05,2.010113299523447e-05,1.2854363216474281e-05,1.2921456255217323e-05,1.809484025036516e-05,2.1521643772465105e-05,2.175223041561899e-05,1.9193868804330535e-05,2.6667656262368322e-05,4.351943997855357e-05,7.274167539016853e-05,7.526758770791431e-05,6.430384418799568e-05,4.437638981982337e-05,5.10512642430319e-05,7.27147057485124e-05,0.00010612385765103686,9.064759135219577e-05,6.0791417648823736e-05,3.0415299014456637e-05,3.8672331412790343e-05,8.130653821998033e-05,0.00012026872462148163,0.00012964882187676784,0.00013412251602634468,0.00015225690531298392,0.00018223336116071382,0.00014951111879414313,0.00010818862396562026,7.171617474064344e-05,7.471706697821388e-05,7.166560598736298e-05,6.0665375956338384e-05,3.812728433279125e-05,2.5401364071626704e-05,2.2816653939849225e-05,3.0714591023006446e-05,5.23626821408036e-05,5.17692634856637e-05,3.875025703800038e-05,2.5022967268174094e-05,3.4706482390434634e-05,4.6960082604376035e-05,5.312611051442489e-05,3.082529007668354e-05,1.4284388167212354e-05,6.126103165120651e-06,1.1120923670732037e-05,1.4805075446428847e-05,1.5804565518165174e-05,1.0307603108748462e-05,8.170411621476433e-06,1.022036035705131e-05,1.770793133375936e-05,1.7328072467651536e-05,1.804431494092729e-05,2.0016218044157755e-05,2.199211221862083e-05,1.6200320027536068e-05,8.214955443935762e-06,4.45711921488653e-06,6.767539608193538e-06,9.460933105865947e-06,1.086497939978486e-05,8.062174704816396e-06,5.52899679432745e-06,3.4463690124941476e-06,2.4107778457275266e-06,2.187253364853321e-06,2.519236477315393e-06,3.398972696389765e-06,2.5893222435161457e-06,1.7588721180948042e-06,1.320994767262155e-06,1.117440013375759e-06,7.659784933388529e-07,3.552752363769252e-07,7.380880708422634e-07,9.871625285400361e-08,9.882890414538248e-09,4.3623211895505676e-09,1.4241965144393762e-10,7.372670075676487e-11,2.1339594147718436e-11,5.1260946972293855e-12,3.8917457126563533e-13,4.783969154998313e-14,8.054649579922884e-15,1.589249011693888e-15,2.332133869965675e-16,1.4144861593714527e-16,7.120135767809334e-17,3.385415745594175e-17,3.067742124849173e-17,2.1017341868295402e-17,1.618512557164739e-17,1.2066116390654612e-17,8.665030217476304e-18,6.245303115869273e-18,4.496873513464612e-18,3.0898095522072687e-18,2.0532796945474275e-18,1.2782559446252428e-18,7.159800665938186e-19,3.371507605477276e-19,1.1746612359712297e-19,4.6200742061700186e-20]},"additional_tones":[{"frequency_hz":108.33529541777138,"amplitude":0.011911331826827623,"phase_rad":-1.0149222948124372},{"frequency_hz":98.2120520351773,"amplitude":0.008310876178849487,"phase_rad":3.105025368362121},{"frequency_hz":119.44499180517205,"amplitude":0.007339757499281811,"phase_rad":-1.8425852213234064}]},"right":{"carrier_hz":108.31865667758512,"amplitude":0.012631061375489283,"phase_rad":-0.4162519464635176,"harmonics":[],"frequency_deviation_rms_hz":0.0,"amplitude_variation_rms_fraction":0.0,"fm_spectrum":{"frequency_hz":[0,50],"power":[0,0]},"am_spectrum":{"frequency_hz":[0,50],"power":[0,0]},"additional_tones":[{"frequency_hz":98.18216183625017,"amplitude":0.011573650049054095,"phase_rad":2.6051838667034417},{"frequency_hz":119.4682562697698,"amplitude":0.006919885540187564,"phase_rad":-0.41578556718508825}]}}
''')


def periodic_control_noise(count, rate, spectrum, rms, rng, *, cutoff_hz=None):
    """A periodic low-frequency CONTROL signal; never added to the audio mix.

    Unlike the earlier offline synthesizer, there is no FFT padding or trim:
    each frequency bin is an integer multiple of 1 / loop_duration.
    """
    if rms == 0:
        return np.zeros(count, dtype=np.float64)
    bins = fft.rfftfreq(count, 1.0 / rate)
    source_f = np.asarray(spectrum["frequency_hz"], dtype=np.float64)
    source_p = np.asarray(spectrum["power"], dtype=np.float64)
    if (source_f.ndim != 1 or source_p.shape != source_f.shape
            or len(source_f) < 2 or np.any(np.diff(source_f) <= 0)
            or not np.isfinite(source_f).all() or not np.isfinite(source_p).all()
            or np.any(source_p < 0)):
        raise ValueError("Invalid noise spectrum in embedded profile")
    power = np.exp(np.interp(bins, source_f, np.log(np.maximum(source_p, 1e-30))))
    coefficients = fft.rfft(rng.standard_normal(count)) * np.sqrt(power)
    coefficients[0] = 0.0
    if count % 2 == 0:
        coefficients[-1] = 0.0
    if cutoff_hz is not None:
        # Remove negligible out-of-band control noise; taper avoids a sharp
        # spectral corner. The measured control bandwidth was about 8 Hz.
        taper = np.clip((cutoff_hz - bins) / (cutoff_hz * 0.25), 0., 1.)
        coefficients *= 0.5 - 0.5*np.cos(np.pi*taper)
    out = fft.irfft(coefficients, n=count)
    actual_rms = float(np.sqrt(np.mean(out * out)))
    if not math.isfinite(actual_rms) or actual_rms <= 0:
        raise ValueError("Unable to generate nonzero noise from the profile")
    out *= rms / actual_rms
    return out


def periodic_controls(profile, count, sample_rate, seed):
    """Generate AM and FM on a small circular grid; Fourier-interpolate it."""
    duration = count / sample_rate
    control_count = max(64, int(round(duration * 100.0)))
    control_rate = control_count / duration
    sequences = np.random.SeedSequence(seed).spawn(2)
    fm = periodic_control_noise(
        control_count, control_rate, profile["fm_spectrum"],
        profile["frequency_deviation_rms_hz"] * PITCH_DRIFT_SCALE,
        np.random.default_rng(sequences[0]), cutoff_hz=20.0,
    )
    modulation_bins = fft.rfftfreq(control_count, 1.0 / control_rate)
    f_coefficients = fft.rfft(fm)
    f_coefficients[0] = 0.0
    phase_coefficients = np.zeros_like(f_coefficients)
    # d phase / dt = 2*pi*frequency_deviation. Fourier differentiation gives
    # i*2*pi*modulation_frequency, so the 2*pi terms cancel here.
    phase_coefficients[1:] = f_coefficients[1:] / (1j * modulation_bins[1:])
    phase_low = fft.irfft(phase_coefficients, n=control_count)
    am_low = periodic_control_noise(
        control_count, control_rate, profile["am_spectrum"],
        profile["amplitude_variation_rms_fraction"] * AMPLITUDE_VARIATION_SCALE,
        np.random.default_rng(sequences[1]), cutoff_hz=20.0,
    )
    # FFT resampling assumes a periodic signal, exactly what is needed here.
    phase = signal.resample(phase_low, count)
    amplitude_fraction = signal.resample(am_low, count)
    if np.min(1.0 + amplitude_fraction) <= 0:
        raise ValueError("Amplitude variation is too deep; reduce AMPLITUDE_VARIATION_SCALE")
    return phase, amplitude_fraction, {
        "frequency_deviation_rms_hz": float(np.sqrt(np.mean(fm*fm))),
        "frequency_deviation_min_hz": float(np.min(fm)),
        "frequency_deviation_max_hz": float(np.max(fm)),
        "amplitude_variation_rms_fraction": float(np.sqrt(np.mean(am_low*am_low))),
        "phase_deviation_rms_radians": float(np.sqrt(np.mean(phase_low*phase_low))),
    }


def quantized_frequency(requested_hz, duration):
    cycles = int(round(requested_hz * duration))
    if cycles < 1:
        raise ValueError("Frequency must give at least one cycle in the loop")
    return cycles, cycles / duration


def synthesize_loop(setting, *, seconds=DURATION_SECONDS, sample_rate=SAMPLE_RATE):
    """Create one complete loop. All phases continue through the wrap point."""
    sample_rate = int(sample_rate)
    if not math.isfinite(seconds) or not 1.0 <= seconds <= 300.0:
        raise ValueError("Duration must be between 1 and 300 seconds")
    if not 16_000 <= sample_rate <= 192_000:
        raise ValueError("Sample rate must be between 16000 and 192000 Hz")
    values = [setting["frequency_hz"], setting["amplitude"], PITCH_DRIFT_SCALE,
              AMPLITUDE_VARIATION_SCALE, HARMONICS_SCALE]
    if not np.isfinite(values).all() or min(values) < 0:
        raise ValueError("Frequency, amplitude, and scale settings must be finite and nonnegative")
    if setting["frequency_hz"] <= 0 or setting["amplitude"] <= 0:
        raise ValueError("Frequency and amplitude must be positive")
    profile = PROFILES[setting["profile"]]
    count = int(round(seconds * sample_rate))
    duration = count / sample_rate
    cycles, actual_frequency = quantized_frequency(setting["frequency_hz"], duration)
    phase, am, control_stats = periodic_controls(profile, count, sample_rate, setting["seed"])
    highest_order = max([1] + [h["order"] for h in profile["harmonics"] if HARMONICS_SCALE > 0])
    max_frequency = actual_frequency + max(abs(control_stats["frequency_deviation_min_hz"]),
                                            abs(control_stats["frequency_deviation_max_hz"]))
    if highest_order*max_frequency + 100 >= sample_rate/2:
        raise ValueError("Carrier/harmonics too high for this sample rate")
    if actual_frequency + control_stats["frequency_deviation_min_hz"] <= 0:
        raise ValueError("Frequency modulation is deeper than the carrier frequency")
    u = np.arange(count, dtype=np.float64) / count
    theta = 2*np.pi*cycles*u + profile["phase_rad"] + phase
    envelope = setting["amplitude"]*(1.0+am)
    audio = envelope*np.cos(theta)
    for h in profile["harmonics"]:
        audio += envelope*HARMONICS_SCALE*h["relative_amplitude"]*np.cos(h["order"]*theta+h["phase_rad"])
    additional_info = []
    for part in profile.get("additional_tones", []):
        frequency = float(part["frequency_hz"])
        amplitude = float(part["amplitude"])
        phase_rad = float(part["phase_rad"])
        if (not np.isfinite([frequency, amplitude, phase_rad]).all()
                or frequency <= 0 or amplitude < 0):
            raise ValueError("Invalid additional tone parameters")
        part_cycles, part_hz = quantized_frequency(frequency, duration)
        if part_hz >= sample_rate / 2:
            raise ValueError("Additional tone exceeds Nyquist frequency")
        audio += amplitude * np.cos(2*np.pi*part_cycles*u + phase_rad)
        additional_info.append({"requested_frequency_hz":frequency,
                                "actual_frequency_hz":part_hz,
                                "cycles_per_loop":part_cycles,
                                "peak_amplitude":amplitude})
    # No fade or boundary splice: a finite sum of periodic components already
    # joins. Do NOT force the last sample to equal the first sample; the next
    # time step after index N-1 is index 0, not a duplicated index N.
    peak = float(np.max(np.abs(audio)))
    if not np.isfinite(audio).all() or peak >= 0.999:
        raise ValueError(f"Output peak {peak:.6f} would clip; reduce amplitude or modulation depth")
    info = {
        "file":setting["name"]+".wav", "profile":setting["profile"], "seed":setting["seed"],
        "sample_rate_hz":sample_rate, "channels":1, "pcm_bits":16, "frames":count,
        "duration_seconds":duration, "requested_carrier_hz":setting["frequency_hz"],
        "actual_carrier_hz":actual_frequency, "carrier_cycles_per_loop":cycles,
        "carrier_rounding_hz":actual_frequency-setting["frequency_hz"],
        "fundamental_peak_amplitude":setting["amplitude"], "peak_before_pcm":peak,
        "rms_before_pcm":float(np.sqrt(np.mean(audio*audio))),
        "texture_rms":0.0, "additional_tones":additional_info, "tone_only":True,
        "modulation":control_stats,
        "loop_method":"periodic Fourier AM/FM; whole-cycle oscillators; no endpoint duplication or fades",
    }
    return audio, info


def write_wav_atomic(path, sample_rate, audio):
    pcm = np.rint(audio*32767.0).astype(np.int16)
    # The endpoint step is allowed to be nonzero, just like an ordinary step
    # between successive samples. Report it relative to ordinary sample steps.
    steps = np.abs(np.diff(pcm.astype(np.int32)))
    seam_step = abs(int(pcm[0])-int(pcm[-1]))
    stats = {
        "boundary_step_pcm_units":seam_step,
        "interior_step_p99_pcm_units":float(np.percentile(steps,99)),
        "interior_step_max_pcm_units":int(np.max(steps)),
        "first_sample_pcm":int(pcm[0]), "last_sample_pcm":int(pcm[-1]),
    }
    descriptor, temporary = tempfile.mkstemp(prefix=path.stem+"-", suffix=".tmp", dir=path.parent)
    try:
        # On Windows, close the descriptor before reopening the path.
        os.close(descriptor)
        wavfile.write(temporary, sample_rate, pcm)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    stats["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Generate the two seamless tone loops. Run without arguments for normal use.")
    parser.add_argument("--seconds", type=float, default=DURATION_SECONDS)
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE)
    parser.add_argument("--output-dir", type=Path,
                        help="Optional destination; relative paths are relative to this script, not the terminal folder.")
    args = parser.parse_args()
    output = OUTPUT_DIRECTORY if args.output_dir is None else SCRIPT_DIRECTORY / args.output_dir
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {output}")
    manifest = {"format_version":3, "generator":"generate-tones.py", "tones":[]}
    for setting in TONE_SETTINGS:
        print(f"Generating {setting['name']}...", flush=True)
        audio, info = synthesize_loop(setting, seconds=args.seconds, sample_rate=args.sample_rate)
        info["wav_validation"] = write_wav_atomic(output/info["file"], info["sample_rate_hz"], audio)
        manifest["tones"].append(info)
        print(f"  {info['file']}: {info['duration_seconds']:.6f} seconds, "
              f"{info['frames']:,} frames, carrier {info['actual_carrier_hz']:.9f} Hz "
              f"({info['carrier_rounding_hz']:+.6f} Hz adjustment)", flush=True)
        del audio
    manifest["note"] = (
        "Corrected second exports: unequal channel spectra and fitted levels. "
        "No broadband noise. Right is a three-tone mixture, not a detuned copy "
        "of the left carrier. No single binaural beat frequency is implied."
    )
    manifest["source_references"] = ["left-ear-second.wav", "right-ear-second.wav"]
    descriptor, temporary = tempfile.mkstemp(prefix="tones-manifest-", suffix=".tmp", dir=output)
    try:
        with os.fdopen(descriptor,"w",encoding="utf-8") as handle:
            json.dump(manifest,handle,indent=2);handle.write("\n")
        os.replace(temporary,output/"tones-manifest.json")
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
    print("Finished. Both WAVs are tone-only seamless loops, with no added noise or baked-in fade.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Completed WAVs remain available.")
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
