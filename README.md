<!-- path-sync copy -n hunterhogan -->
# hunterHearsPy

A comprehensive collection of Python utilities for audio processing.

<!-- === DO_NOT_EDIT: path-sync badges === -->
[![PyPI version](https://img.shields.io/pypi/v/hunterHearsPy)](https://pypi.org/project/hunterHearsPy/)
[![Python requirement](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fhunterhogan%2FhunterHearsPy%2Fmain%2Fpyproject.toml&logo=python)](https://github.com/hunterhogan/hunterHearsPy/blob/main/pyproject.toml)
[![PyPI development status](https://img.shields.io/pypi/status/hunterHearsPy)](https://pypi.org/project/hunterHearsPy/)
[![PyPI typing classification](https://img.shields.io/pypi/types/hunterHearsPy)](https://pypi.org/project/hunterHearsPy/)
<!-- === OK_EDIT: path-sync badges === -->

## Audio Processing Made Simple

### Load and Save Audio Files

Read audio files with sample rate control:

```python
from hunterHearsPy import readAudioFile, writeWAV

# Load audio with sample rate conversion
waveform = readAudioFile('input.wav', sampleRate=44100)

# Save in WAV format (32-bit float by default)
writeWAV('output.wav', waveform)
```

### Process Multiple Audio Files at Once

Load and process batches of audio files:

```python
from hunterHearsPy import loadWaveforms

# Load multiple files with consistent formatting
array_waveforms = loadWaveforms(['file1.wav', 'file2.wav', 'file3.wav']).array

# The result is a unified array with shape (channels, samples, file_count)
```

### Work with Spectrograms

Convert between waveforms and spectrograms:

```python
from hunterHearsPy import stft, halfsine

# Create a spectrogram with a half-sine window
spectrogram = stft(waveform, windowingFunction=halfsine(1024))

# Convert back to a waveform
reconstructed = stft(spectrogram, lengthWaveform=original_length, windowingFunction=halfsine(1024))
```

### Process Audio in the Frequency Domain

Create functions that operate on spectrograms:

```python
from hunterHearsPy import waveformSpectrogramWaveform

def boost_low_frequencies(spectrogram):
    # Boost frequencies below about 200 Hz
    spectrogram[:, :10, :] *= 2.0
    return spectrogram

# Create a processor that handles the STFT/ISTFT automatically
processor = waveformSpectrogramWaveform(boost_low_frequencies)

# Apply the processor to a waveform
processed_waveform = processor(original_waveform)
```

## Development

I want:

- consistent waveforms,
- consistent spectrograms, and
- efficient, reliable transformations.

Therefore, I want one package, this package, to manage those objectives with a single source of truth for configurable universal settings.

- I need good default universal settings.
- I need an easy way to change a universal setting.
- I want _ad hoc_ overrides for some or all universal settings.

I don't know a good way to implement user-configurable universal settings. Therefore, as I normally do, I will use my HARDCODED system as a placeholder.

### Semiotics

- channel, rarely channels.
- time is more generic than samples and often preferred.
- array is generic.
- when talking about a NumPy `ndarray`, write `ndarray` not array.
- Use `sampleRate` unless I have a compelling reason not to.

### Preferred packages

- NumPy
- scipy
- hunterMakesPy
- tqdm (for status messages)
- [humpyToolz](https://github.com/hunterhogan/humpyToolz) (a typed fork of cytoolz)
- more_itertools
- `astToolkit`
- `pytest`

### Probably won't need

- `analyzeAudio`
- `gmpy2`
- `numba`
- `platformdirs`
- `sympy`
- `torch-einops-kit`

### Not using `PyTorch` for "business" logic

- But, I must have `torch` compatibility.
- At a minimum, a transformation to and from `torch` that the user must call.
- `astToolkit` easily creates real `torch` APIs and identifiers, however, for the `windowingFunctions` module in `windowingFunctionsTensor`.

### Not using librosa

- Dependency bloated.
- Slow.
- Less precise than I want.
- I generally dislike the API and identifiers.

### Disfavored packages

- `pandas`

### More vectorization

- Few or no `for` loops.
- Few or no `for` object comprehensions.

## Installation

```bash
pip install hunterHearsPy
```

### Contributing

The `testing` and `development` [dependency groups](https://peps.python.org/pep-0735/) (pip 25.1
or newer) are not extras of the published distribution. From a clone of the repository, install the
tests' requirements and run the tests:

```bash
pip install -e . --group testing
pytest
```

The `development` group includes the `testing` group, and adds the tools and type stubs for
working on the code:

```bash
pip install -e . --group development
```

<!-- === DO_NOT_EDIT: path-sync hunterhogan === -->
## My recovery

[![2011 August: Homeless since](https://img.shields.io/badge/2011_August-Homeless_since-blue?style=flat)](https://HunterThinks.com/support)
![License: CC BY-NC 4.0](https://img.shields.io/badge/license-CC%20BY--NC%204.0-blue.svg)

By law, authors retain their copyrights unless they grant exceptions. The Creative Commons Attribution-NonCommercial 4.0 International Deed outlines how you may use this work.

The restriction on commercial use (without a license) limits advantage-taking, unjust enrichment, and exploitation. You would be morally wrong if you were to enrich yourself by using this work while I am denied healthcare, housing, security of property, and the safety of my person.

To obtain and retain the right to use this work, you incur the cost of attributing the work to me. Your nominal cost might accrue as a benefit that mitigates my suffering or saves my life.
<!-- === OK_EDIT: path-sync hunterhogan === -->
