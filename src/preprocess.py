"""EEG preprocessing utilities
- load_raw_eeg: placeholder to load data (use MNE for standard formats)
- bandpass_filter: simple bandpass filter wrapper
- remove_artifacts: placeholder for ICA or other artifact removal
"""
import mne
import numpy as np

def load_raw_eeg(filepath, preload=True):
    """Load an EEG file. Adapt this to your file format (EDF, FIF, BDF, etc.)."""
    raw = mne.io.read_raw(filepath, preload=preload, verbose=False)
    return raw

def bandpass_filter(raw, l_freq=1.0, h_freq=45.0):
    """Apply bandpass filter to continuous raw data."""
    raw_filtered = raw.copy().filter(l_freq, h_freq, fir_design='firwin', verbose=False)
    return raw_filtered

def remove_artifacts(raw, n_components=15):
    """Simple ICA pipeline to remove eye/blink artifacts (example)."""
    ica = mne.preprocessing.ICA(n_components=n_components, max_iter='auto', random_state=42)
    ica.fit(raw, verbose=False)
    # In practice you should detect which ICA components correspond to EOG/blinks
    # Here we do not automatically exclude components; provide manual selection step
    return raw, ica
