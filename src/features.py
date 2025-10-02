"""Feature extraction for EEG signals:
- compute_bandpowers: returns delta/theta/alpha/beta/gamma band powers per channel
- epoch_and_extract: epoch raw data and extract features per epoch
"""
import numpy as np
from scipy.signal import welch

BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}

def bandpower_psd(data, sf, band, window_sec=4):
    fmin, fmax = band
    nperseg = int(window_sec * sf)
    freqs, psd = welch(data, sf, nperseg=nperseg)
    idx_band = np.logical_and(freqs >= fmin, freqs <= fmax)
    bp = np.trapz(psd[idx_band], freqs[idx_band])
    return bp

def compute_bandpowers(epoch, sf):
    # epoch: channels x samples
    feats = {}
    for i, ch in enumerate(epoch):
        for band_name, band in BANDS.items():
            key = f'ch{i+1}_{band_name}'
            feats[key] = bandpower_psd(ch, sf, band)
    return feats

def epoch_and_extract(raw, epoch_length=2.0):
    """Split raw (mne Raw) into epochs and extract features. Placeholder example."""
    sf = int(raw.info['sfreq'])
    data = raw.get_data()  # channels x samples
    total_samples = data.shape[1]
    step = int(epoch_length * sf)
    features = []
    for start in range(0, total_samples - step + 1, step):
        segment = data[:, start:start+step]
        feats = compute_bandpowers(segment, sf)
        features.append(feats)
    return features
