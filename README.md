# Depression Detection using EEG Signals

This repository contains code and supporting files for the *Depression Detection using EEG Signals* project.

## Project summary
- Preprocess EEG recordings (filtering, artifact removal).
- Extract time-domain and frequency-domain features.
- Train classical ML (SVM) and deep learning (CNN / LSTM) models.
- Evaluate model performance and save trained models.

## Folder structure
```
depression_eeg_project/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ LICENSE
├─ data/                  # (not included) Put your EEG files here
├─ notebooks/             # optional: EDA and experiments
├─ src/
│  ├─ __init__.py
│  ├─ preprocess.py
│  ├─ features.py
│  ├─ models.py
│  └─ train.py
└─ export/
```
## How to use
1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate    # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Place your EEG dataset in `data/` and update `src/config.py` or the paths in scripts.
3. Run training:
   ```
   python src/train.py --config configs/config.yaml
   ```
## Notes
- This starter repo provides scaffolding and example code. You'll need to adapt preprocessing and model hyperparameters to your dataset.
- For EEG-specific utilities we recommend `mne` and standard libraries shown in `requirements.txt`.
