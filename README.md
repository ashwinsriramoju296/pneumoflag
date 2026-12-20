# PNEUMOFLAG

Chest X-ray pneumonia triage research prototype. **Research only. Not a medical device. Not for clinical use.**

## What it does
Takes a chest X-ray image, returns a pneumonia probability and a confidence band. The flag orders a worklist for a radiologist. It does not diagnose.

## Dataset
Kaggle: **Chest X-Ray Images (Pneumonia)**, Paul Mooney. 5,856 anterior-posterior chest X-ray images, 2 GB, labels NORMAL and PNEUMONIA, split train / val / test. Original images: pediatric patients, Guangzhou Women and Children's Medical Center. Research use only. No patient data is stored in this repo.

Dataset page: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## Method
1. Backbone: image classifier (torchvision ResNet-18, pretrained), single channel X-ray copied to 3 channels.
2. Calibration: temperature scaling on the validation split so the probability can be read as a band.
3. Bands: low risk below 0.30, review 0.30 to 0.70, flag above 0.70. Thresholds are configurable.
4. Audit: every inference appends image sha256, model version, raw score, calibrated score and band to an audit table (Neon Postgres or a local CSV).

## Status
- Code: inference and calibration scripts (this repo)
- Weights: not included. Train with `train.py` on the Kaggle dataset.
- Training in this workspace: not run (2 GB dataset, CPU only)
- Hosted demo: none yet

## Run
```
pip install -r requirements.txt
python detect.py --image path/to/xray.jpeg --threshold 0.5
```

## Limitations
- Pediatric dataset only. Do not assume adult performance.
- Labels are binary. Other lung conditions are not separated.
- No regulatory clearance. Any clinical use needs an EU MDR path and local clinical validation.

## Licence
MIT for the code. Dataset terms follow the Kaggle page.