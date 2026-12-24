# Cardiac MRI Disease Classification with a 3D CNN

**Hriday Chauhan · MRI pipeline · Heriot-Watt University Dubai**

Can a model distinguish five cardiac conditions from two moments in a heartbeat? This project pairs end-diastolic and end-systolic MRI volumes from ACDC and processes them together in a PyTorch classifier. The five labels are normal, myocardial infarction, dilated cardiomyopathy, hypertrophic cardiomyopathy and abnormal right ventricle.

## My contribution

I worked on MRI preprocessing, dataset preparation, the 3D CNN architecture and training for a team cardiovascular risk project. This standalone edition focuses on those four components.

| Module | What it does |
| --- | --- |
| [Preprocessing](cardiac/mri/preprocess.py) | Reads the two frames from NIfTI files, resizes each volume and applies z-score normalization. |
| [Dataset](cardiac/mri/dataset.py) | Filters missing labels and augments training samples with flips, rotations and intensity changes. |
| [Model](cardiac/mri/model.py) | Uses four convolutional blocks with 32, 64, 128 and 256 channels, global average pooling and dropout. |
| [Training](cardiac/mri/train.py) | Trains with AdamW and early stopping, saves the best validation checkpoint and evaluates per-class performance. |

Each sample has shape **2 × 8 × 128 × 128** (phases, slices, height, width). Pooling reduces the in-plane dimensions while preserving the eight slices through the convolutional blocks.

## What the experiment showed

The original team run recorded **45% validation accuracy at epoch 22** and **38% test accuracy** across five classes. The model identified all 10 dilated cardiomyopathy cases but only 10 of its 34 predictions for that class were correct. It missed all 10 normal cases. This imbalance makes the confusion matrix especially useful when evaluating the model.

These historical results come from the team's [MRI evaluation file](https://github.com/adnansyed25/Cardiovascular-Disease-Prediction-and-Risk-Profiling/blob/main/reports/mri_results.json). This educational prototype is unsuitable for clinical decisions.

## Run locally

Use Python 3.11. From the project root in Windows PowerShell, create a virtual environment and run the synthetic check. No scans are needed for this check.

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check_pipeline.py
~~~

For training, supply an authorized ACDC dataset under `data/acdc/training/patientXXX/` with Info.cfg, group labels and the corresponding frame files. An optional labelled `data/acdc/testing/` split enables held-out evaluation. Without it the script evaluates on validation data. No scans or weights are included.

~~~powershell
.\.venv\Scripts\python.exe -m cardiac.mri.preprocess
.\.venv\Scripts\python.exe -m cardiac.mri.train --epochs 100 --batch-size 8 --patience 25
~~~

Inspect `reports/mri_results.json`, the plots in `reports/figures/` and the checkpoint at `models/cnn3d_best.pt`. Keep patient files and generated outputs local.

## Project background

Adapted from the collaborative [Cardiovascular Disease Prediction and Risk Profiling](https://github.com/adnansyed25/Cardiovascular-Disease-Prediction-and-Risk-Profiling) project. The original repository credits the team and contains the broader clinical analysis. This edition adds standalone configuration, plotting helpers and a synthetic check.
