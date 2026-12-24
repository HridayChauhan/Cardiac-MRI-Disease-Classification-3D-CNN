# Cardiac MRI Disease Classification with a 3D CNN

**Hriday Chauhan · MRI pipeline · Heriot-Watt University Dubai**

Can a model distinguish five diagnostic categories from two moments in a heartbeat? This project pairs end-diastolic and end-systolic MRI volumes from ACDC and processes them together in a PyTorch classifier. The five labels are normal, myocardial infarction, dilated cardiomyopathy, hypertrophic cardiomyopathy and abnormal right ventricle.

## My contribution

I worked on MRI preprocessing, dataset preparation, the 3D CNN architecture and training for a team cardiovascular risk project. This standalone edition focuses on those four components.

| Module | What it does |
| --- | --- |
| [Preprocessing](cardiac/mri/preprocess.py) | Reads the two frames from NIfTI files, resizes each volume and applies z-score normalization. |
| [Dataset](cardiac/mri/dataset.py) | Filters missing labels and augments training samples with flips, rotations and intensity changes. |
| [Model](cardiac/mri/model.py) | Uses four convolutional blocks with 32, 64, 128 and 256 channels, global average pooling and dropout. |
| [Training](cardiac/mri/train.py) | Trains with AdamW and early stopping, saves the best validation checkpoint and evaluates per-class performance. |

## Results on 50 held-out cases

The team’s 3D CNN classified **19 of 50 cases correctly (38%)**. Each class had ten test cases. The model predicted dilated cardiomyopathy (DCM) for 34 patients, including all ten true DCM cases. This gave DCM 100% recall but only 29% precision. The model missed every normal case.

![Test confusion matrix with actual diagnoses by row and predicted diagnoses by column](docs/mri_confusion.png)

| Diagnosis | Correct out of 10 | One-vs-rest ROC AUC |
| --- | ---: | ---: |
| Normal (NOR) | 0 | 0.633 |
| Myocardial infarction (MINF) | 5 | 0.595 |
| Dilated cardiomyopathy (DCM) | 10 | 0.645 |
| Hypertrophic cardiomyopathy (HCM) | 1 | 0.733 |
| Abnormal right ventricle (RV) | 3 | 0.825 |

The RV score ranked patients best among the five classes, yet RV was the top prediction for just three of ten actual RV cases. ROC AUC measures ranking across thresholds. Accuracy counts the model’s final choices. The macro F1 score was **0.31**.

![One-vs-rest ROC curves for the five classes on the test set](docs/mri_roc.png)

### Training and validation

Validation accuracy first reached its peak of **45% at epoch 22** (index 21 in the zero-based training log). At the final epoch, training accuracy was 78.75% and validation accuracy was 35%. This gap suggests overfitting. The training script restores the checkpoint with the best validation accuracy for evaluation.

![Training and validation loss and accuracy over 47 epochs](docs/mri_training_curves.png)

These figures and [metrics](https://github.com/adnansyed25/Cardiovascular-Disease-Prediction-and-Risk-Profiling/blob/9b753495b4cf161f75c43f113943237873622ac4/reports/mri_results.json) come from the original team experiment. The prototype is for education and research only.

## Model architecture

```mermaid
flowchart TD
    A["Two MRI phases · 2 × 8 × 128 × 128"] --> B["3D convolution blocks · 32, 64, 128 channels"]
    B --> C["Fourth 3D block · 256 channels"]
    C --> D["Global average pooling · Dropout 50%"]
    D --> E["Linear classifier · 5 scores"]
```

Each block applies a 3D convolution, batch normalization and ReLU. The first three blocks also halve the in-plane dimensions using max pooling. This preserves all eight slices until global pooling.

## Future improvements

- **Measure variability.** Use stratified patient-level cross-validation on the training set and report the mean and spread of macro F1 across folds.
- **Investigate DCM overprediction.** Compare the distribution of predicted classes with the true labels on each validation fold. Inspect the score margins for normal cases classified as DCM.
- **Test a smaller model.** Halve the channel widths and compare validation macro F1 and the training–validation gap on the same splits. Keep the test set separate during model selection.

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
