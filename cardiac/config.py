from pathlib import Path

ACDC_DIR = Path("data/acdc")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
RANDOM_STATE = 42
ACDC_CLASSES = ["NOR", "MINF", "DCM", "HCM", "RV"]
ACDC_CLASS_NAMES = {
    "NOR": "Normal",
    "MINF": "Myocardial infarction",
    "DCM": "Dilated cardiomyopathy",
    "HCM": "Hypertrophic cardiomyopathy",
    "RV": "Abnormal right ventricle",
}
MRI_TARGET_SHAPE = (128, 128, 8)
