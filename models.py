import os
import gdown

# =========================
# MODEL PATHS
# =========================

FILES = [
    {
        "path": "models/leaf_classifier/best_stage1.pt",
        "url": "PASTE_STAGE1_GOOGLE_DRIVE_LINK"
    },
    {
        "path": "models/disease_models/stage2_ensemble_model.pkl",
        "url": "PASTE_STAGE2_GOOGLE_DRIVE_LINK"
    }
]

# =========================
# DOWNLOAD FUNCTION
# =========================

def download_models():
    for file in FILES:
        filepath = file["path"]
        folder = os.path.dirname(filepath)

        # Create folder if not exists
        os.makedirs(folder, exist_ok=True)

        # Download if not exists
        if not os.path.exists(filepath):
            print(f"⬇ Downloading: {filepath}")
            gdown.download(file["url"], filepath, quiet=False)
        else:
            print(f"✔ Already exists: {filepath}")


# =========================
# RUN
# =========================

if __name__ == "__main__":
    download_models()