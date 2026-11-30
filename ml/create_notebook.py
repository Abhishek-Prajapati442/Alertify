"""Generate Colab-friendly Jupyter notebook(s) in ml/notebooks/."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def create_pipeline_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "colab": {"name": "HazardWatch_ML_Pipeline.ipynb"},
    }

    cells = [
        nbf.v4.new_markdown_cell(
            "# HazardWatch AI (Alertify) — Multi-Hazard ML Pipeline\n\n"
            "Colab-friendly end-to-end training notebook for **Earthquake (probabilistic M5+ 30-day score)**, "
            "**Flood (7-day risk)**, **Cyclone (7-day track risk)**, and **Landslide (7-day risk)**.\n\n"
            "> **Educational risk estimate. Not an official warning. Follow USGS, IMD, NDMA and local authorities.**"
        ),
        nbf.v4.new_code_cell(
            "# Optional in Google Colab: clone repo & install ML requirements\n"
            "# !git clone <your-repo-url> && cd hazard-ai/ml\n"
            "# !pip install -r requirements.txt"
        ),
        nbf.v4.new_code_cell(
            "# Step 1: Download & cache datasets (--sample finishes in a few minutes)\n"
            "!python 01_download_data.py --sample"
        ),
        nbf.v4.new_code_cell(
            "# Step 2: Feature engineering using shared/hazard_features\n"
            "!python 02_build_features.py --sample"
        ),
        nbf.v4.new_code_cell(
            "# Step 3: Time-based train/val/test split, LightGBM + calibration + SHAP\n"
            "!python 03_train_models.py"
        ),
        nbf.v4.new_code_cell(
            "# Step 4: Inspect honest evaluation metrics\n"
            "import json\n"
            "from pathlib import Path\n\n"
            "metrics = json.loads(Path('models/metrics.json').read_text())\n"
            "print(json.dumps(metrics, indent=2))"
        ),
    ]
    nb["cells"] = cells

    out_path = Path(__file__).resolve().parent / "notebooks" / "HazardWatch_ML_Pipeline.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_path


if __name__ == "__main__":
    p = create_pipeline_notebook()
    print(f"Created notebook: {p}")
