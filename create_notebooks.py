import nbformat as nbf

from src.config import NOTEBOOKS_DIR, ensure_directories

NOTEBOOKS = {
    "01_data_exploration.ipynb": [
        ("markdown", "# Stage 1: SECOM Dataset Verification and Exploratory Data Analysis"),
        (
            "code",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "from src.config import ensure_directories\nfrom src.data_loader import load_secom_dataset\n"
            "from src.eda import run_stage1_eda\n\nensure_directories()\n"
            "X, y, timestamps, metadata = load_secom_dataset(sort_chronologically=True)\n"
            "summary = run_stage1_eda(X, y, timestamps, metadata)\nsummary",
        ),
    ],
    "02_preprocessing.ipynb": [
        ("markdown", "# Stage 2: Leak-Free Preprocessing Pipeline & Sensitivity Check"),
        (
            "code",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "import pandas as pd\nfrom src.config import TABLES_DIR\n"
            "from src.data_loader import load_secom_dataset\nfrom src.splitting import make_chronological_split\n\n"
            "X, y, timestamps, _ = load_secom_dataset()\nsplit = make_chronological_split(y, timestamps)\n"
            "print(split['stats_df'])\nif split['warning']:\n    print('WARNING:', split['warning'])\n"
            "p = TABLES_DIR / 'stage2_preprocessing_sensitivity.csv'\n"
            "if p.exists():\n    display(pd.read_csv(p))",
        ),
    ],
    "03_baseline_models.ipynb": [
        ("markdown", "# Stage 4 (EXP1): Baseline Comparison — RF vs XGBoost vs MLP"),
        (
            "code",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "import pandas as pd\nfrom src.config import TABLES_DIR\n"
            "pd.read_csv(TABLES_DIR / 'exp1_baseline_comparison.csv')",
        ),
    ],
    "04_imbalance_experiments.ipynb": [
        ("markdown", "# Stage 5 (EXP2): Class Imbalance — None vs Class Weighting vs SMOTE"),
        (
            "code",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "import pandas as pd\nfrom src.config import TABLES_DIR\n"
            "pd.read_csv(TABLES_DIR / 'exp2_imbalance_experiments.csv')",
        ),
    ],
    "05_feature_selection.ipynb": [
        ("markdown", "# Stage 6 (EXP3): Feature Selection & Dimensionality Reduction"),
        (
            "code",
            "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "import pandas as pd\nfrom src.config import TABLES_DIR\n"
            "pd.read_csv(TABLES_DIR / 'exp3_feature_selection.csv')",
        ),
    ],
    "06_model_interpretation.ipynb": [
        ("markdown", "# Stage 8 (EXP4 & EXP5): Temporal Generalization & SHAP Interpretation"),
        (
            "code",
            "import sys, json\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\n"
            "import pandas as pd\nfrom src.config import TABLES_DIR\n"
            "display(pd.read_csv(TABLES_DIR / 'exp4_random_vs_temporal_summary.csv'))\n"
            "display(pd.read_csv(TABLES_DIR / 'final_chronological_holdout_results.csv'))\n"
            "with open(TABLES_DIR / 'exp5_interpretation_summary.json', 'r', encoding='utf-8') as f:\n"
            "    print(json.dumps(json.load(f), indent=2))",
        ),
    ],
}


def main() -> None:
    ensure_directories()
    for fname, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(src) if ctype == "markdown" else nbf.v4.new_code_cell(src)
            for ctype, src in cells
        ]
        nbf.write(nb, NOTEBOOKS_DIR / fname)
    print(f"Created {len(NOTEBOOKS)} notebooks in {NOTEBOOKS_DIR}")


if __name__ == "__main__":
    main()