from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"

test = pd.read_csv(RESULTS / "test_results.csv")
val = pd.read_csv(RESULTS / "validation_results.csv")
meta = pd.read_json(RESULTS / "metadata.json", typ="series")

winner = str(meta["overall_winner"])
dataset_rows = int(meta["instances"])
features = int(meta["features"])

def observation(row):
    return (
        f"Accuracy={row.Accuracy:.4f}, AUC={row.AUC:.4f}, "
        f"Precision={row.Precision:.4f}, Recall={row.Recall:.4f}, "
        f"F1={row.F1:.4f}, MCC={row.MCC:.4f}. "
        "The final assessment is based on the held-out test partition; "
        "the model was selected using validation weighted F1."
    )

lines = []
lines.append("# Machine Learning Assignment – 2")
lines.append("")
lines.append("## Problem Statement")
lines.append(
    "Develop and compare five classification algorithms for identifying "
    "steel plate surface-fault categories, then expose the trained models "
    "through an interactive Streamlit application."
)
lines.append("")
lines.append("## Dataset Description")
lines.append(
    f"The Steel Plates Faults dataset contains {dataset_rows} observations "
    f"and {features} input features and represents seven fault categories. "
    "The data are sourced from the UCI Machine Learning Repository."
)
lines.append("")
lines.append("## Data Split")
lines.append(
    "The dataset was divided using stratified sampling into approximately "
    "70% training, 15% validation and 15% final test data. The validation "
    "partition is used for model selection, while the final test partition "
    "remains held out until final evaluation."
)
lines.append("")
lines.append("## Model Comparison – Final Test Set")
lines.append("")
lines.append(
    "| ML Model | Accuracy | AUC | Precision | Recall | F1 | MCC |"
)
lines.append("|---|---:|---:|---:|---:|---:|---:|")
for _, r in test.iterrows():
    lines.append(
        f"| {r['Model']} | {r['Accuracy']:.4f} | {r['AUC']:.4f} | "
        f"{r['Precision']:.4f} | {r['Recall']:.4f} | "
        f"{r['F1']:.4f} | {r['MCC']:.4f} |"
    )

lines.append("")
lines.append("## Observations")
for _, r in test.iterrows():
    lines.append(f"- **{r['Model']}**: {observation(r)}")
lines.append("")
lines.append(f"### Overall Winner")
lines.append(
    f"**{winner}** was selected using the validation weighted F1 score. "
    "Its final test-set metrics are shown in the comparison table above."
)
lines.append("")
lines.append("## Streamlit Application")
lines.append(
    "The application provides CSV upload, model selection, prediction, "
    "evaluation metrics, classification report and confusion matrix. "
    "A screenshot from BITS Virtual Lab and the final GitHub/Streamlit links "
    "should be added before submission."
)
lines.append("")
lines.append("## Submission Links")
lines.append("- GitHub Repository: <ADD YOUR GITHUB LINK>")
lines.append("- Live Streamlit App: <ADD YOUR STREAMLIT LINK>")
lines.append("- BITS Virtual Lab Screenshot: <INSERT SCREENSHOT>")
lines.append("")
lines.append("## Academic Integrity Note")
lines.append(
    "Customize the repository name, UI text, comments, observations and "
    "presentation before submission. Verify every reported number by running "
    "the supplied pipeline in BITS Virtual Lab."
)

out = BASE / "final_report.md"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Generated {out}")
