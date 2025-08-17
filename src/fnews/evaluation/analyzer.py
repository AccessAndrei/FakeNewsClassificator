from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, classification_report
from wordcloud import WordCloud

def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def plot_wordcloud(texts, title: str, out_dir: str):
    ensure_dir(out_dir)
    wc = WordCloud(width=800, height=400, background_color="white", max_words=200).generate(" ".join(texts))
    plt.figure(figsize=(10,5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    out = Path(out_dir) / f"wordcloud_{title.lower().replace(' ', '_')}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return str(out)

def plot_confusion(y_true, y_pred, out_dir: str):
    ensure_dir(out_dir)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    out = Path(out_dir) / "confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return str(out)

def plot_roc(y_true, y_score, out_dir: str):
    ensure_dir(out_dir)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0,1],[0,1], lw=1, linestyle="--")
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC curve"); plt.legend(loc="lower right")
    out = Path(out_dir) / "roc_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return str(out)

def text_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, digits=3)
