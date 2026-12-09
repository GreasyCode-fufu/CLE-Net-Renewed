import os
import numpy as np
from sklearn.metrics import (confusion_matrix, classification_report, cohen_kappa_score, matthews_corrcoef, roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score)

def load_test_data(test_dir, class_names):
    img_paths, labels = [], []
    supported = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    for idx, cls_name in enumerate(class_names):
        cls_dir = os.path.join(test_dir, cls_name)
        if not os.path.isdir(cls_dir):
            print(f"  [警告] 类别目录不存在: {cls_dir}")
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(supported):
                img_paths.append(os.path.join(cls_dir, fname))
                labels.append(idx)
    return img_paths, np.array(labels)

def compute_metrics(y_true, y_pred, y_prob, num_classes, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    overall_acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    balanced_acc = float(np.mean(recall_score(y_true, y_pred, average=None, zero_division=0)))

    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    per_class = {}
    spec_list = []
    for c in range(num_classes):
        yt = (y_true == c).astype(int)
        yp = (y_pred == c).astype(int)
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0       # Sensitivity
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0       # Specificity
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        spec_list.append(spec)
        per_class[class_names[c]] = {
            "precision": prec, "recall": rec, "sensitivity": rec,
            "specificity": spec, "f1": f1, "npv": npv,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "support": int(yt.sum()),
        }

    macro_sensitivity = macro_recall                 # = 各类 recall 均值
    macro_specificity = float(np.mean(spec_list))    # 各类 specificity 均值

    auc_roc_per_class, auc_pr_per_class = {}, {}
    y_true_bin = np.eye(num_classes)[y_true]
    try:
        auc_ovr = roc_auc_score(y_true, y_prob, multi_class="ovr", average=None)
        for c in range(num_classes):
            auc_roc_per_class[class_names[c]] = float(auc_ovr[c])
    except ValueError:
        pass
    for c in range(num_classes):
        try:
            auc_pr_per_class[class_names[c]] = float(
                average_precision_score(y_true_bin[:, c], y_prob[:, c]))
        except ValueError:
            pass
    auc_roc_macro = (roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                     if len(np.unique(y_true)) == num_classes else float("nan"))
    auc_pr_macro = (float(np.mean(list(auc_pr_per_class.values())))
                    if auc_pr_per_class else float("nan"))

    return {
        "macro_f1": macro_f1, "overall_accuracy": overall_acc,
        "auc_roc_macro": auc_roc_macro, "auc_pr_macro": auc_pr_macro,
        "weighted_f1": weighted_f1, "balanced_accuracy": balanced_acc,
        "kappa": kappa, "mcc": mcc,
        "macro_precision": macro_precision, "macro_recall": macro_recall,
        "macro_sensitivity": macro_sensitivity, "macro_specificity": macro_specificity,
        "weighted_precision": weighted_precision, "weighted_recall": weighted_recall,
        "per_class": per_class, "confusion_matrix": cm,
        "auc_roc_per_class": auc_roc_per_class, "auc_pr_per_class": auc_pr_per_class,
    }
