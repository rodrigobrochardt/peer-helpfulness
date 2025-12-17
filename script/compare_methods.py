import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report

ZERO_FEW_CSV = "./data/processed/translated_llm_few_shot.csv"
BERT_CSV = "./data/processed/translated-criteria-feedbackDataset_pseudo_labeled.csv"

def evaluate(name, y_true, y_pred):
    print(f"\n {name}")
    print("Acurácia:", accuracy_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, digits=4))

if __name__ == "__main__":
    df_llm = pd.read_csv(ZERO_FEW_CSV)
    df_bert = pd.read_csv(BERT_CSV)

    df_llm = df_llm.dropna(subset=["true_label"])
    df_bert = df_bert.dropna(subset=["true_label"])

    y_true = df_llm["true_label"]

    evaluate(
        "Zero-shot",
        y_true,
        df_llm["pseudo_zero"]
    )

    evaluate(
        "Few-shot",
        y_true,
        df_llm["pseudo_few"]
    )

    evaluate(
        "BERT",
        df_bert["true_label"],
        df_bert["pseudo_label"]
    )
