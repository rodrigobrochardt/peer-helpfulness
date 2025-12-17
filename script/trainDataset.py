import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import json
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from transformers import DataCollatorWithPadding
import os
from datasets import Dataset


df = pd.read_csv('./data/cleaned/translated-criteria-feedbackDataset.csv')
print(df.value_counts("true_label"))

MODEL_DIR = "./bert_helpful_model"
TRAIN_MODEL = True
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 4
EPOCHS = 3
SEED = 42

TRAIN_CSV = "./data/processed/labeled-merged-cleaned-Handmade_Products.csv"
TARGET_CSV = "./data/cleaned/translated-criteria-feedbackDataset.csv"
OUTPUT_DATASET = "./data/processed/translated-criteria-feedbackDataset_pseudo_labeled.csv"
device = torch.device("cpu")

training_args = TrainingArguments(
    output_dir=MODEL_DIR,
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    load_best_model_at_end=True,
    eval_strategy="epoch",
    metric_for_best_model="accuracy",
    seed=SEED,
    logging_steps=50,
    fp16=torch.cuda.is_available(),
)

def load_train_dataset(path):
    df = pd.read_csv(path)
    df = df[['text', 'is_helpful']].dropna()
    df.loc[:, 'is_helpful'] = df['is_helpful'].astype(int)
    return df


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )


def train_bert(df):
    df['is_helpful'] = df['is_helpful'].astype(int)

    if len(df) > 1000:
        df, _ = train_test_split(
            df,
            train_size=1000,
            random_state=SEED,
            stratify=df['is_helpful']
        )
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=df['is_helpful']
    )

    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    val_ds   = Dataset.from_pandas(val_df, preserve_index=False)

    train_ds = train_ds.rename_column("is_helpful", "labels")
    val_ds  = val_ds.rename_column("is_helpful", "labels")
    sample = train_ds[0]
    print(sample)
    for k, v in sample.items():
        print(k, type(v), len(v) if hasattr(v, "__len__") else v)

    for i in range(10):
        _ = train_ds[i]
    print("OK")
    
    tokenized_train_ds = train_ds.map(tokenize_function, batched=True)
    tokenized_val_ds = val_ds.map(tokenize_function, batched=True)

    tokenized_train_ds = tokenized_train_ds.remove_columns(["text"])
    tokenized_val_ds = tokenized_val_ds.remove_columns(["text"])

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {"accuracy": accuracy_score(labels, preds)}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_ds,
        eval_dataset=tokenized_val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    with open("./training_args.json", "w", encoding="utf-8") as f:
        json.dump(training_args.to_dict(), f, indent=2)

    print(tokenized_train_ds.column_names)
    trainer.train()

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    return trainer

def load_trained_model():
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    trainer = Trainer(model=model)
    return trainer

def predict_and_evaluate(trainer, path):
    df = pd.read_csv(path)
    df = df.dropna(subset=['text'])

    dataset = Dataset.from_pandas(df)
    dataset = dataset.map(tokenize_function, batched=True)
    dataset.set_format("torch", columns=["input_ids", "attention_mask"])

    predictions = trainer.predict(dataset)
    preds = np.argmax(predictions.predictions, axis=1)

    df['pseudo_label'] = preds

    accuracy = accuracy_score(df['true_label'], df['pseudo_label'])

    df.to_csv(OUTPUT_DATASET, index=False)

    print(f"Dataset salvo em: {OUTPUT_DATASET}")
    print(f"Acurácia (pseudo_label vs true_label): {accuracy:.4f}")


if __name__ == "__main__":
    global tokenizer

    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    if TRAIN_MODEL or not os.listdir(MODEL_DIR):
        print("Treinando modelo do zero..")
        tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
        train_df = load_train_dataset(TRAIN_CSV)
        trainer = train_bert(train_df)
    else:
        print("Carregando modelo treinado..")
        tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
        trainer = load_trained_model()

    print("Realizando predição da base..")
    predict_and_evaluate(trainer, TARGET_CSV)