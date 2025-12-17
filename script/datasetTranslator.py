import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm

INPUT_CSV_PATH = "./data/cleaned/criteria-feedbackDataset.csv"
OUTPUT_CSV_PATH = "./data/cleaned/translated-criteria-feedbackDataset.csv"

def translate_texts(df, text_column="text"):
    translator = GoogleTranslator(source="pt", target="en")
    translated_texts = []

    for text in tqdm(df[text_column], desc="Traduzindo textos"):
        if pd.isna(text):
            translated_texts.append(text)
        else:
            try:
                translated_texts.append(translator.translate(text))
            except Exception as e:
                print(f"Erro ao traduzir: {text[:50]}... | Erro: {e}")
                translated_texts.append(text)

    df[text_column] = translated_texts
    return df


if __name__ == "__main__":

    df = pd.read_csv(INPUT_CSV_PATH)
    df = translate_texts(df, text_column="text")
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")

    print(f"Arquivo traduzido salvo como: {OUTPUT_CSV_PATH}")