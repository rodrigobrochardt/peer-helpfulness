import pandas as pd
import numpy as np

def preprocess_review_csv(input_file, output_file):
    df = pd.read_csv(input_file)
    print(df.columns)
    df.columns = [col.strip().lower().replace(' ', '_') for col in df.columns]

    df = df[df['text'].notna() & df['text'].str.strip().ne('') ]
    print(df['helpful_vote'].describe())

    #caracteres especiais
    df['title'] = df['title'].str.replace(r'[^\w\s]', '', regex=True)
    df['text'] = df['text'].str.replace(r'[^\w\s]', '', regex=True)

    #texto para minúsculo
    df['title'] = df['title'].str.lower()
    df['text'] = df['text'].str.lower()

    df.to_csv(output_file, index=False)

def preprocess_meta_csv(input_file, output_file):
    df = pd.read_csv(input_file)
    print(df.columns)
    df.columns = [col.strip().lower().replace(' ', '_').replace('.', '_') for col in df.columns]

    df.to_csv(output_file, index=False)


def merge_csvs(
    csv_1_path: str,
    csv_2_path: str,
    output_path: str,
    how: str = "inner"
):

    df1 = pd.read_csv(csv_1_path)
    df2 = pd.read_csv(csv_2_path)

    if 'parent_asin' not in df1.columns or 'parent_asin' not in df2.columns:
        raise ValueError("parent_asin não existe em ambos os CSVs.")

    # Remove colunas duplicadas
    duplicated_cols = set(df1.columns).intersection(df2.columns) - {'parent_asin'}
    df2 = df2.drop(columns=list(duplicated_cols))

    merged_df = pd.merge(
        df1,
        df2,
        on='parent_asin',
        how=how
    )

    merged_df.to_csv(output_path, index=False)

    print(f"Registros do csv final: {merged_df.shape[0]} | Colunas: {merged_df.shape[1]}")

def labeling_usefulness_csv(final_csv_path,output_path):

    final_csv = pd.read_csv(final_csv_path)
    final_csv['helpfulness_ratio'] = final_csv['helpful_vote'] / final_csv['rating_number']
    conditions = [
        (final_csv['helpfulness_ratio'] > 0.85),  # Condição para label 1
        (final_csv['helpfulness_ratio'] < 0.35)   # Condição para label 0
    ]
    choices = [1, 0]
    final_csv['is_helpful'] = np.select(conditions, choices, default=np.nan)

    df_labeled = final_csv.dropna(subset=['is_helpful']).copy()
    if not df_labeled.empty:
        df_labeled.loc[:, 'is_helpful'] = df_labeled['is_helpful'].astype(int)

    df_labeled.to_csv(output_path, index=False)
        
import pandas as pd

def add_true_label(target_feedback_path,target_criteria_feedback_path, threshold: int = 5) -> pd.DataFrame:
    df_feedback = pd.read_csv(target_feedback_path)
    criteria_columns = [
        'FP', 'FS', 'FT', 'FR',
        'GP1', 'GP2', 'GP3', 'GP4', 'GP5', 'GP6', 'GP7'
    ]

    df_feedback[criteria_columns] = df_feedback[criteria_columns].apply(
        pd.to_numeric, errors='coerce'
    ).fillna(0)

    df_feedback['criteria_sum'] = df_feedback[criteria_columns].sum(axis=1)
    df_feedback['true_label'] = (df_feedback['criteria_sum'] >= threshold).astype(int)
    df_feedback.drop(columns=['criteria_sum'], inplace=True)
    print("Quantidade de registros por label:"+df.value_counts("true_label"))
    df_feedback.to_csv(target_criteria_feedback_path, index=False)


if __name__ == "__main__":
    review_input_file = './data/raw/Handmade_Products.csv'
    review_output_file = './data/cleaned/cleaned-Handmade_Products.csv'
    meta_input_file = './data/raw/meta_Handmade_Products.csv'
    meta_output_file = './data/cleaned/cleaned-meta_Handmade_Products.csv'
    merged_cleaned_output_file ='./data/cleaned/merged-cleaned-Handmade_Products.csv'
    labeled_merged_cleaned_output_file= './data/processed/labeled-merged-cleaned-Handmade_Products.csv'
    target_feedback_file = "./data/raw/feedbackDataset.csv"
    target_feedback_criteria_file = "./data/cleaned/criteria-feedbackDataset.csv"
    preprocess_review_csv(review_input_file, review_output_file)
    preprocess_meta_csv(meta_input_file, meta_output_file)
    merge_csvs(review_output_file, meta_output_file, merged_cleaned_output_file)
    print(f"CSV limpo salvo em: /data/cleaned/")

    labeling_usefulness_csv(merged_cleaned_output_file,labeled_merged_cleaned_output_file)
    print(f"CSV limpo e rotulado salvo em: /data/processed/")

    add_true_label(target_feedback_file,target_feedback_criteria_file)