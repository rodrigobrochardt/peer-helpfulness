import os
import json
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

INPUT_CSV = "./data/cleaned/translated-criteria-feedbackDataset.csv"

OUTPUT_ZERO = "./data/processed/translated_llm_zero_shot.csv"
OUTPUT_FEW  = "./data/processed/translated_llm_few_shot.csv"

MODEL_NAME = "gpt-4o-mini"
N_FEW_SHOT = 6  

def select_few_shot_examples(df, n=6):
    helpful = df[df["true_label"] == 1].sample(n // 2, random_state=42)
    not_helpful = df[df["true_label"] == 0].sample(n // 2, random_state=42)
    return pd.concat([helpful, not_helpful])

def build_few_shot_block(examples_df):
    blocks = []
    for _, row in examples_df.iterrows():
        blocks.append(
            f'Feedback: "{row["text"]}"\nLabel: {row["true_label"]}'
        )
    return "\n\n".join(blocks)

BASE_SYSTEM_PROMPT = """
You are an expert in educational assessment and peer review.
Your task is to evaluate whether a peer feedback comment is HELPFUL or NOT HELPFUL.

A helpful feedback:
- Identifies a problem or weakness
- Provides constructive suggestions
- Is specific and actionable
- Helps the author improve their work
"""

JSON_INSTRUCTION = """
Return your answer strictly in JSON format:
{
  "label": 0 or 1,
  "confidence": float between 0 and 1
}
"""

def build_zero_shot_prompt(text):
    return f"""
Peer feedback:
\"\"\"{text}\"\"\"

Is this feedback helpful?
"""

def build_few_shot_prompt(text, few_shot_examples):
    return f"""
Examples:
{few_shot_examples}

Now classify the following feedback:
\"\"\"{text}\"\"\"
"""

def llm_classify(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)
    return result["label"], result["confidence"]



if __name__ == "__main__":
    df = pd.read_csv(INPUT_CSV).dropna(subset=["text"])

    few_shot_df = select_few_shot_examples(df, N_FEW_SHOT)
    few_shot_block = build_few_shot_block(few_shot_df)

    system_zero = BASE_SYSTEM_PROMPT + JSON_INSTRUCTION
    system_few  = BASE_SYSTEM_PROMPT + "\n\n" + JSON_INSTRUCTION

    zero_labels, zero_conf = [], []
    few_labels, few_conf = [], []

    print("Zero-shot..")
    for text in tqdm(df["text"]):
        try:
            l, c = llm_classify(system_zero, build_zero_shot_prompt(text))
        except:
            l, c = None, None
        zero_labels.append(l)
        zero_conf.append(c)

    print("Few-shot..")
    for text in tqdm(df["text"]):
        try:
            l, c = llm_classify(system_few, build_few_shot_prompt(text, few_shot_block))
        except:
            l, c = None, None
        few_labels.append(l)
        few_conf.append(c)

    df["pseudo_zero"] = zero_labels
    df["conf_zero"] = zero_conf
    df["pseudo_few"] = few_labels
    df["conf_few"] = few_conf

    df.to_csv(OUTPUT_ZERO, index=False)
    df.to_csv(OUTPUT_FEW, index=False)

    print("Arquivos gerados:")
    print(OUTPUT_ZERO)
    print(OUTPUT_FEW)
