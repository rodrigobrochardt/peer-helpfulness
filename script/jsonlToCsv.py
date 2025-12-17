import json
import csv
import os

def jsonl_to_csv(jsonl_path):

    if not os.path.isfile(jsonl_path):
        print(f"Arquivo não enncontrado no caminho: {jsonl_path}")
        return
    
    csv_path = os.path.splitext(jsonl_path)[0] + '.csv'
    
    data = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    if not data:
        print("Arquivo jsonl vazio.")
        return
    
    headers = data[0].keys()
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)
    
    print(f"CSV salvo em: {csv_path}")

jsonl_file_path = "./data/raw/meta_Handmade_Products.jsonl"
jsonl_to_csv(jsonl_file_path)
