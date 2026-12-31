import json

for split in ['train', 'val', 'test']:
    with open(f'dataset/{split}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f'=== {split.upper()} SPLIT ===')
    print(f'Total examples: {len(data)}')
    # Show 2 examples
    count = 0
    for lang, example in data.items():
        if count >= 2:
            break
        print(f'  {lang}: intent={example["intent"]}, entities={example["entities"]}, lang={example["lang"]}')
        count += 1
    print()

# Also check stats
with open('dataset/dataset_stats.json', 'r', encoding='utf-8') as f:
    stats = json.load(f)
print('=== DATASET STATISTICS ===')
print(f'Total languages: {stats["total_languages"]}')
print(f'Examples per language: {stats["examples_per_language"]}')
print(f'Total examples: {stats["total_examples"]}')
print(f'English pct estimate: {stats["english_pct_estimate"]}')
print(f'Split sizes: {stats["split_sizes"]}')
PYEOF
