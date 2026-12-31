import json

for split in ['train', 'val', 'test']:
    with open(f'dataset/{split}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f'=== {split.upper()} SPLIT ===')
    print(f'Total languages: {len(data)}')
    print(f'Total examples: {sum(len(examples) for examples in data.values())}')
    # Show 2 examples
    count = 0
    for lang, examples in data.items():
        if not examples:
            continue
        for example in examples:
            print(f'  {lang}: intent={example["intent"]}, entities={example["entities"]}, lang={example["lang"]}')
            break
        count += 1
        if count >= 2:
            break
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
