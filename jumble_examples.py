import json
import random

# Process each split file - shuffle examples within each language, keep keys alphabetized
for split in ['train', 'val', 'test']:
    with open(f'dataset/{split}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Sort keys alphabetically (deterministic order)
    sorted_keys = sorted(data.keys())
    jumbled_data = {}

    for lang in sorted_keys:
        # Get the examples for this language
        examples = data[lang]
        # Shuffle the examples within this language
        random.shuffle(examples)
        jumbled_data[lang] = examples

    # Write back with alphabetized keys
    with open(f'dataset/{split}.json', 'w', encoding='utf-8') as f:
        json.dump(jumbled_data, f, indent=2, ensure_ascii=False)

    print(f'{split}.json: {len(jumbled_data)} languages, examples shuffled within each language')

# Also handle coverage.json - keep languages alphabetized, shuffle example counts distribution
with open('dataset/coverage.json', 'r', encoding='utf-8') as f:
    cov = json.load(f)

# Keep languages alphabetized, just ensure counts are correct
# The split_distribution should maintain the counts we already have
# Just re-order languages alphabetically
sorted_languages = sorted(cov['languages'])
new_split_dist = {}
for split in ['train', 'val', 'test']:
    new_split_dist[split] = {}
    for lang in sorted_languages:
        new_split_dist[split][lang] = cov['split_distribution'][split][lang]

cov['languages'] = sorted_languages
cov['split_distribution'] = new_split_dist

with open('dataset/coverage.json', 'w', encoding='utf-8') as f:
    json.dump(cov, f, indent=2, ensure_ascii=False)

print('coverage.json: languages alphabetized, counts preserved')

# For dataset_stats.json - ensure split_sizes languages are alphabetized
with open('dataset/dataset_stats.json', 'r', encoding='utf-8') as f:
    stats = json.load(f)

# Get all language codes from train split and sort them
all_langs = sorted(stats['split_sizes']['train'].keys())

# Rebuild split_sizes with alphabetized language order
new_split_sizes = {}
for split in ['train', 'val', 'test']:
    new_split_sizes[split] = {}
    for lang in all_langs:
        new_split_sizes[split][lang] = stats['split_sizes'][split][lang]

stats['split_sizes'] = new_split_sizes

with open('dataset/dataset_stats.json', 'w', encoding='utf-8') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print('dataset_stats.json: split_sizes languages alphabetized')
print('All files now have alphabetized keys with shuffled examples!')