import json
import random

# Process each split file
for split in ['train', 'val', 'test']:
    with open(f'dataset/{split}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Get the language codes
    languages = list(data.keys())

    # Jumble the order
    random.shuffle(languages)

    # Rebuild the dict in jumbled order
    jumbled_data = {}
    for lang in languages:
        jumbled_data[lang] = data[lang]

    # Write back
    with open(f'dataset/{split}.json', 'w', encoding='utf-8') as f:
        json.dump(jumbled_data, f, indent=2, ensure_ascii=False)

    print(f'{split}.json: {len(jumbled_data)} languages jumbled')

# Also jumble the coverage.json
with open('dataset/coverage.json', 'r', encoding='utf-8') as f:
    cov = json.load(f)

# Jumble the languages in split_distribution
for split in ['train', 'val', 'test']:
    langs = list(cov['split_distribution'][split].keys())
    random.shuffle(langs)
    new_dist = {}
    for lang in langs:
        new_dist[lang] = cov['split_distribution'][split][lang]
    cov['split_distribution'][split] = new_dist

# Also jumble the languages list itself
random.shuffle(cov['languages'])

# Write back
with open('dataset/coverage.json', 'w', encoding='utf-8') as f:
    json.dump(cov, f, indent=2, ensure_ascii=False)

print('coverage.json jumbled')

# Also jumble dataset_stats.json
with open('dataset/dataset_stats.json', 'r', encoding='utf-8') as f:
    stats = json.load(f)

# The split_sizes dict should be jumbled - let's just shuffle the keys
original_langs = list(stats['split_sizes']['train'].keys())
random.shuffle(original_langs)

# Rebuild the stats with jumbled order
new_stats = {}
for split in ['train', 'val', 'test']:
    new_stats[split] = {}
    for lang in original_langs:
        new_stats[split][lang] = stats['split_sizes'][split][lang]

# The split_sizes dict keys are already in order per language;
# just shuffle the inner dict values by reassigning per language

# Get all language codes from train split
all_langs = list(stats['split_sizes']['train'].keys())
random.shuffle(all_langs)

# Rebuild split_sizes with jumbled language order
new_split_sizes = {}
for split in ['train', 'val', 'test']:
    new_split_sizes[split] = {}
    for lang in all_langs:
        new_split_sizes[split][lang] = stats['split_sizes'][split][lang]

stats['split_sizes'] = new_split_sizes

with open('dataset/dataset_stats.json', 'w', encoding='utf-8') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print('dataset_stats.json jumbled')
print('All files jumbled successfully!')