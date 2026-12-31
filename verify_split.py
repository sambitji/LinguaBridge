import json

with open('dataset/coverage.json', 'r', encoding='utf-8') as f:
    cov = json.load(f)

print('Coverage distribution:')
for split, dist in cov['split_distribution'].items():
    print(f'  {split}: {dist}')

print()
print(f'Total languages: {cov["total_languages"]}')
print(f'Examples per language: {cov["examples_per_language"]}')

# Check that all 22 languages are in all 3 splits
languages = cov['languages']
missing_train = []
missing_val = []
missing_test = []

for lang in languages:
    if lang not in cov['split_distribution']['train']:
        missing_train.append(lang)
    if lang not in cov['split_distribution']['val']:
        missing_val.append(lang)
    if lang not in cov['split_distribution']['test']:
        missing_test.append(lang)

print()
print(f'Languages missing from train: {len(missing_train)} - {missing_train[:3] if missing_train else "none"}')
print(f'Languages missing from val: {len(missing_val)} - {missing_val[:3] if missing_val else "none"}')
print(f'Languages missing from test: {len(missing_test)} - {missing_test[:3] if missing_test else "none"}')

# Also check the actual dataset files
for split in ['train', 'val', 'test']:
    with open(f'dataset/{split}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    total_examples = sum(len(examples) for examples in data.values())
    known_languages = sum(1 for lang in data if lang in languages)
    print(f'{split}: {total_examples} examples across {known_languages} known languages')