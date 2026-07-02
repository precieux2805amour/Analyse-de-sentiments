import pandas as pd

df = pd.read_csv("dataset_final_fr.csv")

# Traduction des labels en français
label_map = {
    'joy':      'joie',
    'sadness':  'tristesse',
    'anger':    'colere',
    'fear':     'peur',
    'surprise': 'surprise',
    'neutral':  'neutre'
}

df['label'] = df['label'].map(label_map)

print("Labels traduits :")
print(df['label'].value_counts())
print(df.head(5))

df.to_csv("dataset_final_fr.csv", index=False)
print("\nFichier mis à jour !")