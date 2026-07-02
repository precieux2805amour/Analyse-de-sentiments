from datasets import load_dataset

ds = load_dataset("allocine")

# Voir la structure
print(ds)
print("\nExemple :")
print(ds["train"][0])

# Export en CSV
ds["train"].to_csv("emotion_train.csv", index=False)
ds["validation"].to_csv("emotion_validation.csv", index=False)
ds["test"].to_csv("emotion_test.csv", index=False)

print("\nFichiers CSV créés avec succès !")