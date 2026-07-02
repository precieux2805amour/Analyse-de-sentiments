from datasets import load_dataset
from deep_translator import GoogleTranslator
import pandas as pd
import time
from tqdm import tqdm

EMOTION_MAPPING = {
    'admiration': 'joy', 'amusement': 'joy', 'approval': 'joy',
    'excitement': 'joy', 'gratitude': 'joy', 'joy': 'joy',
    'love': 'joy', 'optimism': 'joy', 'pride': 'joy', 'relief': 'joy',
    'disappointment': 'sadness', 'grief': 'sadness',
    'remorse': 'sadness', 'sadness': 'sadness',
    'anger': 'anger', 'annoyance': 'anger',
    'disapproval': 'anger', 'disgust': 'anger',
    'fear': 'fear', 'nervousness': 'fear',
    'surprise': 'surprise', 'realization': 'surprise',
    'confusion': 'surprise', 'curiosity': 'surprise',
    'neutral': 'neutral', 'caring': 'neutral',
    'desire': 'neutral', 'embarrassment': 'neutral',
}

LABEL_NAMES = ['admiration','amusement','anger','annoyance','approval',
               'caring','confusion','curiosity','desire','disappointment',
               'disapproval','disgust','embarrassment','excitement','fear',
               'gratitude','grief','joy','love','nervousness','optimism',
               'pride','realization','relief','remorse','sadness','surprise','neutral']

def get_emotion(label_ids):
    if not label_ids:
        return 'neutral'
    label_name = LABEL_NAMES[label_ids[0]]
    return EMOTION_MAPPING.get(label_name, 'neutral')

ds = load_dataset("google-research-datasets/go_emotions", "simplified")
df = pd.DataFrame(ds["train"].select(range(5000)))
df["emotion"] = df["labels"].apply(get_emotion)

translator = GoogleTranslator(source='en', target='fr')

def traduire(texte):
    try:
        texte = str(texte)[:300].strip()
        if len(texte) < 3:
            return texte
        result = translator.translate(texte)
        time.sleep(0.05)
        return result if result else texte
    except Exception:
        return texte

tqdm.pandas(desc="Traduction")
df["text_fr"] = df["text"].progress_apply(traduire)

df_final = df[["text_fr", "emotion"]].copy()
df_final.columns = ["text", "label"]
df_final.to_csv("dataset_fr.csv", index=False)

print("\nTerminé !")
print(df_final["label"].value_counts())
print(df_final.head(5))