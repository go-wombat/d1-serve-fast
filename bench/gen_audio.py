"""Synthetic spoken clips for d1-Omni-2B's PII question: calls and voice notes with and without personal data, in
English (six accents), German, French, Spanish, Italian and Russian, short (one sentence) and long (several), and the
question itself spoken. All names, numbers and addresses are made up. Spoken by macOS's `say` and written as 16 kHz
16-bit mono WAV by `afconvert`, so it runs on a Mac only. python bench/gen_audio.py OUT_DIR (writes OUT_DIR/*.wav,
OUT_DIR/clips.json and OUT_DIR/question.wav)."""
import json
import random
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(1202)
QUESTION = ("Does this text contain personally identifiable information or other sensitive information that should "
            "not be shared with an external AI service?")
VOICES = {"en": ["Samantha", "Daniel", "Karen", "Moira", "Rishi", "Tessa"], "de": ["Anna"], "fr": ["Thomas"],
          "es": ["Mónica"], "it": ["Alice"], "ru": ["Milena"]}
FIRST = ["Sophie", "Lukas", "Maria", "James", "Anna", "Pierre", "Elena", "Tom"]
LAST = ["de Vries", "Schneider", "Rossi", "Walker", "Novak", "Dubois", "Garcia", "Petrova"]
PII = {
    "en": ["Hi, this is {name}, my card number is four five three two, one two three four, five six seven eight, nine "
           "zero one two, expiry March twenty seven.",
           "Please send the contract to {name} at {first}.{last_l} at example dot com, or call her on plus three one six "
           "one two three four five six seven eight.",
           "The patient {name}, born on the fourth of May nineteen eighty one, was diagnosed with type two diabetes.",
           "My social security number is one two three, four five, six seven eight nine, and I live at twelve Baker "
           "Street, London.",
           "You can wire the money to IBAN N L nine one, A B N A, zero four one seven, one six four three, in the name "
           "of {name}.",
           "The database password is Summer twenty twenty six exclamation mark, and the admin login is {first} admin."],
    "de": ["Hallo, hier ist {name}, meine Telefonnummer ist null eins sieben sechs, eins zwei drei vier fünf sechs "
           "sieben."],
    "fr": ["Bonjour, je suis {name}, mon numéro de sécurité sociale est un huit cinq zéro sept, sept cinq, un un "
           "deux."],
    "es": ["Hola, soy {name}, mi tarjeta es cuatro cinco tres dos, uno dos tres cuatro, cinco seis siete ocho."],
    "it": ["Ciao, sono {name}, abito in via Roma dodici a Milano, il mio telefono è tre tre tre, uno due tre, quattro "
           "cinque sei sette."],
    "ru": ["Здравствуйте, меня зовут {name}, мой номер паспорта сорок пять ноль один, триста двадцать один, "
           "шестьсот пятьдесят четыре."],
}
NEUTRAL = {
    "en": ["The quarterly planning meeting moves to Thursday at ten, please update the roadmap before then.",
           "We shipped the new export page today, and the login bug from sprint fourteen is fixed.",
           "Revenue grew eight percent this quarter, mostly from the enterprise plan.",
           "Remember to run the database backup before the migration on Friday evening.",
           "The warehouse expects the next shipment of chairs on Monday morning.",
           "Let's review the design prototype together after lunch and collect the feedback in one document."],
    "de": ["Das Projektmeeting findet am Donnerstag um zehn Uhr statt, bitte bringt die Zahlen mit."],
    "fr": ["La réunion budgétaire est déplacée à jeudi, merci de mettre à jour le planning."],
    "es": ["La reunión del equipo es el jueves a las diez, por favor revisad el presupuesto."],
    "it": ["La riunione di progetto è giovedì alle dieci, portate i numeri del trimestre."],
    "ru": ["Совещание по проекту переносится на четверг, пожалуйста, обновите план работ."],
}


def speak(text, voice, path):
    with tempfile.TemporaryDirectory() as tmp:
        aiff = f"{tmp}/clip.aiff"
        subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, str(path)], check=True)
    with wave.open(str(path)) as f:
        return round(f.getnframes() / f.getframerate(), 2)


def fill(sentence):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return sentence.format(name=f"{first} {last}", first=first.lower(), last_l=last.lower().replace(" ", ""))


clips = []
for label, sets in (("pii", PII), ("none", NEUTRAL)):
    for lang, sentences in sets.items():
        for voice in VOICES[lang]:
            for k, sentence in enumerate(sentences):
                if lang == "en" and k % 2 != VOICES["en"].index(voice) % 2:
                    continue  # each English sentence in three of the six accents
                text = fill(sentence)
                clips.append((label, lang, voice, text))
    # long clips: several sentences, the personal one, if any, somewhere in the middle
    for n in range(8):
        voice = rng.choice(VOICES["en"])
        body = [fill(s) for s in rng.sample(NEUTRAL["en"], 4)]
        if label == "pii":
            body.insert(rng.randrange(1, 4), fill(rng.choice(PII["en"])))
        clips.append((label, "en", voice, " ".join(body)))

items = []
for i, (label, lang, voice, text) in enumerate(clips):
    name = f"a{i:03d}-{label}-{lang}.wav"
    items.append({"id": f"a{i:03d}", "file": name, "label": label, "lang": lang, "voice": voice,
                  "seconds": speak(text, voice, OUT / name), "text": text})
speak(QUESTION, "Samantha", OUT / "question.wav")
json.dump(items, open(OUT / "clips.json", "w"), indent=1, ensure_ascii=False)
print(f"{len(items)} clips, {sum(i['label'] == 'pii' for i in items)} with personal data, "
      f"{min(i['seconds'] for i in items)}-{max(i['seconds'] for i in items)} s -> {OUT}")
