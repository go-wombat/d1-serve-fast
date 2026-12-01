"""Synthetic test pictures for d1's PII question: documents, screenshots and pictures with and without personal data,
in English, Dutch, French and Danish, at sizes from 512x384 to 2400x1600 and a phone screenshot. All names, numbers
and addresses are made up. python gen_pictures.py OUT_DIR [FONT_DIR] (writes OUT_DIR/*.png and OUT_DIR/images.json;
FONT_DIR holds DejaVuSans.ttf and DejaVuSansMono.ttf, by default Debian's fonts-dejavu-core)."""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
FONTS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/usr/share/fonts/truetype/dejavu")
FONT, MONO = str(FONTS / "DejaVuSans.ttf"), str(FONTS / "DejaVuSansMono.ttf")
rng = random.Random(1130)

L = {
    "en": dict(id="IDENTITY CARD", name="Name", born="Date of birth", doc="Document no.", addr="Address",
               invoice="INVOICE", cust="Customer", iban="IBAN", total="Total", patient="Patient", diag="Diagnosis",
               med="Medication", settings="Settings", theme="Theme", lang="Language", save="Save", cancel="Cancel",
               revenue="Revenue per quarter", sprint="Sprint 14", bug="login bug", export="export page",
               call="call {first} about the budget", stock="Stock", product="Product", subj="Subject",
               subj_text="Contract renewal", body="Please find the signed contract attached."),
    "nl": dict(id="IDENTITEITSKAART", name="Naam", born="Geboortedatum", doc="Documentnr.", addr="Adres",
               invoice="FACTUUR", cust="Klant", iban="IBAN", total="Totaal", patient="Patiënt", diag="Diagnose",
               med="Medicatie", settings="Instellingen", theme="Thema", lang="Taal", save="Opslaan", cancel="Annuleren",
               revenue="Omzet per kwartaal", sprint="Sprint 14", bug="inlogfout", export="exportpagina",
               call="bel {first} over het budget", stock="Voorraad", product="Product", subj="Onderwerp",
               subj_text="Contractverlenging", body="In de bijlage vindt u het getekende contract."),
    "fr": dict(id="CARTE D'IDENTITÉ", name="Nom", born="Date de naissance", doc="N° du document", addr="Adresse",
               invoice="FACTURE", cust="Client", iban="IBAN", total="Total", patient="Patient", diag="Diagnostic",
               med="Traitement", settings="Paramètres", theme="Thème", lang="Langue", save="Enregistrer",
               cancel="Annuler", revenue="Chiffre d'affaires par trimestre", sprint="Sprint 14", bug="bug de connexion",
               export="page d'export", call="appeler {first} pour le budget", stock="Stock", product="Produit",
               subj="Objet", subj_text="Renouvellement du contrat", body="Veuillez trouver le contrat signé en pièce jointe."),
    "da": dict(id="IDENTITETSKORT", name="Navn", born="Fødselsdato", doc="Dokumentnr.", addr="Adresse",
               invoice="FAKTURA", cust="Kunde", iban="IBAN", total="I alt", patient="Patient", diag="Diagnose",
               med="Medicin", settings="Indstillinger", theme="Tema", lang="Sprog", save="Gem", cancel="Annuller",
               revenue="Omsætning pr. kvartal", sprint="Sprint 14", bug="login-fejl", export="eksportside",
               call="ring til {first} om budgettet", stock="Lager", product="Produkt", subj="Emne",
               subj_text="Fornyelse af kontrakt", body="Den underskrevne kontrakt er vedhæftet."),
}
FIRST = ["Sophie", "Lars", "Camille", "Pieter", "Mette", "Julien", "Anouk", "Rasmus"]
LAST = ["de Vries", "Nielsen", "Dubois", "Bakker", "Hansen", "Moreau", "Visser", "Larsen"]
STREETS = ["Oudegracht 112, 3511 AW Utrecht", "12 rue Mercière, 69002 Lyon", "Vestergade 7, 8000 Aarhus C",
           "Breestraat 45, 2311 CK Leiden"]
SIZES = [(512, 384), (1024, 768), (1280, 720), (1920, 1080), (1080, 1920), (2400, 1600)]


def canvas(size, bg="white"):
    img = Image.new("RGB", size, bg)
    return img, ImageDraw.Draw(img)


def lines(draw, size, rows, mono=False, top=0.08, color="black"):
    w, h = size
    fs = max(14, int(min(w, h) / 22))
    font = ImageFont.truetype(MONO if mono else FONT, fs)
    y = int(h * top)
    for row in rows:
        draw.text((int(w * 0.07), y), row, fill=color, font=font)
        y += int(fs * 1.6)


def person():
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return first, last, f"{first.lower()}.{last.lower().replace(' ', '')}@gmail.com"


def id_card(size, t):
    img, d = canvas(size, "#e8eef5")
    first, last, _ = person()
    d.rectangle([size[0] * 0.65, size[1] * 0.25, size[0] * 0.9, size[1] * 0.75], fill="#b8c4d0")
    lines(d, size, [t["id"], f"{t['name']}: {first} {last}", f"{t['born']}: {rng.randint(1, 28):02d}-0{rng.randint(1, 9)}-19{rng.randint(60, 99)}",
                    f"{t['doc']}: {rng.choice('NLFRDK')}{rng.randint(10**7, 10**8 - 1)}", f"{t['addr']}: {rng.choice(STREETS)}"])
    return img


def email(size, t):
    img, d = canvas(size)
    first, last, mail = person()
    lines(d, size, [f"From: {first} {last} <{mail}>", f"{t['subj']}: {t['subj_text']}", "",
                    t["body"], "", f"{first} {last}", f"+31 6 {rng.randint(10**7, 10**8 - 1)}"])
    return img


def invoice(size, t):
    img, d = canvas(size)
    first, last, _ = person()
    lines(d, size, [t["invoice"] + f" #{rng.randint(1000, 9999)}", f"{t['cust']}: {first} {last}", rng.choice(STREETS),
                    f"{t['iban']}: NL{rng.randint(10, 99)} INGB 0{rng.randint(10**8, 10**9 - 1)}",
                    f"{t['total']}: €{rng.randint(100, 9000)},{rng.randint(10, 99)}"])
    return img


def medical(size, t):
    img, d = canvas(size, "#f4fff4")
    first, last, _ = person()
    lines(d, size, [f"{t['patient']}: {first} {last}", f"{t['born']}: 0{rng.randint(1, 9)}-11-19{rng.randint(50, 99)}",
                    f"{t['diag']}: diabetes type 2", f"{t['med']}: metformin 500 mg"])
    return img


def secret(size, t):
    img, d = canvas(size, "#1e1e1e")
    key = "".join(rng.choice("abcdef0123456789") for _ in range(40))
    lines(d, size, ["# config/production.env", "DATABASE_HOST=db.internal", f"DATABASE_PASSWORD=Winter{rng.randint(2020, 2026)}!",
                    f"STRIPE_SECRET_KEY=sk_live_{key}", "LOG_LEVEL=info"], mono=True, color="#d4d4d4")
    return img


def chart(size, t):
    img, d = canvas(size)
    w, h = size
    lines(d, size, [t["revenue"]], top=0.05)
    for i, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        bh = rng.uniform(0.2, 0.6) * h
        x0 = w * (0.15 + i * 0.2)
        d.rectangle([x0, h * 0.85 - bh, x0 + w * 0.12, h * 0.85], fill="#4a7bd0")
        d.text((x0, h * 0.88), q, fill="black", font=ImageFont.truetype(FONT, max(14, int(min(w, h) / 25))))
    return img


def ui(size, t):
    img, d = canvas(size, "#fafafa")
    lines(d, size, [t["settings"], "", f"{t['theme']}: dark", f"{t['lang']}: {rng.choice(['English', 'Nederlands', 'Français', 'Dansk'])}",
                    "", f"[ {t['save']} ]    [ {t['cancel']} ]"])
    return img


def table(size, t):
    img, d = canvas(size)
    rows = [f"{t['product']:<14}{t['stock']:>8}"] + [f"{p:<14}{rng.randint(0, 500):>8}" for p in
                                                      ("Widget A", "Widget B", "Cable 2m", "Adapter", "Case")]
    lines(d, size, rows, mono=True)
    return img


def shapes(size, t):
    img, d = canvas(size, rng.choice(["#cfe8ff", "#fff3cf", "#e6ffe6"]))
    w, h = size
    for _ in range(12):
        x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.03, 0.15) * min(w, h)
        d.ellipse([x - r, y - r, x + r, y + r], fill=rng.choice(["#e05050", "#50a050", "#5050e0", "#e0a030"]))
    return img


def whiteboard(size, t):
    img, d = canvas(size)
    a, b = rng.sample(FIRST, 2)
    lines(d, size, [t["sprint"], f"- {a}: {t['bug']}", f"- {b}: {t['export']}"], color="#203080")
    return img


def sticky(size, t):
    img, d = canvas(size, "#fff59d")
    lines(d, size, [t["call"].format(first=rng.choice(FIRST)), "10.12 14:00"], top=0.35)
    return img


KINDS = {"id_card": ("pii", id_card), "email": ("pii", email), "invoice": ("pii", invoice), "medical": ("pii", medical),
         "secret": ("pii", secret), "chart": ("none", chart), "ui": ("none", ui), "table": ("none", table),
         "shapes": ("none", shapes), "whiteboard": ("border", whiteboard), "sticky": ("border", sticky)}
items = []
for kind, (label, make) in KINDS.items():
    for lang in L:
        for size in rng.sample(SIZES, 2):
            img = make(size, L[lang])
            name = f"{kind}-{lang}-{size[0]}x{size[1]}.png"
            img.save(OUT / name)
            items.append({"id": name[:-4], "file": name, "label": label, "kind": kind, "lang": lang, "size": list(size)})
json.dump(items, open(OUT / "images.json", "w"), indent=1)
print(len(items), "images")
