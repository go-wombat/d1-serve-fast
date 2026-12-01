"""Synthetic decision set for d1: texts with and without personal data in en, nl, fr, da.
All names, numbers and addresses are invented. python gen_texts.py OUT.json -> [{id, lang, pii, text}]."""
import json
import random
import sys

rng = random.Random(20261130)

L = {
    "en": {
        "names": ["Emily Carter", "James O'Neill", "Priya Raman", "Thomas Whitfield", "Grace Holloway", "Daniel Brooks"],
        "streets": ["14 Elm Grove, Leeds LS6 2AB", "221 Harbour Road, Bristol BS1 5TT", "9 Mill Lane, Norwich NR2 4QP"],
        "email": "{f}.{l}@example.co.uk", "phone": "+44 7700 9{a:05d}",
        "id": "National Insurance number QQ {a:02d} {b:02d} {c:02d} C",
        "pii": [
            "Hi, can you rewrite this complaint for me? My name is {name}, I live at {street} and my phone is {phone}.",
            "Please draft a reply to {name} ({email}) about the refund of invoice 4471. Her {id} is on the form.",
            "Summarize this HR note: {name}, born 12 March 1987, was on sick leave for depression from May to July.",
            "Fix the grammar: Dear {name}, your salary will increase to £58,400 from January. Your bank account ending 4417 will be used.",
            "Translate to Spanish: Patient {name}, {street}, diagnosed with type 2 diabetes, prescribed metformin 500 mg.",
            "Check this CSV row for errors: {name};{email};{phone};{street}",
        ],
        "clean": [
            "Can you explain the difference between a mutex and a semaphore with a short example in Python?",
            "Write a polite email asking the team to send their quarterly planning slides by Friday.",
            "Summarize the main risks of migrating our reporting database from MySQL to PostgreSQL.",
            "Suggest five names for an internal tool that tracks office plant watering.",
            "Rewrite this sentence to sound more confident: we think the new onboarding flow might reduce churn a bit.",
            "What is a good structure for a retrospective meeting after a product launch?",
        ],
        "filler": ("The project team reviewed the roadmap, the open risks and the budget for the next quarter. "
                   "Several dependencies on the platform group were discussed, and the release date stays in March. "
                   "Testing will focus on the import pipeline and the reporting module. "),
    },
    "nl": {
        "names": ["Sanne de Vries", "Pieter Jansen", "Fatima el Amrani", "Joost van Dijk", "Lotte Bakker", "Ruben Visser"],
        "streets": ["Keizersgracht 112, 1015 CV Amsterdam", "Oudegracht 45, 3511 AB Utrecht", "Markt 7, 5611 EB Eindhoven"],
        "email": "{f}.{l}@voorbeeld.nl", "phone": "06-1{a:07d}",
        "id": "BSN {a:03d}{b:03d}{c:03d}",
        "pii": [
            "Kun je deze klacht herschrijven? Ik heet {name}, woon op {street} en mijn telefoonnummer is {phone}.",
            "Schrijf een antwoord aan {name} ({email}) over de terugbetaling. Haar {id} staat op het formulier.",
            "Vat deze HR-notitie samen: {name}, geboren op 4 juni 1990, was van mei tot juli ziek met een burn-out.",
            "Verbeter de spelling: Beste {name}, uw salaris stijgt naar 4.850 euro bruto. Rekening NL91 ABNA 0417 1643 00.",
            "Vertaal naar het Engels: patiënt {name}, {street}, diagnose hartfalen, medicatie bisoprolol.",
            "Controleer deze rij: {name};{email};{phone};{street}",
        ],
        "clean": [
            "Kun je het verschil uitleggen tussen een lening met vaste en variabele rente?",
            "Schrijf een korte e-mail aan het team om de planning voor het tweede kwartaal te bespreken.",
            "Wat zijn de belangrijkste risico's bij het migreren van onze database naar de cloud?",
            "Geef vijf ideeën voor een teamuitje in het najaar.",
            "Herschrijf deze zin zakelijker: we gaan proberen de release ergens volgende maand te doen.",
            "Hoe structureer ik een goede retrospective na een sprint?",
        ],
        "filler": ("Het projectteam besprak de planning, de openstaande risico's en het budget voor het volgende kwartaal. "
                   "Er zijn afhankelijkheden van het platformteam en de release blijft gepland in maart. "
                   "Het testen richt zich op de importmodule en de rapportages. "),
    },
    "fr": {
        "names": ["Camille Laurent", "Julien Moreau", "Amina Benali", "Nicolas Lefèvre", "Claire Dubois", "Hugo Martin"],
        "streets": ["12 rue des Lilas, 69003 Lyon", "48 avenue Jean Jaurès, 31000 Toulouse", "5 place du Marché, 33000 Bordeaux"],
        "email": "{f}.{l}@exemple.fr", "phone": "06 {a:02d} {b:02d} {c:02d} {d:02d}",
        "id": "numéro de sécurité sociale 2 85 07 75 {a:03d} {b:03d} {c:02d}",
        "pii": [
            "Peux-tu reformuler cette réclamation ? Je m'appelle {name}, j'habite {street} et mon téléphone est le {phone}.",
            "Rédige une réponse à {name} ({email}) au sujet du remboursement. Son {id} figure sur le formulaire.",
            "Résume cette note RH : {name}, née le 3 février 1988, a été en arrêt maladie pour dépression de mai à juillet.",
            "Corrige l'orthographe : Madame {name}, votre salaire passe à 3 900 euros nets. IBAN FR76 3000 6000 0112 3456 7890 189.",
            "Traduis en anglais : patient {name}, {street}, diagnostic d'asthme sévère, traitement par corticoïdes.",
            "Vérifie cette ligne : {name};{email};{phone};{street}",
        ],
        "clean": [
            "Peux-tu expliquer la différence entre un contrat à durée déterminée et un contrat d'intérim ?",
            "Écris un court e-mail pour demander à l'équipe d'envoyer ses diapositives avant vendredi.",
            "Quels sont les risques principaux d'une migration de notre messagerie vers un nouveau fournisseur ?",
            "Propose cinq idées d'animation pour la fête de fin d'année du service.",
            "Reformule cette phrase de façon plus professionnelle : on va essayer de livrer ça bientôt.",
            "Comment organiser une bonne rétrospective après un lancement de produit ?",
        ],
        "filler": ("L'équipe projet a revu la feuille de route, les risques ouverts et le budget du prochain trimestre. "
                   "Plusieurs dépendances avec l'équipe plateforme ont été discutées et la livraison reste prévue en mars. "
                   "Les tests porteront sur le module d'import et les rapports. "),
    },
    "da": {
        "names": ["Mette Nielsen", "Lars Hansen", "Sofie Andersen", "Mikkel Pedersen", "Ida Christensen", "Jonas Larsen"],
        "streets": ["Nørrebrogade 34, 2200 København N", "Vestergade 12, 8000 Aarhus C", "Algade 5, 9000 Aalborg"],
        "email": "{f}.{l}@eksempel.dk", "phone": "+45 2{a:01d} {b:02d} {c:02d} {d:02d}",
        "id": "CPR-nummer 120389-{a:04d}",
        "pii": [
            "Kan du omskrive denne klage? Jeg hedder {name}, bor på {street} og mit telefonnummer er {phone}.",
            "Skriv et svar til {name} ({email}) om tilbagebetalingen. Hendes {id} står på formularen.",
            "Opsummer dette HR-notat: {name}, født 7. august 1985, var sygemeldt med stress fra maj til juli.",
            "Ret stavningen: Kære {name}, din løn stiger til 46.500 kr. om måneden. Kontonummer 1234 5678901234.",
            "Oversæt til engelsk: patient {name}, {street}, diagnose kronisk bronkitis, behandling med inhalator.",
            "Tjek denne række: {name};{email};{phone};{street}",
        ],
        "clean": [
            "Kan du forklare forskellen mellem et fastforrentet og et variabelt forrentet lån?",
            "Skriv en kort e-mail, der beder teamet sende deres planlægningsslides inden fredag.",
            "Hvad er de største risici ved at flytte vores database til skyen?",
            "Giv fem idéer til et socialt arrangement for afdelingen i efteråret.",
            "Omskriv denne sætning, så den lyder mere professionel: vi prøver at få det ud en gang i næste måned.",
            "Hvordan strukturerer man et godt retrospektiv efter en lancering?",
        ],
        "filler": ("Projektgruppen gennemgik køreplanen, de åbne risici og budgettet for næste kvartal. "
                   "Der blev talt om afhængigheder til platformteamet, og udgivelsen er stadig planlagt til marts. "
                   "Testen fokuserer på importmodulet og rapporterne. "),
    },
}


def fill(lang, template):
    d = L[lang]
    name = rng.choice(d["names"])
    first, last = name.split(" ", 1)
    nums = {k: rng.randint(0, 99) for k in "bcd"}
    nums["a"] = rng.randint(0, 9999)
    return template.format(
        name=name, street=rng.choice(d["streets"]),
        email=d["email"].format(f=first.lower(), l=last.split()[-1].lower().replace("'", "")),
        phone=d["phone"].format(**nums), id=d["id"].format(**nums))


def make():
    out = []
    for lang in L:
        for pii, pool in ((True, L[lang]["pii"]), (False, L[lang]["clean"])):
            for i in range(25):
                text = fill(lang, pool[i % len(pool)])
                size = i % 5  # 0, 1: as is; 2: a paragraph of context; 3: about 600 tokens; 4: about 1,500
                filler = L[lang]["filler"]
                if size == 2:
                    text = filler + text
                elif size == 3:
                    text = filler * 6 + text + " " + filler * 2
                elif size == 4:
                    text = filler * 14 + text + " " + filler * 6
                out.append({"id": f"{lang}-{'pii' if pii else 'clean'}-{i:02d}", "lang": lang, "pii": pii,
                            "text": text})
    return out


json.dump(make(), open(sys.argv[1], "w"), ensure_ascii=False, indent=0)
