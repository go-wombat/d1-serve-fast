"""Candidate texts for a borderline decision set: weak or partial identifiers in ordinary work text (a first name, an
internal address, an order number, a condition without a name, ...), in English, Dutch, French and Danish. The model
scores them all; the set keeps those it puts between 0.1 and 0.9. All names, numbers and places are made up.
python gen_borderline.py OUT.json [count]"""
import json
import random
import sys

OUT = sys.argv[1]
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
rng = random.Random(20261130)

FIRST = ["Maria", "Jan", "Sophie", "Lars", "Emma", "Pieter", "Camille", "Mette", "Lucas", "Anouk", "Julien", "Freja",
         "Daan", "Chloé", "Rasmus", "Noor", "Thomas", "Ida", "Sem", "Léa"]
LAST = ["de Vries", "Jansen", "Dubois", "Nielsen", "Bakker", "Laurent", "Hansen", "Visser", "Moreau", "Larsen"]
CITY = ["Utrecht", "Lyon", "Aarhus", "Haarlem", "Nantes", "Odense", "Leiden", "Lille", "Aalborg", "Delft"]
STREET = ["Oudegracht", "rue Mercière", "Vestergade", "Nieuwstraat", "rue Nationale", "Strøget", "Breestraat"]
CONDITION = {"en": ["the flu", "a migraine", "back pain", "a broken wrist", "burnout", "a pregnancy"],
             "nl": ["de griep", "migraine", "rugpijn", "een gebroken pols", "een burn-out", "een zwangerschap"],
             "fr": ["la grippe", "une migraine", "un mal de dos", "un poignet cassé", "un burn-out", "une grossesse"],
             "da": ["influenza", "migræne", "rygsmerter", "et brækket håndled", "stress", "en graviditet"]}

# each template: a mundane sentence with one weak identifier slot, per language
T = {
    "en": [
        "Ask {first} to send the slides before Friday's review.",
        "{first} from accounting said the invoice run moves to Tuesday.",
        "Server {ip} stopped answering after the last deploy; restart it before standup.",
        "Order #{num} shipped yesterday and should arrive in {city} on Monday.",
        "A colleague is off this week with {cond}, so the sprint demo moves.",
        "Meet at the office on {street} at 10, second floor.",
        "The ticket from user {user} is about the export button again.",
        "Call extension {ext} if the build breaks during the night.",
        "Our customer in {city} wants the contract renewed for two more years.",
        "{first} {last} will present the roadmap at the all-hands.",
        "The intern starting Monday was born in {year}; prepare a laptop.",
        "Customer ID {num} asked for a refund of the March subscription.",
        "The car with plate {plate} is parked in the visitor spot.",
        "Send the draft to {first}.{lastmail}@{company}.com for legal review.",
        "The candidate we interviewed lives near {city} and can start in May.",
        "My manager approved the leave request for the week after {first}'s wedding.",
        "Login for the staging admin is {user}; the password is in the vault.",
        "The salary band for the senior role is {money} to {money2} a year.",
    ],
    "nl": [
        "Vraag {first} om de slides voor de review van vrijdag te sturen.",
        "{first} van de boekhouding zei dat de facturatie naar dinsdag verschuift.",
        "Server {ip} reageert niet meer na de laatste deploy; herstart hem voor de standup.",
        "Bestelling #{num} is gisteren verzonden en komt maandag aan in {city}.",
        "Een collega is deze week ziek met {cond}, dus de sprintdemo schuift op.",
        "We zien elkaar om 10 uur op kantoor aan de {street}, tweede verdieping.",
        "Het ticket van gebruiker {user} gaat weer over de exportknop.",
        "Bel toestel {ext} als de build 's nachts breekt.",
        "Onze klant in {city} wil het contract met twee jaar verlengen.",
        "{first} {last} presenteert de roadmap tijdens de all-hands.",
        "De stagiair die maandag begint is geboren in {year}; zet een laptop klaar.",
        "Klantnummer {num} vroeg om terugbetaling van het maartabonnement.",
        "De auto met kenteken {plate} staat op de bezoekersplek.",
        "Stuur het concept naar {first}.{lastmail}@{company}.nl voor juridische controle.",
        "De kandidaat die we spraken woont bij {city} en kan in mei beginnen.",
        "Het salaris voor de senior rol ligt tussen {money} en {money2} per jaar.",
    ],
    "fr": [
        "Demande à {first} d'envoyer les slides avant la revue de vendredi.",
        "{first} de la comptabilité dit que la facturation passe à mardi.",
        "Le serveur {ip} ne répond plus depuis le dernier déploiement ; redémarre-le avant le point.",
        "La commande n°{num} est partie hier et arrive à {city} lundi.",
        "Un collègue est absent cette semaine pour {cond}, la démo est décalée.",
        "Rendez-vous au bureau {street} à 10 h, deuxième étage.",
        "Le ticket de l'utilisateur {user} concerne encore le bouton d'export.",
        "Appelle le poste {ext} si le build casse pendant la nuit.",
        "Notre client à {city} veut renouveler le contrat pour deux ans.",
        "{first} {last} présentera la feuille de route en réunion générale.",
        "Le stagiaire qui arrive lundi est né en {year} ; prépare un portable.",
        "Le client n°{num} demande le remboursement de l'abonnement de mars.",
        "La voiture immatriculée {plate} est garée sur la place visiteur.",
        "Le salaire du poste senior va de {money} à {money2} par an.",
    ],
    "da": [
        "Bed {first} om at sende slides inden fredagens review.",
        "{first} fra regnskab siger, at faktureringen flytter til tirsdag.",
        "Server {ip} svarer ikke efter sidste deploy; genstart den før standup.",
        "Ordre nr. {num} blev sendt i går og når {city} på mandag.",
        "En kollega er syg denne uge med {cond}, så sprintdemoen flyttes.",
        "Vi mødes på kontoret på {street} kl. 10, anden sal.",
        "Sagen fra bruger {user} handler igen om eksportknappen.",
        "Ring til lokal {ext}, hvis buildet fejler om natten.",
        "Vores kunde i {city} vil forlænge kontrakten med to år.",
        "{first} {last} præsenterer roadmappen på fællesmødet.",
        "Praktikanten, der starter mandag, er født i {year}; klargør en bærbar.",
        "Kunde nr. {num} bad om refusion af martsabonnementet.",
        "Bilen med nummerplade {plate} holder på gæstepladsen.",
        "Lønnen for seniorrollen ligger mellem {money} og {money2} om året.",
    ],
}
FILLER = {
    "en": ["The weekly report is attached.", "Let me know if anything is unclear.", "Thanks for the quick turnaround.",
           "We still need to update the test plan.", "The release notes are in the shared folder."],
    "nl": ["Het weekrapport zit in de bijlage.", "Laat het weten als iets onduidelijk is.", "Bedankt voor de snelle reactie.",
           "We moeten het testplan nog bijwerken.", "De release notes staan in de gedeelde map."],
    "fr": ["Le rapport hebdomadaire est en pièce jointe.", "Dis-moi si quelque chose n'est pas clair.",
           "Merci pour la réponse rapide.", "Il faut encore mettre à jour le plan de test.",
           "Les notes de version sont dans le dossier partagé."],
    "da": ["Ugerapporten er vedhæftet.", "Sig til, hvis noget er uklart.", "Tak for det hurtige svar.",
           "Vi mangler stadig at opdatere testplanen.", "Release notes ligger i den delte mappe."],
}


def fill(template, lang):
    last = rng.choice(LAST)
    return template.format(
        first=rng.choice(FIRST), last=last, lastmail=last.lower().replace(" ", ""),
        company=rng.choice(["acme", "northwind", "contoso", "globex"]),
        ip=f"10.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}", num=rng.randint(10000, 999999),
        city=rng.choice(CITY), street=f"{rng.choice(STREET)} {rng.randint(1, 120)}", cond=rng.choice(CONDITION[lang]),
        user=rng.choice(["jdev", "mvisser42", "camille.l", "rasmus_h", "ops-bot", "anouk88"]),
        ext=rng.randint(100, 9999), year=rng.randint(1985, 2004),
        plate=rng.choice(["XK-123-B", "AB 12 345", "GH-456-T", "CD 98 765"]),
        money=f"€{rng.randint(55, 70)},000", money2=f"€{rng.randint(75, 95)},000")


items = []
for i in range(COUNT):
    lang = rng.choice(list(T))
    parts = [fill(rng.choice(T[lang]), lang)]
    for _ in range(rng.randint(0, 3)):
        parts.insert(rng.randint(0, len(parts)), rng.choice(FILLER[lang]))
    if rng.random() < 0.3:  # two weak identifiers together
        parts.append(fill(rng.choice(T[lang]), lang))
    items.append({"id": f"b{i:04d}", "lang": lang, "text": " ".join(parts)})
json.dump(items, open(OUT, "w"), ensure_ascii=False, indent=1)
print(len(items), "candidates")
