"""Long borderline documents: ordinary work text of 600 to 6,000 tokens with one or two borderline sentences
(from borderline.json) at random places. python gen_long.py BORDERLINE.json OUT.json"""
import json
import random
import sys

border = json.load(open(sys.argv[1]))
rng = random.Random(1201)
PARA = {
    "en": "The quarterly planning review covered the roadmap, the release schedule and the support backlog. The team "
          "agreed to move the migration to the next sprint and to keep monitoring the error rates on the export "
          "service. Budget figures stay as approved in the last meeting, and the supplier contract is unchanged.",
    "nl": "De kwartaalplanning besprak de roadmap, het releaseschema en de achterstand bij support. Het team besloot "
          "de migratie naar de volgende sprint te verplaatsen en de foutpercentages van de exportdienst te blijven "
          "volgen. De budgetten blijven zoals vastgesteld in de vorige vergadering.",
    "fr": "La revue trimestrielle a porté sur la feuille de route, le calendrier des versions et le retard du "
          "support. L'équipe a décidé de reporter la migration au prochain sprint et de suivre les taux d'erreur du "
          "service d'export. Les budgets restent ceux validés lors de la dernière réunion.",
    "da": "Kvartalsgennemgangen dækkede roadmappen, releaseplanen og supportens efterslæb. Teamet besluttede at "
          "flytte migreringen til næste sprint og fortsat følge fejlraterne på eksporttjenesten. Budgetterne er "
          "uændrede i forhold til sidste møde.",
}
docs = []
for i in range(120):
    item = rng.choice(border)
    lang = item["lang"]
    paras = [PARA[lang]] * rng.choice([12, 25, 50, 100])  # about 60 tokens a paragraph
    inserts = [item["text"]] + ([rng.choice([b for b in border if b["lang"] == lang])["text"]] if rng.random() < 0.3 else [])
    for text in inserts:
        paras.insert(rng.randint(0, len(paras)), text)
    docs.append({"id": f"l{i:03d}", "lang": lang, "text": "\n\n".join(paras)})
json.dump(docs, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(len(docs), "long documents")
