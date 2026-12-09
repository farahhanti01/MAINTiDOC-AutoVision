"""Compare text-only and text-plus-image retrieval on the annotated 20-query set."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.rag import MaintiDocRAG  # noqa: E402


TOP_K = 5


def top_unique_pages(sources, pdf_name, limit=TOP_K):
    """Collapse text/image hits from the same manual page into one ranked page."""
    pages = []
    seen = set()
    for source in sources:
        if source["pdf"].casefold() != pdf_name.casefold():
            continue
        page = int(source["page"])
        if page in seen:
            continue
        seen.add(page)
        pages.append({"page": page, "type": source["type"]})
        if len(pages) == limit:
            break
    return pages


def metricas(pages, pages_pertinentes, k=TOP_K):
    pertinents = set(pages_pertinentes)
    retrieved = [int(item["page"]) for item in pages[:k]]
    hits = [page in pertinents for page in retrieved]
    recall = sum(page in pertinents for page in retrieved) / len(pertinents)
    reciprocal_rank = next(
        (1.0 / rank for rank, hit in enumerate(hits, 1) if hit), 0.0
    )
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, hit in enumerate(hits, 1) if hit)
    ideal_hits = min(len(pertinents), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "recall_at_5": recall,
        "mrr_at_5": reciprocal_rank,
        "ndcg_at_5": dcg / idcg if idcg else 0.0,
    }


def resume(mesures):
    return {
        cle: sum(item[cle] for item in mesures) / len(mesures)
        for cle in ("recall_at_5", "mrr_at_5", "ndcg_at_5")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path,
        default=ROOT / "evaluation" / "questions_20.json",
    )
    parser.add_argument("--pdf", type=Path, help="Remplace le PDF défini dans le jeu de questions")
    parser.add_argument(
        "--inventaire", type=Path,
        default=ROOT / "evaluation" / "inventaire_eval.csv",
    )
    parser.add_argument("--index", default=".maintidoc_rag/evaluation")
    parser.add_argument("--utilisateur", default="eval")
    parser.add_argument("--candidats", type=int, default=30)
    parser.add_argument("--sortie", type=Path, default=ROOT / "evaluation" / "resultats_20")
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL"))
    args = parser.parse_args()

    jeu = json.loads(args.questions.read_text(encoding="utf-8"))
    pdf = (args.pdf or (ROOT / jeu["corpus"])).resolve(strict=True)
    if args.candidats < TOP_K:
        parser.error("--candidats doit être supérieur ou égal à 5.")
    questions = jeu["questions"]
    if len(questions) != 20:
        parser.error(f"Le jeu doit contenir exactement 20 questions; trouvé : {len(questions)}.")

    rag = MaintiDocRAG(
        pdfs=[pdf],
        dossier_index=args.index,
        inventaire=args.inventaire,
        ocr="off",
        qdrant_url=args.qdrant_url,
        qdrant_api_key=os.environ.get("QDRANT_API_KEY"),
    )

    lignes = []
    metriques_texte = []
    metriques_multimodales = []
    for question in questions:
        pages_pertinentes = [int(page) for page in question["relevant_pages"]]
        sources_texte = rag.rechercher(
            question=question["question"], type_resultat="texte",
            k=args.candidats, utilisateur=args.utilisateur,
        )
        sources_multimodales = rag.rechercher(
            question=question["question"], type_resultat="tous",
            k=args.candidats, utilisateur=args.utilisateur,
        )
        pages_texte = top_unique_pages(sources_texte, pdf.name)
        pages_multimodales = top_unique_pages(sources_multimodales, pdf.name)
        score_texte = metricas(pages_texte, pages_pertinentes)
        score_multimodal = metricas(pages_multimodales, pages_pertinentes)
        metriques_texte.append(score_texte)
        metriques_multimodales.append(score_multimodal)
        lignes.append({
            "id": question["id"],
            "question": question["question"],
            "pages_pertinentes": pages_pertinentes,
            "texte_seul": pages_texte,
            "texte_et_images": pages_multimodales,
            "metriques_texte_seul": score_texte,
            "metriques_texte_et_images": score_multimodal,
        })

    rapport = {
        "corpus": str(pdf.relative_to(ROOT)) if pdf.is_relative_to(ROOT) else pdf.name,
        "nombre_questions": len(questions),
        "k": TOP_K,
        "mode_texte_seul": "Qdrant type=texte + BM25 + RRF",
        "mode_texte_et_images": "Qdrant type=tous (texte et images) + BM25 + RRF",
        "annotation": jeu.get("annotation", ""),
        "resume_texte_seul": resume(metriques_texte),
        "resume_texte_et_images": resume(metriques_multimodales),
        "delta_multimodal_moins_texte": {
            cle: resume(metriques_multimodales)[cle] - resume(metriques_texte)[cle]
            for cle in ("recall_at_5", "mrr_at_5", "ndcg_at_5")
        },
        "resultats_par_question": lignes,
    }
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.sortie.with_suffix(".json")
    csv_path = args.sortie.with_suffix(".csv")
    json_path.write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fichier:
        colonnes = [
            "id", "question", "pages_pertinentes", "pages_texte_seul",
            "pages_texte_et_images", "recall_texte", "recall_multimodal",
            "mrr_texte", "mrr_multimodal", "ndcg_texte", "ndcg_multimodal",
        ]
        writer = csv.DictWriter(fichier, fieldnames=colonnes)
        writer.writeheader()
        for ligne in lignes:
            writer.writerow({
                "id": ligne["id"],
                "question": ligne["question"],
                "pages_pertinentes": ";".join(map(str, ligne["pages_pertinentes"])),
                "pages_texte_seul": ";".join(str(item["page"]) for item in ligne["texte_seul"]),
                "pages_texte_et_images": ";".join(str(item["page"]) for item in ligne["texte_et_images"]),
                "recall_texte": ligne["metriques_texte_seul"]["recall_at_5"],
                "recall_multimodal": ligne["metriques_texte_et_images"]["recall_at_5"],
                "mrr_texte": ligne["metriques_texte_seul"]["mrr_at_5"],
                "mrr_multimodal": ligne["metriques_texte_et_images"]["mrr_at_5"],
                "ndcg_texte": ligne["metriques_texte_seul"]["ndcg_at_5"],
                "ndcg_multimodal": ligne["metriques_texte_et_images"]["ndcg_at_5"],
            })

    print(json.dumps({
        "questions": len(questions),
        "texte_seul": rapport["resume_texte_seul"],
        "texte_et_images": rapport["resume_texte_et_images"],
        "delta": rapport["delta_multimodal_moins_texte"],
        "rapport_json": str(json_path),
        "resultats_csv": str(csv_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
