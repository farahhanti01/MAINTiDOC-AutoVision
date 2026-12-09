#!/usr/bin/env python
"""Script d'évaluation de la recherche MAINTiDOC L2.

Calcule Recall@5, MRR@10, nDCG@5 pour deux configurations :
- Texte seul (BGE-M3 + BM25 + RRF)
- Texte + Images fusionnés (BGE-M3 + CLIP + BM25 + RRF)

Analyse 3 échecs principaux.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recherche.search import HybridSearcher, SearchResult
from src.ingestion.metadata import InventaireManager


@dataclass
class QuestionEval:
    """Question d'évaluation avec vérité terrain."""
    question_id: str
    question: str
    photo: str
    utilisateur: str
    elements_attendus: str  # Format: "doc.pdf:page;doc.pdf:page"
    type_question: str  # texte, image, ambigue, acces_refuse


@dataclass
class EvalMetrics:
    """Métriques pour une question."""
    recall_at_5: float = 0.0
    mrr_at_10: float = 0.0
    ndcg_at_5: float = 0.0
    found_in_top5: bool = False
    first_rank: Optional[int] = None


@dataclass
class EvalResult:
    """Résultat complet pour une question."""
    question: QuestionEval
    config: str  # "texte_seul" ou "texte_images"
    metrics: EvalMetrics
    retrieved: list[dict]  # Top 10 résultats
    duration_ms: float


def parse_questions(csv_path: Path) -> list[QuestionEval]:
    """Charge les questions depuis le CSV."""
    questions = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append(QuestionEval(
                question_id=row["question_id"],
                question=row["question"],
                photo=row["photo"],
                utilisateur=row["utilisateur"],
                elements_attendus=row["elements_attendus"],
                type_question=row["type_question"],
            ))
    return questions


def parse_expected(elements_str: str) -> set[tuple[str, int]]:
    """Parse les éléments attendus : 'doc.pdf:page;doc.pdf:page' -> set((doc, page))."""
    expected = set()
    if not elements_str or elements_str == "ACCES_REFUSE":
        return expected
    for part in elements_str.split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            doc, page = part.split(":", 1)
            try:
                expected.add((doc.strip(), int(page.strip())))
            except ValueError:
                pass
    return expected


def evaluate_retrieval(
    retrieved: list[SearchResult],
    expected: set[tuple[str, int]],
    k_recall: int = 5,
    k_mrr: int = 10,
    k_ndcg: int = 5,
) -> EvalMetrics:
    """Calcule Recall@k, MRR@k, nDCG@k."""
    if not expected:
        # Cas "accès refusé" : succès si aucun résultat retourné
        return EvalMetrics(
            recall_at_5=1.0 if len(retrieved) == 0 else 0.0,
            mrr_at_10=1.0 if len(retrieved) == 0 else 0.0,
            ndcg_at_5=1.0 if len(retrieved) == 0 else 0.0,
            found_in_top5=len(retrieved) == 0,
            first_rank=None if len(retrieved) == 0 else 1,
        )

    # Résultats pertinents dans le top-k
    retrieved_pages = [(r.pdf, r.page) for r in retrieved]

    # Recall@5
    top5_pages = set(retrieved_pages[:k_recall])
    hits_at_5 = len(top5_pages & expected)
    recall = hits_at_5 / len(expected)

    # MRR@10 : rang du premier résultat pertinent
    first_rank = None
    for rank, (pdf, page) in enumerate(retrieved_pages[:k_mrr], 1):
        if (pdf, page) in expected:
            first_rank = rank
            break
    mrr = 1.0 / first_rank if first_rank else 0.0

    # nDCG@5
    dcg = 0.0
    for rank, (pdf, page) in enumerate(retrieved_pages[:k_ndcg], 1):
        if (pdf, page) in expected:
            dcg += 1.0 / math.log2(rank + 1)

    # IDCG (ideal DCG)
    ideal_hits = min(len(expected), k_ndcg)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return EvalMetrics(
        recall_at_5=recall,
        mrr_at_10=mrr,
        ndcg_at_5=ndcg,
        found_in_top5=hits_at_5 > 0,
        first_rank=first_rank,
    )


def run_evaluation(
    questions: list[QuestionEval],
    searcher: HybridSearcher,
    config_name: str,
    result_type: str,
    limit: int = 10,
) -> list[EvalResult]:
    """Lance l'évaluation pour une configuration."""
    results = []

    for q in questions:
        # Déterminer le type de recherche
        if q.type_question == "image" and q.photo:
            search_type = "image"
        elif q.type_question == "acces_refuse":
            search_type = "all"
        else:
            search_type = result_type

        image_path = None
        if q.photo:
            # Chercher l'image dans data/samples ou corpus
            for base in [ROOT / "data" / "samples", ROOT / "maintidoc" / "corpus"]:
                p = base / q.photo
                if p.exists():
                    image_path = p
                    break

        start = time.perf_counter()
        try:
            retrieved, stats = searcher.search_hybrid(
                query=q.question,
                user_id=q.utilisateur,
                image_path=image_path,
                result_type=search_type,
                limit=limit,
            )
        except Exception as e:
            print(f"  ❌ Erreur {q.question_id}: {e}")
            retrieved, stats = [], type('obj', (object,), {'duration_ms': 0})()

        duration = (time.perf_counter() - start) * 1000

        # Calculer métriques
        expected = parse_expected(q.elements_attendus)
        metrics = evaluate_retrieval(retrieved, expected)

        # Préparer retrieved pour export
        retrieved_dict = []
        for i, r in enumerate(retrieved[:limit], 1):
            retrieved_dict.append({
                "rank": i,
                "reference": r.reference,
                "pdf": r.pdf,
                "page": r.page,
                "type": r.type,
                "document_id": r.document_id,
                "score": round(r.score, 6),
                "distance": round(r.distance, 6) if r.distance else None,
            })

        results.append(EvalResult(
            question=q,
            config=config_name,
            metrics=metrics,
            retrieved=retrieved_dict,
            duration_ms=duration,
        ))

        status = "✅" if metrics.found_in_top5 or (q.type_question == "acces_refuse" and len(retrieved) == 0) else "❌"
        print(f"  {status} {q.question_id} | Recall@5={metrics.recall_at_5:.2f} MRR@10={metrics.mrr_at_10:.2f} nDCG@5={metrics.ndcg_at_5:.2f} | {q.question[:50]}...")

    return results


def aggregate_metrics(results: list[EvalResult]) -> dict:
    """Agrège les métriques sur toutes les questions."""
    if not results:
        return {"recall_at_5": 0, "mrr_at_10": 0, "ndcg_at_5": 0, "count": 0}

    n = len(results)
    return {
        "recall_at_5": sum(r.metrics.recall_at_5 for r in results) / n,
        "mrr_at_10": sum(r.metrics.mrr_at_10 for r in results) / n,
        "ndcg_at_5": sum(r.metrics.ndcg_at_5 for r in results) / n,
        "count": n,
        "questions_with_hit": sum(1 for r in results if r.metrics.found_in_top5),
    }


def analyze_failures(results: list[EvalResult], top_n: int = 3) -> list[dict]:
    """Analyse les pires échecs (Recall@5 = 0)."""
    failures = [r for r in results if not r.metrics.found_in_top5 and r.question.type_question != "acces_refuse"]
    failures.sort(key=lambda r: (r.metrics.recall_at_5, r.metrics.mrr_at_10))

    analyses = []
    for r in failures[:top_n]:
        q = r.question
        retrieved_pages = [(item["pdf"], item["page"]) for item in r.retrieved[:5]]
        expected = parse_expected(q.elements_attendus)

        # Cause probable
        cause = "Inconnue"
        piste = "Vérifier l'indexation et les embeddings"

        if q.type_question == "ambigue":
            cause = "Question ambiguë - plusieurs documents pertinents"
            piste = "Améliorer la désambiguïsation ou accepter plusieurs réponses"
        elif not retrieved_pages:
            cause = "Aucun résultat retourné (ACL trop restrictif ou index vide)"
            piste = "Vérifier les groupes_acces dans l'inventaire et l'indexation"
        elif q.photo:
            cause = "Recherche par image échouée"
            piste = "Vérifier l'encodeur visuel et l'indexation des images"
        else:
            cause = "Passage pertinent non retrouvé dans le top-5"
            piste = "Essayer reranker, augmenter candidats, ou vérifier le chunking"

        analyses.append({
            "question_id": q.question_id,
            "question": q.question,
            "utilisateur": q.utilisateur,
            "type": q.type_question,
            "attendus": q.elements_attendus,
            "retrouves_top5": ";".join(f"{p}:{pg}" for p, pg in retrieved_pages),
            "recall_at_5": r.metrics.recall_at_5,
            "mrr_at_10": r.metrics.mrr_at_10,
            "cause_probable": cause,
            "piste_amelioration": piste,
        })

    return analyses


def save_results(results: list[EvalResult], output_csv: Path, output_json: Path):
    """Sauvegarde les résultats détaillés."""
    # CSV
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "question_id", "question", "utilisateur", "type_question",
            "config", "recall_at_5", "mrr_at_10", "ndcg_at_5",
            "found_in_top5", "first_rank", "duration_ms",
            "retrieved_top10", "attendus"
        ])
        for r in results:
            q = r.question
            writer.writerow([
                q.question_id, q.question, q.utilisateur, q.type_question,
                r.config,
                round(r.metrics.recall_at_5, 4),
                round(r.metrics.mrr_at_10, 4),
                round(r.metrics.ndcg_at_5, 4),
                r.metrics.found_in_top5,
                r.metrics.first_rank or "",
                round(r.duration_ms, 1),
                json.dumps(r.retrieved, ensure_ascii=False),
                q.elements_attendus,
            ])

    # JSON complet
    json_data = {
        "summary": aggregate_metrics(results),
        "results": [
            {
                "question_id": r.question.question_id,
                "question": r.question.question,
                "utilisateur": r.question.utilisateur,
                "type_question": r.question.type_question,
                "config": r.config,
                "metrics": asdict(r.metrics),
                "retrieved": r.retrieved,
                "duration_ms": r.duration_ms,
            }
            for r in results
        ],
    }
    output_json.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Évaluation recherche MAINTiDOC L2")
    parser.add_argument("--questions", type=Path, default=ROOT / "maintidoc" / "eval" / "questions_test.csv")
    parser.add_argument("--inventaire", type=Path, default=ROOT / "maintidoc" / "corpus" / "inventaire.csv")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--text-collection", default="maintidoc_text")
    parser.add_argument("--visual-collection", default="maintidoc_visual")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "maintidoc" / "eval" / "resultats_evaluation")
    args = parser.parse_args()

    # Charger questions
    questions = parse_questions(args.questions)
    print(f"📋 {len(questions)} questions chargées")

    # Initialiser searcher
    searcher = HybridSearcher(
        qdrant_url=args.qdrant_url,
        text_collection=args.text_collection,
        visual_collection=args.visual_collection,
    )
    searcher.set_inventaire(args.inventaire)

    all_results = []

    # Configuration 1: Texte seul
    print(f"\n{'='*60}")
    print(f"🔍 CONFIGURATION 1: Texte seul (BGE-M3 + BM25 + RRF)")
    print(f"{'='*60}")
    results_texte = run_evaluation(
        questions, searcher, "texte_seul", "texte", args.limit
    )
    all_results.extend(results_texte)

    # Configuration 2: Texte + Images
    print(f"\n{'='*60}")
    print(f"🔍 CONFIGURATION 2: Texte + Images (BGE-M3 + CLIP + BM25 + RRF)")
    print(f"{'='*60}")
    results_multimodal = run_evaluation(
        questions, searcher, "texte_images", "all", args.limit
    )
    all_results.extend(results_multimodal)

    # Agrégation par config
    print(f"\n{'='*60}")
    print(f"📊 RÉSUMÉ GLOBAL")
    print(f"{'='*60}")

    for config_name, config_results in [("Texte seul", results_texte), ("Texte + Images", results_multimodal)]:
        agg = aggregate_metrics(config_results)
        print(f"\n📈 {config_name}:")
        print(f"   Recall@5:  {agg['recall_at_5']:.4f}")
        print(f"   MRR@10:    {agg['mrr_at_10']:.4f}")
        print(f"   nDCG@5:    {agg['ndcg_at_5']:.4f}")
        print(f"   Questions avec hit: {agg['questions_with_hit']}/{agg['count']}")

    # Delta
    agg_texte = aggregate_metrics(results_texte)
    agg_multi = aggregate_metrics(results_multimodal)
    print(f"\n📊 DELTA (Multimodal - Texte):")
    print(f"   Recall@5:  {agg_multi['recall_at_5'] - agg_texte['recall_at_5']:+.4f}")
    print(f"   MRR@10:    {agg_multi['mrr_at_10'] - agg_texte['mrr_at_10']:+.4f}")
    print(f"   nDCG@5:    {agg_multi['ndcg_at_5'] - agg_texte['ndcg_at_5']:+.4f}")

    # Analyse des échecs
    print(f"\n{'='*60}")
    print(f"🔍 ANALYSE DES 3 PRINCIPAUX ÉCHECS")
    print(f"{'='*60}")

    all_failures = results_texte + results_multimodal
    failures_analysis = analyze_failures(all_failures, 3)

    for i, f in enumerate(failures_analysis, 1):
        print(f"\n  ÉCHEC #{i}: {f['question_id']} ({f['type']})")
        print(f"    Question: {f['question']}")
        print(f"    Utilisateur: {f['utilisateur']}")
        print(f"    Attendus: {f['attendus']}")
        print(f"    Retrouvés top5: {f['retrouves_top5'] or 'Aucun'}")
        print(f"    Recall@5: {f['recall_at_5']:.2f}, MRR@10: {f['mrr_at_10']:.2f}")
        print(f"    🔴 Cause probable: {f['cause_probable']}")
        print(f"    💡 Piste: {f['piste_amelioration']}")

    # Sauvegarde
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_results(all_results, args.output.with_suffix(".csv"), args.output.with_suffix(".json"))

    # Sauvegarder analyse échecs séparément
    failures_path = args.output.parent / "analyse_echecs.json"
    failures_path.write_text(json.dumps(failures_analysis, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✅ Résultats sauvés:")
    print(f"   📄 {args.output.with_suffix('.csv')}")
    print(f"   📄 {args.output.with_suffix('.json')}")
    print(f"   📄 {failures_path}")


if __name__ == "__main__":
    main()