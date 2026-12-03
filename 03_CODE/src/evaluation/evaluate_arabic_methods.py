import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = SRC_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from retrieval.arabic_hybrid import ArabicHybridRetriever, clean_arabic_query  # noqa: E402

BENCHMARK_PATH = SRC_DIR / "evaluation" / "qa_benchmark_51.json"
OUTPUT_PATH = ROOT_DIR / "05_DATASETS" / "arabic_retrieval_comparison.json"


def compute_metrics(ranked_refs: list[str], relevant: set[str], k: int) -> dict:
    top_k = ranked_refs[:k]
    hits = sum(1 for r in top_k if r in relevant)
    hit_at_k = 1.0 if hits > 0 else 0.0
    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    mrr = 0.0
    for rank, r in enumerate(top_k, start=1):
        if r in relevant:
            mrr = 1.0 / rank
            break
    return {
        "hit": hit_at_k,
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "hits": hits,
        "top_refs": top_k,
    }


def main():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    arabic_questions = [
        q for q in benchmark["questions"]
        if q["language"] == "arabic" and q["refuse"] is None
    ]

    retriever = ArabicHybridRetriever()
    all_refs = [f"{v['surah_id']}:{v['ayah_id']}" for v in retriever.dataset]

    methods = {
        "dense_raw": [],
        "sparse_normalized": [],
        "bm25_light_stem": [],
        "hybrid_3way_rrf": [],
    }

    for item in arabic_questions:
        q = item["question"]
        relevant = set(item["relevant_verses"])

        # 1. Raw dense (baseline that originally failed in the project)
        raw_dense_vec = retriever.model.encode(
            [q], batch_size=1, max_length=512, return_dense=True, return_sparse=False
        )["dense_vecs"][0]
        raw_dense_vec = raw_dense_vec / (np.linalg.norm(raw_dense_vec) + 1e-12)
        d_scores = retriever.dense_embeddings @ raw_dense_vec
        d_rank = [all_refs[i] for i in np.argsort(d_scores)[::-1][:10]]

        # 2. Normalized sparse (with cleaned Arabic query)
        cq = clean_arabic_query(q)
        sp_out = retriever.model.encode(
            [cq], batch_size=1, max_length=512, return_dense=False, return_sparse=True
        )["lexical_weights"][0]
        from scipy.sparse import csr_matrix
        q_idx, q_val = [], []
        for tid, w in sp_out.items():
            ti = int(tid)
            if 0 <= ti < retriever.vocab_size:
                q_idx.append(ti)
                q_val.append(float(w))
        if q_idx:
            q_vec = csr_matrix(
                (np.array(q_val, dtype=np.float32), (np.array(q_idx, dtype=np.int32), np.zeros(len(q_idx), dtype=np.int32))),
                shape=(retriever.vocab_size, 1),
            )
            sp_scores = (retriever.sparse_matrix @ q_vec).toarray().ravel()
        else:
            sp_scores = np.zeros(retriever.num_docs, dtype=np.float32)
        sp_pos = np.flatnonzero(sp_scores > 0)
        sp_rank = [all_refs[i] for i in sp_pos[np.argsort(sp_scores[sp_pos])[::-1]][:10]]

        # 3. Light-stemmed Arabic BM25
        bm_scores = retriever._bm25_scores(q)
        bm_pos = np.flatnonzero(bm_scores > 0)
        bm_rank = [all_refs[i] for i in bm_pos[np.argsort(bm_scores[bm_pos])[::-1]][:10]]

        # 4. 3-Way Hybrid RRF (Dense + Sparse + BM25)
        hyb_res = retriever.retrieve(q, top_k=10)
        hyb_rank = [v["ref"] for v in hyb_res]

        for name, ranking in [
            ("dense_raw", d_rank),
            ("sparse_normalized", sp_rank),
            ("bm25_light_stem", bm_rank),
            ("hybrid_3way_rrf", hyb_rank),
        ]:
            m5 = compute_metrics(ranking, relevant, 5)
            m10 = compute_metrics(ranking, relevant, 10)
            methods[name].append({
                "id": item["id"],
                "topic": item["topic"],
                "at_5": m5,
                "at_10": m10,
            })

    summary = {}
    print("\n" + "=" * 78)
    print(f"ARABIC RETRIEVAL ABLATION ({len(arabic_questions)} Answerable Questions)")
    print("=" * 78)
    for name, rows in methods.items():
        s5 = {m: round(float(np.mean([r["at_5"][m] for r in rows])), 4) for m in ("hit", "precision", "recall", "mrr")}
        s10 = {m: round(float(np.mean([r["at_10"][m] for r in rows])), 4) for m in ("hit", "precision", "recall", "mrr")}
        summary[name] = {"at_5": s5, "at_10": s10}
        print(
            f"{name:<20} | Hit@5={s5['hit']:.2f} P@5={s5['precision']:.3f} R@5={s5['recall']:.3f} MRR@5={s5['mrr']:.3f} "
            f"| Hit@10={s10['hit']:.2f} MRR@10={s10['mrr']:.3f}"
        )

    payload = {"question_count": len(arabic_questions), "summary": summary, "details": methods}
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nSaved comparison to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
