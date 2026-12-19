#!/usr/bin/env python3
"""Offline evaluation: recall@k, MRR, citation support on the sample QA set.
Usage: python evaluate.py [--top-k 4]"""
import argparse, json
from app.store import DocumentStore, default_sample_dir, load_qa

def main():
    p = argparse.ArgumentParser(); p.add_argument("--top-k", type=int, default=4)
    args = p.parse_args()
    store = DocumentStore()
    n = store.seed_sample_corpus(default_sample_dir())
    result = store.evaluate(load_qa(default_sample_dir() / "qa_eval.json"), top_k=args.top_k)
    print(f"seeded {n} documents, {len(store.chunks)} chunks")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))
    for d in result["details"]:
        print(f"  rank={d['rank_of_expected']} expected={d['expected_title']!r} q={d['question']}")

if __name__ == "__main__":
    main()
