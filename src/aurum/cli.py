"""CLI única: uv run aurum <comando> [--config config/final.yaml]."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import OUTPUT_DIR, load_config
from .store import CollectionNotReadyError, ProviderUnavailableError, QdrantStore


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aurum", description="Aurum Market sobre Qdrant")
    parser.add_argument("--config", default=None, help="YAML de configuración (por defecto AURUM_CONFIG)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Checksums y recuentos del manifest")
    p = sub.add_parser("ingest", help="Ingesta idempotente por lotes")
    p.add_argument("--rebuild", action="store_true", help="Borra y reconstruye (requiere AURUM_ALLOW_CLEANUP=true)")
    sub.add_parser("status", help="Estado de la colección")
    sub.add_parser("reingest-check", help="Prueba de reingesta en una colección aparte (aurum_exp_reingesta)")
    p = sub.add_parser("search", help="Búsqueda semántica")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--brand", default=None)
    p.add_argument("--exact", action="store_true")
    p = sub.add_parser("experiment", help="Ejecuta un experimento de desarrollo")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--no-latency", action="store_true")
    sub.add_parser("summary", help="Tabla comparativa de experimentos")
    sub.add_parser("fidelity", help="Barrido HNSW frente a oráculo exacto")
    sub.add_parser("eval", help="Métricas de desarrollo + resultados_busqueda.csv + filtros")
    sub.add_parser("events", help="Aplica eventos_catalogo.csv")
    sub.add_parser("dups", help="Detección de duplicados (dev + eval)")
    sub.add_parser("errors", help="Atribución de errores (requiere eval, events y fidelity)")
    p = sub.add_parser("cleanup", help="Borra colecciones aurum_* (requiere AURUM_ALLOW_CLEANUP=true)")
    p.add_argument("--only-experiments", action="store_true")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        if args.command == "validate":
            from .data import verify_manifest
            _print(verify_manifest())
            return 0
        config = load_config(args.config)
        if args.command == "ingest":
            from .pipeline import ingest
            report = ingest(config, rebuild=args.rebuild)
            (OUTPUT_DIR / "ingesta_informe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str))
            _print(report)
        elif args.command == "reingest-check":
            from .pipeline import reingest_check
            report = reingest_check(config)
            (OUTPUT_DIR / "reingesta_informe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            _print({k: v for k, v in report.items() if k != "passes"}
                   | {"passes": [{k: p[k] for k in ("pass", "batch_size", "count_before", "count_after")}
                                 for p in report["passes"]]})
            if not report["idempotent"]:
                return 1
        elif args.command == "status":
            _print(QdrantStore(config.collection).status())
        elif args.command == "search":
            from .search import DenseSearcher
            searcher = DenseSearcher(config)
            hits = searcher.search(args.query, args.top_k, brand=args.brand, exact=args.exact)
            _print({"timing": searcher.last_timing, "results": [h.as_dict() for h in hits]})
        elif args.command == "experiment":
            from .evaluation import run_experiment
            m = run_experiment(config, rebuild=args.rebuild, latency=not args.no_latency)
            _print({k: v for k, v in m.items() if k not in ("per_query",)})
        elif args.command == "summary":
            from .evaluation import summarize_experiments
            _print(summarize_experiments())
        elif args.command == "fidelity":
            from .evaluation import fidelity_sweep
            _print(fidelity_sweep(config)["rows"])
        elif args.command == "eval":
            from .evaluation import final_evaluation
            m = final_evaluation(config)
            _print({k: m[k] for k in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "latency_p50_ms",
                                      "latency_p95_ms", "ann_overlap_at_10_vs_exact",
                                      "filtered_queries_all_brand_ok")})
        elif args.command == "events":
            from .events import apply_events_with_report
            _print(apply_events_with_report(config))
        elif args.command == "dups":
            from .dedup import run_dedup
            _print(run_dedup(config))
        elif args.command == "errors":
            from .analysis import error_attribution
            report = error_attribution(config)
            _print([{k: c[k] for k in ("layer", "query_text", "skipped") if k in c} for c in report["cases"]])
        elif args.command == "cleanup":
            from .config import cleanup_allowed
            if not cleanup_allowed():
                print("Limpieza desactivada. Exporta AURUM_ALLOW_CLEANUP=true para permitirla.", file=sys.stderr)
                return 2
            client = QdrantStore(config.collection).client
            names = [c.name for c in client.get_collections().collections if c.name.startswith("aurum_")]
            if args.only_experiments:
                names = [n for n in names if n.startswith("aurum_exp_")]
            for name in names:
                QdrantStore(name).drop()
            _print({"deleted": names})
    except ProviderUnavailableError as exc:
        print(f"ERROR proveedor: {exc}", file=sys.stderr)
        return 3
    except CollectionNotReadyError as exc:
        print(f"ERROR colección: {exc}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
