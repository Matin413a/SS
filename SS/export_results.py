"""Export the cached experiment results to human-readable JSON files in results/."""
import json
from common import *

imp, fin, abl, noaug = load_cache("improve"), load_cache("final"), load_cache("ablation"), load_cache("final_noaug")
best = load_cache("classic")
json.dump({"classic_tuning_val_ndcg10": best["tune"], "classic_best": {k: str(v) for k, v in best["best"].items()},
           "hybrid_best_weights(item,content,user)": load_cache("hybrid")["best"],
           "twotower_grid": [{"cfg": r["cfg"], "val_ndcg10": r["val_ndcg"], "best_epoch": r["best_epoch"]} for r in (load_cache(f"tt{i}") for i in range(5))],
           "ensemble_weight_grid": imp["ens_grid"], "ensemble_best_weight_twotower": imp["ens_w"]},
          open(f"{OUT}/tuning_summary.json", "w"), indent=1)
json.dump({"test_results": imp["results"], "twotower_dropout_only_variant": noaug["results"]["Two-Tower"], "ablations": abl,
           "mmr_sweep": {str(k): v for k, v in imp["mmr"].items()}, "score_all_users_seconds": fin["timing"],
           "twotower_training_history": fin["tt_history"]}, open(f"{OUT}/metrics_main.json", "w"), indent=1)
