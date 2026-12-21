"""Selection receipts for the shared APE ranking training recipes."""

from pathlib import Path

from ape_retrieval.benchmarks.ape_reference import read, require
from ape_retrieval.checkpoints import checkpoint_path
from ape_retrieval.encode import atomic_json
from ape_retrieval.propsearch import sha256

SETTINGS = Path("configs/ape-four-arm.json")


def validation_row(validation):
    a = validation["groups"]["support/single_support"]["models"]["ape"]
    b = validation["groups"]["support/multi_support"]["models"]["ape"]
    return {"composite": validation["primary"], "single_success_at_1": a["all_required_Success@1"],
            "multi_success_at_5": b["all_required_Success@5"], "single_success_at_8": a["all_required_Success@8"],
            "multi_success_at_8": b["all_required_Success@8"], "single_coverage": a["mapped_support_coverage"],
            "multi_coverage": b["mapped_support_coverage"], "single_queries": a["scored"], "multi_queries": b["scored"]}


def selected_arm(path):
    status = read(path / "status.json")
    require(status["state"] == "complete", f"Arm did not complete: {path}")
    checkpoint = Path(status["checkpoint_path"])
    require(checkpoint.parent.resolve() == path.resolve(), "Unexpected selected checkpoint path")
    earlier = max(status["epochs"], key=lambda row: row["validation"]["primary"])
    require(checkpoint.name == f"best-epoch-{earlier['epoch']:02d}"
            and status["best_score"] == earlier["validation"]["primary"], "Selection score differs")
    selection = {"checkpoint": str(checkpoint), "epoch": earlier["epoch"],
                 "sha256": sha256(checkpoint_path(checkpoint) / "model.safetensors"),
                 "config_sha256": sha256(path / "configuration.json"),
                 "status_sha256": sha256(path / "status.json"), "updates": status["steps"],
                 "metrics": validation_row(earlier["validation"]),
                 "ranking_attrition": status.get("ranking_attrition", {})}
    receipt = path / "selection.json"
    if receipt.exists():
        require(read(receipt) == selection, f"Completed arm evidence changed: {path}")
    else:
        atomic_json(receipt, selection)
    return selection


