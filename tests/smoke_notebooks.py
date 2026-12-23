"""Static and CPU-forward smoke checks for the three notebooks; never trains."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def compile_cells(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            compile("".join(cell.get("source", [])), f"{path.name}:cell-{index}", "exec")


def model_forward(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {"__name__": "notebook_smoke_test"}
    previous_cwd = Path.cwd()
    os.chdir(ROOT / "notebooks")
    try:
        for index in (1, 2, 3):
            exec(compile("".join(notebook["cells"][index]["source"]), f"{path.name}:cell-{index}", "exec"), namespace)
    finally:
        os.chdir(previous_cwd)

    feature_columns = namespace["FEATURE_COLS"]
    ordinal_indices = namespace["ORD_IDX"]
    ordinal_dims = namespace["ORD_DIMS"]
    ordinal_embeddings = namespace["ORD_EMB"]
    backbone = dict(namespace["BACKBONE"])
    backbone.pop("lambda_sparse", None)
    model_class = namespace["SharedAttnMoE_PLE"]
    model = model_class(
        input_dim=len(feature_columns),
        cat_idxs=ordinal_indices,
        cat_dims=ordinal_dims,
        cat_emb_dim=ordinal_embeddings,
        num_subgroups=3,
        shared_in_gate=False,
        detach_trunk_heads=True,
        head_combine="add",
        **backbone,
    ).to("cpu")
    model.eval()
    synthetic = np.zeros((4, len(feature_columns)), dtype=np.float32)
    for column_index, cardinality in zip(ordinal_indices, ordinal_dims):
        synthetic[:, column_index] = np.arange(4) % cardinality
    with torch.no_grad():
        logits, gate_logits, gates, mask_loss = model(torch.tensor(synthetic))
    assert logits.shape == (4, 2)
    assert gate_logits.shape == (4, 3)
    assert gates.shape == (4, 3)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(gates).all()
    assert torch.isfinite(torch.as_tensor(mask_loss)).all()
    assert torch.allclose(gates.sum(dim=1), torch.ones(4), atol=1e-5)


def main() -> None:
    if len(NOTEBOOKS) != 3:
        raise AssertionError(f"expected three notebooks, found {len(NOTEBOOKS)}")
    for notebook in NOTEBOOKS:
        compile_cells(notebook)
        model_forward(notebook)
        print(f"PASS {notebook.name}")
    print("All notebook smoke checks passed; no training cells were executed.")


if __name__ == "__main__":
    main()
