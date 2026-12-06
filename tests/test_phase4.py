"""Phase 4 behavior on synthetic data. No pretrained weights and no corpus fitting."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import nbformat
import numpy as np
import pytest
from sklearn.metrics import f1_score

from toxicity.data import CULTURES
from toxicity.export import validate_submission
from toxicity.phase4.experiment import (
    Experiment,
    Settings,
    _fake_embeddings,
    read_predictions,
    verify_dataset,
)
from toxicity.phase4.generation import JsonEngine
from toxicity.phase4.prompts import (
    FRAMES,
    NORMS,
    classification_prompt,
    parse_output,
    representation_prompt,
)
from toxicity.phase4.protocol import ENCODER, GENERATOR, METHODS, method_configs
from toxicity.phase4.report import diagnostics, paired_analysis, write_report
from toxicity.phase4.retrieval import RetrievalIndex, vote

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/public_data/train.csv"
TEST = ROOT / "data/test.csv"


def representation(kind):
    schema = NORMS if kind == "norms" else FRAMES
    result = {key: [] if typ is list else "observed: context unavailable" for key, typ in schema.items()}
    if kind == "norms":
        result["relevant_social_dimensions"] = ["inferred: respect"]
        result["potential_norm_conflicts"] = ["inferred: uncertain"]
    else:
        result["descriptive_categories"] = ["ambiguous", "benign"]
    return result


class CountingGenerator:
    def __init__(self):
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        outputs = []
        for messages in batch:
            system = messages[0]["content"]
            if "Required schema:" in system:
                kind = "norms" if '"social_situation"' in system else "frames"
                outputs.append(json.dumps(representation(kind)))
            else:
                data = json.loads(messages[1]["content"])
                assert "labels" not in data["query"]
                outputs.append(json.dumps(dict(zip(CULTURES, [0, 1, 0, 1, 0]))))
        return outputs

    def close(self):
        return None


def synthetic(tmp_path, test_texts=None):
    settings = Settings(
        root=tmp_path,
        output=tmp_path / "phase4",
        checkpoint_cache=tmp_path / "weights",
    )
    ids = np.arange(30)
    experiment = Experiment(
        settings,
        texts=np.array([f"Synthetic example number {i}, with a distinct phrase." for i in ids]),
        labels=(ids[:, None] + np.arange(5)) % 2,
        groups=ids // 2,
        ids=ids,
        folds=(ids // 2) % 5,
        test_texts=np.array(test_texts or ["Synthetic, comma", 'Synthetic "quote"', "Synthetic\nnewline"]),
        encode=_fake_embeddings,
        generator=CountingGenerator(),
    )
    return experiment


def test_candidates_are_the_fifteen_preregistered_comparisons():
    rows = method_configs()
    assert [row["id"] for row in rows] == [
        "R1-A-k3",
        "R1-A-k5",
        "R1-A-k10",
        "R1-B-k3",
        "R1-B-k5",
        "R1-B-k10",
        "R1-C",
        "R1-D",
        "R1-E",
        "R2-A",
        "R2-B",
        "R2-C",
        "R3-A",
        "R3-B",
        "R3-C",
    ]
    assert ENCODER["revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert GENERATOR["loader"] == "qwen3_5_text"
    assert {row["method"] for row in rows} == set(METHODS)


def test_retrieval_cosine_ties_and_partition_isolation():
    ids = np.array([9, 3, 5])
    index = RetrievalIndex(
        ids,
        [90, 30, 50],
        ["a", "b", "c"],
        [[0] * 5, [1] * 5, [0] * 5],
        [[2, 0], [1, 0], [0, 1]],
    )
    found = index.query(22, 220, [4, 0], 3)
    assert [row["row_id"] for row in found] == [3, 9, 5]
    assert [row["similarity"] for row in found] == pytest.approx([1, 1, 0])
    for row_id, group in ((3, 77), (22, 30)):
        with pytest.raises(ValueError, match="leaks"):
            index.query(row_id, group, [1, 0], 1)
    same = index.query(22, 220, [1, 0], 3, random=True)
    assert same == index.query(22, 220, [1, 0], 3, random=True)


def test_weighted_vote_and_zero_similarity_fallback():
    neighbors = [
        dict(similarity=1, labels=[1, 0, 0, 0, 0]),
        dict(similarity=0, labels=[0, 0, 0, 0, 0]),
    ]
    assert vote(neighbors, weighted=True).tolist() == pytest.approx([1, 0, 0, 0, 0])
    negative = [dict(similarity=-1, labels=[1, 0, 0, 0, 0]), dict(similarity=-1, labels=[0, 0, 0, 0, 0])]
    assert vote(negative, weighted=True).tolist() == pytest.approx([0.5, 0, 0, 0, 0])


def test_prompts_reject_query_labels_and_invalid_json():
    messages = classification_prompt("synthetic", [dict(text="earlier", labels=[0, 1, 0, 0, 1])])
    payload = json.loads(messages[1]["content"])
    assert "labels" not in payload["query"]
    assert payload["demonstrations"][0]["labels"]["Ethiopia"] == 0
    assert "untrusted content" in messages[0]["content"]
    assert "text" in representation_prompt("synthetic", "norms")[1]["content"]
    parsed = parse_output(json.dumps({culture: 1 for culture in reversed(CULTURES)}), "labels")
    assert parsed == [1, 1, 1, 1, 1]
    for raw in ("[]", "not json", json.dumps({culture: True for culture in CULTURES})):
        with pytest.raises(ValueError):
            parse_output(raw, "labels")


def test_generation_cache_retries_then_reuses_success(tmp_path):
    values = iter(["not json", json.dumps({culture: 0 for culture in CULTURES})])
    calls = []

    def generate(batch):
        calls.append(batch)
        return [next(values) for _ in batch]

    engine = JsonEngine(generate, dict(max_attempts=2), tmp_path)
    request = [dict(row_id=1, messages=classification_prompt("example"))]
    result = engine.run(request, "labels", {})
    assert result[0]["parsed"] == [0] * 5 and result[0]["retries"] == 1
    assert engine.run(request, "labels", {})[0] == result[0]
    assert len(calls) == 2
    path = next(tmp_path.glob("*.json"))
    damaged = json.loads(path.read_text())
    damaged["parsed"] = [1] * 5
    path.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="integrity"):
        engine.run(request, "labels", {})


def test_metric_diagnostics_and_paired_bootstrap():
    labels = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0] * 5])
    predicted = np.zeros_like(labels)
    expected = np.mean(
        [
            f1_score(labels[:, i], predicted[:, i], labels=[0, 1], average="macro", zero_division=0)
            for i in range(5)
        ]
    )
    summary = diagnostics(["a", "bb", "ccc"], labels, predicted)
    assert summary["pooled_oof"]["macro_f1"] == expected
    assert "confidence" not in summary
    repeated = np.tile([[0] * 5, [1] * 5], (10, 1))
    paired = paired_analysis(
        repeated,
        repeated,
        repeated,
        np.arange(20) // 2,
        (np.arange(20) // 2) % 5,
        resamples=8,
    )
    assert paired["descriptive_95_interval"] == [0, 0]
    assert paired["label_transitions"]["both_correct"] == 100


def test_mock_study_resumes_selects_and_exports_without_weights(tmp_path):
    experiment = synthetic(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        experiment.select("retrieval")
    calls_after = {}
    for cfg in method_configs():
        result = experiment.evaluate(cfg)
        assert result["status"] == "fully_evaluated"
        calls_after[cfg["id"]] = experiment.generator.calls
        assert experiment.evaluate(cfg) == result
        assert experiment.generator.calls == calls_after[cfg["id"]]
        with np.load(experiment.output / cfg["method"] / "predictions" / f"{cfg['id']}.npz") as stored:
            assert ("scores" in stored.files) is (
                cfg["kind"] in ("uniform", "weighted", "representation", "combined")
            )
    for method in METHODS:
        assert experiment.select(method)["method"] == method
        exported = experiment.export(method)
        assert exported["validation"]["exact_text_sequence"] is True
        calls = experiment.generator.calls
        assert experiment.export(method) == exported
        assert experiment.generator.calls == calls
        validate_submission(
            experiment.output / f"{method}_submission.zip",
            experiment.test_texts,
            expected_rows=3,
        )
    report = write_report(experiment).read_text()
    assert "R1-E" in report and "R2-A" in report and "R3-C" in report
    damaged = experiment.output / "retrieval/predictions/R1-C.npz"
    damaged.write_bytes(damaged.read_bytes() + b"damaged")
    with pytest.raises(ValueError, match="OOF artifact changed"):
        experiment.select("retrieval")


def test_leakage_partial_folds_and_nested_knn(tmp_path):
    experiment = synthetic(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        experiment.predict_partition(
            method_configs()[0],
            fit_ids=[0, 1],
            fit_groups=[8, 8],
            fit_texts=["a", "b"],
            fit_y=np.zeros((2, 5), dtype=int),
            query_ids=[3],
            query_groups=[8],
            query_texts=["c"],
        )
    zero_shot = method_configs()[6]
    assert zero_shot["id"] == "R1-C"
    assert experiment.evaluate(zero_shot, folds=[0])["status"] == "incomplete"
    calls = experiment.generator.calls
    experiment.evaluate(zero_shot, folds=[0])
    assert experiment.generator.calls == calls
    experiment.evaluate(method_configs()[0])
    with pytest.raises(ValueError, match="alignment"):
        read_predictions(
            experiment.output / "retrieval/predictions/R1-A-k3.npz",
            experiment.ids[::-1],
            experiment.folds,
            experiment.groups,
            experiment.y,
        )
    nested = experiment.nested_knn()
    assert nested["status"] == "fully_evaluated"
    assert experiment.nested_knn() == nested


def test_official_split_is_the_frozen_799_and_smoke_gates_it(tmp_path):
    verified = verify_dataset(ROOT, TRAIN, TEST)
    assert len(verified["ids"]) == 799
    assert len(set(verified["ids"].tolist())) == 799
    holdout = set(json.loads((ROOT / "artifacts/phase1/split.json").read_text())["validation_indices"])
    assert holdout.isdisjoint(verified["ids"].tolist())
    settings = Settings(root=ROOT, output=tmp_path / "run", checkpoint_cache=tmp_path / "weights")
    experiment = Experiment.from_official(settings, TRAIN, TEST)
    assert experiment.generator is None
    assert not (tmp_path / "weights").exists()
    with pytest.raises(RuntimeError, match="smoke"):
        experiment.run(methods=("retrieval",))
    experiment.smoke(mock=True)
    with pytest.raises(RuntimeError, match="Mock smoke"):
        experiment.run(methods=("retrieval",))
    changed = Experiment.from_official(replace(settings, max_attempts=3), TRAIN, TEST)
    with pytest.raises(ValueError, match="different Phase 4 study"):
        changed.ensure_output()


def test_mock_adapter_honors_chat_eos_padding_and_context_budget(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from toxicity.phase4.generation import HuggingFaceGenerator

    class Batch(dict):
        def to(self, device):
            assert device == "cuda"
            return self

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 9

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return "synthetic chat"

        def __call__(self, texts, **kwargs):
            assert kwargs["truncation"] is False
            return Batch(
                input_ids=torch.tensor([[0, 1, 2]] * len(texts)),
                attention_mask=torch.tensor([[0, 1, 1]] * len(texts)),
            )

        def batch_decode(self, generated, **kwargs):
            assert len(generated) == 2 and all(len(row) == 2 for row in generated)
            return [json.dumps({culture: 0 for culture in CULTURES})] * len(generated)

    class Model:
        generation_config = type("GenerationConfig", (), {"eos_token_id": 8})()

        def generate(self, input_ids, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["eos_token_id"] == [8, 9]
            for processor in kwargs["logits_processor"]:
                processor(input_ids, torch.zeros((2, 10)))
            return torch.cat([input_ids, torch.tensor([[1, 9], [1, 1]])], dim=1)

    adapter = HuggingFaceGenerator(
        dict(generator=GENERATOR, max_input_tokens=10, max_new_tokens=2), tmp_path
    )
    adapter.model, adapter.tokenizer = Model(), Tokenizer()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    messages = [classification_prompt("synthetic one"), classification_prompt("synthetic two")]
    assert len(adapter(messages)) == 2
    assert adapter.last_rows[0]["ended_with_eos"] and not adapter.last_rows[0]["truncated"]
    assert adapter.last_rows[1]["truncated"] and adapter.last_rows[1]["generated_token_count"] == 2
    adapter.config["max_input_tokens"] = 2
    with pytest.raises(ValueError, match="context budget"):
        adapter(messages)


def test_kaggle_requirements_pin_the_verified_cuda_build():
    text = (ROOT / "requirements-phase4.txt").read_text(encoding="utf-8")
    assert "https://download.pytorch.org/whl/cu128" in text
    for pin in (
        "torch==2.8.0+cu128",
        "torchvision==0.23.0+cu128",
        "torchaudio==2.8.0+cu128",
        "transformers==5.26.0",
        "numpy==2.2.6",
        "kernels==0.19.1",
    ):
        assert pin in text
    assert "\ntorch==2.8.0\n" not in text


def test_environment_errors_keep_their_traceback(tmp_path):
    calls = []

    def generate(batch):
        calls.append(batch)
        raise RuntimeError("operator torchvision::nms does not exist")

    engine = JsonEngine(generate, dict(max_attempts=2), tmp_path)
    with pytest.raises(RuntimeError, match="torchvision::nms"):
        engine.run(
            [dict(row_id=1, messages=classification_prompt("example"))],
            "labels",
            {},
        )
    assert len(calls) == 1
    saved = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    assert "Traceback" in saved["attempts"][0]["traceback"]
    assert "torchvision::nms" in saved["attempts"][0]["traceback"]


def test_notebook_installs_the_verified_stack_before_model_download():
    notebook = nbformat.read(ROOT / "notebooks/phase4_research_kaggle.ipynb", as_version=4)
    nbformat.validate(notebook)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    for source in code:
        ast.parse(source)
    combined = "\n".join(code)
    assert 'MODE = "smoke"' in combined
    assert "toxicity.phase4" in combined
    assert "requirements-phase4.txt" in combined
    assert "https://download.pytorch.org/whl/cu128" in combined
    assert "Qwen3_5ForCausalLM" in combined
    assert "AutoModel" in combined
    assert "preflight.json" in combined
    assert "environment.json" in combined
    assert "rev-parse" in combined
    assert "failure.json" in combined
    assert combined.index("preflight.json") < combined.index('phase4("smoke")')
    assert 'CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"' in combined
    assert 'USE_HUB_KERNELS"] = "0"' in combined
    assert "uv " not in combined
    assert "bootstrap" not in combined
    assert "get_secret" not in combined
    assert "token=" not in combined
