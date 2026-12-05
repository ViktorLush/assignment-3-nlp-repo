"""Leakage, pooling, probability and real tiny-model gradient contracts."""

import numpy as np
import pytest
from scipy import sparse

from toxicity.phase3_core import check_probabilities, feature_matrices


def test_probability_contract():
    p = np.full((3, 5), 0.5)
    assert check_probabilities(p, 3) is p
    for bad in [
        p[:, :4],
        np.full((3, 5), np.nan),
        np.full((3, 5), 1.01),
        np.full((3, 5), -0.01),
    ]:
        with pytest.raises(ValueError):
            check_probabilities(bad, 3)


def test_fold_local_hybrid_and_block_norms():
    # The validation-only token cannot create a fitted lexical feature.
    fit = [
        "shared apple fruit",
        "shared apple fruit",
        "shared pear fruit",
        "shared pear fruit",
    ]
    val = ["unique_validation_only_token"]
    ef = np.tile([1.0, 0.0], (4, 1))
    ev = np.array([[0.0, 1.0]])
    xf, xv = feature_matrices("hybrid", fit, val, ef, ev, 2.0)
    assert sparse.issparse(xf) and sparse.issparse(xv)
    assert np.allclose(np.asarray(xf[:, :-2].multiply(xf[:, :-2]).sum(1)).ravel(), 1.0)
    assert np.allclose(xf[:, -2:].toarray(), 2 * ef)
    assert np.allclose(xv[:, -2:].toarray(), 2 * ev)
    # New words may have known character n-grams, so test full vocabulary width
    # against a fit-only reference rather than assuming zero char overlap.
    xref, _ = feature_matrices("hybrid", fit, fit, ef, ef, 2.0)
    assert xf.shape[1] == xref.shape[1]
    assert np.allclose(xf.toarray(), xref.toarray())


def test_last_nonpadding_pool_both_sides():
    torch = pytest.importorskip("torch")
    from toxicity.phase3_encoders import last_token_pool

    hidden = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
    left = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    right = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    assert torch.equal(last_token_pool(hidden, left), hidden[:, -1])
    assert torch.equal(
        last_token_pool(hidden, right), torch.stack([hidden[0, 1], hidden[1, 2]])
    )


def test_culture_expansion_and_reconstruction():
    pytest.importorskip("torch")
    from toxicity.data import CULTURES
    from toxicity.phase3_neural import expand_views

    y = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]])
    first, second, targets = expand_views(["first", "second"], y, True)
    assert first[:5] == [f"Culture: {c}" for c in CULTURES]
    assert second == ["first"] * 5 + ["second"] * 5
    assert targets.dtype == np.float32
    assert np.array_equal(targets.reshape(-1, 5), y)


@pytest.mark.parametrize("adaptation", ["frozen", "last2", "full"])
def test_real_deberta_loss_gradients_and_layer_freezing(adaptation):
    torch = pytest.importorskip("torch")
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    from toxicity.phase3_neural import freeze_layers

    cfg = DebertaV2Config(
        vocab_size=31,
        hidden_size=12,
        num_hidden_layers=3,
        num_attention_heads=3,
        intermediate_size=24,
        num_labels=5,
        problem_type="multi_label_classification",
        relative_attention=False,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = DebertaV2ForSequenceClassification(cfg)
    names = freeze_layers(model, adaptation)
    inputs = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    labels = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0, 1.0]])
    out = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels)
    assert out.logits.shape == (2, 5)
    assert torch.allclose(
        out.loss,
        torch.nn.functional.binary_cross_entropy_with_logits(out.logits, labels),
    )
    out.loss.backward()
    assert model.classifier.weight.grad is not None
    if adaptation == "frozen":
        assert not any(n.startswith("deberta.") for n in names)
    if adaptation == "last2":
        assert any(n.startswith("deberta.encoder.layer.1.") for n in names)
        assert any(n.startswith("deberta.encoder.layer.2.") for n in names)
        assert not any(n.startswith("deberta.encoder.layer.0.") for n in names)
        assert not any(n.startswith("deberta.embeddings.") for n in names)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)


def test_single_global_maximum_and_export_gate():
    from toxicity.phase3_final import export_eligible, select_global

    def row(identifier, score, kind="semantic", seed=42):
        return {
            "config_id": identifier,
            "mean_cv_f1": score,
            "config": {"kind": kind, "seed": seed},
        }

    original = row("lexical-wc-original-C1-a1", 0.65, "lexical")
    assert select_global([original, row("strong", 0.651)])["config_id"] == "strong"
    assert (
        select_global([row("strong", 0.65), original])["config_id"]
        == original["config_id"]
    )
    assert (
        select_global([original, row("lucky-seed", 0.9, seed=123)])["config_id"]
        == original["config_id"]
    )
    assert export_eligible(0.01, [0.01, 0.02, 0.01, 0.01, -0.001], [0.001, 0.02])
    assert not export_eligible(0.004, [0.01] * 5, [0.001, 0.02])
    assert not export_eligible(0.01, [0.01, 0.01, 0.01, -0.01, -0.01], [0.001, 0.02])
    assert not export_eligible(0.01, [0.01] * 5, [-0.001, 0.02])


def test_epoch_checkpoint_resume_and_wrong_configuration(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    import toxicity.phase3_neural as neural

    tiny = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, unk_token="[UNK]")
    )
    tiny.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tiny, pad_token="[PAD]", unk_token="[UNK]"
    )

    def load(study, adaptation, conditioned, seed):
        torch.manual_seed(seed)
        model = DebertaV2ForSequenceClassification(
            DebertaV2Config(
                vocab_size=4,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                num_labels=5,
                problem_type="multi_label_classification",
                relative_attention=False,
            )
        )
        neural.freeze_layers(model, adaptation)
        return tokenizer, model, {"device": "cpu"}

    monkeypatch.setattr(neural, "load_model", load)
    monkeypatch.setattr(neural, "device", lambda: "cpu")
    spec = {
        "max_length": 128,
        "effective_batch_size": 2,
        "micro_batch_size": 1,
        "encoder_lr": 2e-5,
        "head_lr": 1e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "gradient_clip_norm": 1.0,
    }
    study = SimpleNamespace(
        output=tmp_path,
        manifest={"neural": spec},
        manifest_hash="fixed",
        all_texts=np.array(["hello world", "world hello"]),
        all_y=np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]]),
    )
    args = (study, "tiny", "fit", np.array([0, 1]), "full", False, 42, 1)
    _, a, meta, path = neural.train_fit(*args)
    _, b, resumed, _ = neural.train_fit(*args)
    assert len(resumed["curves"]) == 1
    assert all(
        torch.equal(value, b.state_dict()[key]) for key, value in a.state_dict().items()
    )
    with pytest.raises(ValueError, match="resume configuration mismatch"):
        neural.train_fit(study, "tiny", "fit", np.array([0, 1]), "full", False, 42, 2)
