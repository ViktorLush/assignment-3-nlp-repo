"""Qwen3.5 regressions: random tiny weights and synthetic text only, no downloads."""

import json

import numpy as np
import pytest

from toxicity.data import CULTURES
from toxicity.phase4.generation import (
    FiniteLogitsProcessor,
    JsonEngine,
    generation_diagnostics,
    generation_spec,
    model_class,
    stop_token_ids,
)
from toxicity.phase4.prompts import classification_prompt
from toxicity.phase4.protocol import GENERATOR


def tiny_config():
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=128,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            mrope_section=[2, 3, 3],
            mrope_interleaved=True,
        ),
        pad_token_id=0,
        eos_token_id=31,
        tie_word_embeddings=True,
    )


def test_random_tiny_qwen35_fp16_logits_and_cached_decode_on_cpu():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3_5ForCausalLM

    torch.manual_seed(42)
    model = Qwen3_5ForCausalLM(tiny_config()).to(dtype=torch.float16).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    checker = FiniteLogitsProcessor()
    with torch.inference_mode():
        output = model(ids, attention_mask=torch.ones_like(ids), use_cache=True)
        assert (
            output.logits.dtype == torch.float16 and torch.isfinite(output.logits).all()
        )
        generated = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=0,
            logits_processor=[checker],
        )
    assert 4 < generated.shape[1] <= 6 and checker.checks > 0
    assert all(p.dtype == torch.float16 for p in model.parameters())
    # This proves the tiny CPU FP16 path only, never full weights or T4 execution.


def test_full_checkpoint_loads_text_weights_without_vision_or_reinitialization(
    tmp_path,
):
    torch = pytest.importorskip("torch")
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    cfg = Qwen3_5Config(
        text_config=tiny_config().to_dict(),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
    )
    full = Qwen3_5ForConditionalGeneration(cfg).eval()
    full.save_pretrained(tmp_path)
    loaded, info = model_class("qwen3_5_text").from_pretrained(
        tmp_path,
        local_files_only=True,
        dtype=torch.float16,
        output_loading_info=True,
        use_kernels=False,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    torch.testing.assert_close(
        loaded.model.embed_tokens.weight,
        full.model.language_model.embed_tokens.weight.to(torch.float16),
        rtol=0,
        atol=0,
    )
    assert not any("visual" in name for name, _ in loaded.named_parameters())


def test_real_tiny_generation_stops_at_chat_eos_distinct_from_base_eos():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3_5ForCausalLM

    model = Qwen3_5ForCausalLM(tiny_config()).to(dtype=torch.float16).eval()
    tokenizer = type("Tokenizer", (), {"eos_token_id": 30})()
    eos = stop_token_ids(model, tokenizer)
    assert eos == [30, 31]

    def force_chat_eos(input_ids, scores):
        scores.fill_(-float("inf"))
        scores[:, 30] = 0
        return scores

    ids = torch.tensor([[1, 2]])
    with torch.inference_mode():
        output = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=eos,
            logits_processor=[force_chat_eos, FiniteLogitsProcessor()],
        )
    assert output.shape == (1, 3) and output[0, -1].item() == 30


def test_existing_qwen_embedding_pipeline_under_updated_transformers(
    tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModel, PreTrainedTokenizerFast, Qwen3Config

    import toxicity.embeddings as embeddings

    tokenizer = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "thank": 2, "you": 3, "hello": 4},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    )
    checkpoint = tmp_path / "tiny-encoder"
    fast.save_pretrained(checkpoint)
    cfg = Qwen3Config(
        vocab_size=5,
        hidden_size=1024,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=128,
    )
    AutoModel.from_config(cfg).save_pretrained(checkpoint)
    monkeypatch.setattr(embeddings, "download_checkpoint", lambda *a: str(checkpoint))
    monkeypatch.setattr(embeddings, "device", lambda: "cpu")
    kwargs = dict(
        checkpoint={"model_id": "synthetic", "revision": "test"},
        spec=dict(max_length=128, batch_size=2),
        cache_dir=tmp_path / "cache",
        checkpoint_cache=tmp_path,
        tag="synthetic-smoke",
    )
    values = embeddings.encode_qwen(["thank you", "hello"], [0, 1], **kwargs)
    assert values.shape == (2, 1024) and values.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
    np.testing.assert_array_equal(
        values, embeddings.encode_qwen(["thank you", "hello"], [0, 1], **kwargs)
    )


def test_numerical_errors_never_reach_argmax():
    torch = pytest.importorskip("torch")
    for bad in (
        torch.tensor([[float("nan"), 1]]),
        torch.tensor([[float("inf"), 1]]),
        torch.full((1, 2), -float("inf")),
    ):
        with pytest.raises(FloatingPointError):
            FiniteLogitsProcessor()(None, bad)
    assert FiniteLogitsProcessor()(
        None, torch.tensor([[-float("inf"), 1.0]])
    ).shape == (1, 2)


def test_failed_cache_can_recover_and_preserves_every_attempt(tmp_path):
    outputs = iter(
        ["<think>still thinking", '{"Ethiopia":', json.dumps({c: 0 for c in CULTURES})]
    )

    class Generator:
        last_stats = {}

        def __call__(self, batch):
            self.last_rows = [
                dict(
                    generated_token_count=512,
                    truncated=True,
                    stop_reason="max_new_tokens",
                    raw_with_special_tokens="synthetic raw",
                    thinking_markers_in_output=True,
                )
            ] * len(batch)
            return [next(outputs) for _ in batch]

    engine = JsonEngine(
        Generator(),
        {"max_attempts": 2, "generator": GENERATOR},
        tmp_path / "cache/predictions",
    )
    requests = [dict(row_id=4, messages=classification_prompt("synthetic example"))]
    with pytest.raises(ValueError, match="failures"):
        engine.run(requests, "labels", {})
    result = engine.run(requests, "labels", {})[0]
    assert result["status"] == "completed" and result["invocations"] == 2
    assert len(result["attempts"]) == 3 and result["parsed"] == [0] * 5
    assert all(a["generated_token_count"] == 512 for a in result["attempts"])
    assert all("raw_with_special_tokens" in a for a in result["attempts"])
    summary = generation_diagnostics(tmp_path)
    assert summary["invalid_json"] == 2 and summary["truncated_attempts"] == 3
    assert (
        engine.run(requests, "labels", {})[0] == result
    )  # Successful cache does not regenerate.


def test_cache_versions_decoding_and_model_revision_are_explicit(tmp_path, monkeypatch):
    import toxicity.phase4.generation as generation

    calls = []

    def fake(batch):
        calls.append(batch)
        return [json.dumps({c: 1 for c in CULTURES})] * len(batch)

    base = dict(
        generator=GENERATOR, max_input_tokens=4096, max_new_tokens=512, max_attempts=2
    )
    request = [dict(row_id=1, messages=classification_prompt("synthetic example"))]

    def run(config=base):
        return JsonEngine(fake, generation_spec(config), tmp_path).run(
            request, "labels", {}
        )[0]

    first = run()
    assert first["generation_config"]["parser_version"]
    assert first["generation_config"]["prompt_version"]
    assert first["generation_config"]["decoding"]["enable_thinking"] is False
    run(dict(base, generator=dict(GENERATOR, revision="a" * 40)))
    run(dict(base, max_new_tokens=128))
    monkeypatch.setattr(generation, "PARSER_VERSION", "strict-json-test-next")
    run()
    assert len(calls) == 4


def test_default_config_is_text_only_fp16_non_thinking_batch_one():
    from toxicity.phase4.generation import generation_spec

    spec = generation_spec(
        dict(generator=GENERATOR, max_input_tokens=4096, max_new_tokens=512, max_attempts=2)
    )
    assert spec["generator"] == GENERATOR
    assert GENERATOR["loader"] == "qwen3_5_text" and GENERATOR["dtype"] == "float16"
    assert GENERATOR["enable_thinking"] is False and spec["generation_batch_size"] == 1
    assert spec["decoding"]["eos_policy"] == "tokenizer_and_model"
