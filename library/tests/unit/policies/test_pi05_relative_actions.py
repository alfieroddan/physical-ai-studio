# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Relative π0.5 training and export tests without network weights."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from datasets import Dataset

from physicalai.data import Observation
from physicalai.data.lerobot.dataset import _LeRobotDatasetAdapter  # noqa: PLC2701
from physicalai.inference import InferenceModel
from physicalai.inference.manifest import Manifest
from physicalai.runtime import RTCActionQueue, RTCExecution
from physicalai.policies.mixins.peft import is_lora_injected
from physicalai.policies.pi05 import model as pi05_model
from physicalai.policies.pi05 import Pi05
from physicalai.policies.pi05.preprocessor import Pi05Preprocessor

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import GemmaConfig, PaliGemmaConfig


def test_relative_stats_use_only_episode_contained_chunks() -> None:
    """Use full chunks in a single episode and leave grippers absolute."""
    names = ["elbow.pos", "gripper.pos"]
    features = {key: {"names": names, "shape": (2,)} for key in ("action", "observation.state")}
    rows = Dataset.from_dict({
        "episode_index": [0, 0, 1, 1],
        "observation.state": [[10.0, 50.0], [11.0, 51.0], [20.0, 60.0], [21.0, 61.0]],
        "action": [[12.0, 1.0], [14.0, 2.0], [21.0, 3.0], [25.0, 4.0]],
    })
    dataset = _LeRobotDatasetAdapter.from_lerobot(SimpleNamespace(hf_dataset=rows, features=features))
    stats = dataset.relative_action_stats(2, ("gripper",))
    assert stats["relative_action_mask"] == (True, False)
    assert stats["mean"] == pytest.approx([3.0, 2.5])
    features["observation.state"] = {"names": names[::-1], "shape": (2,)}
    with pytest.raises(ValueError, match="same order"):
        dataset.relative_action_stats(2, ("gripper",))


def test_relative_train_and_torch_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the relative config and normalization through a Torch export and reload."""

    class FixedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = torch.nn.Linear(1, 1)

        @staticmethod
        def get_default_peft_targets() -> str:
            return "projection"

        @staticmethod
        def forward(batch: dict[str, torch.Tensor]) -> torch.Tensor:
            return batch["action"][..., :2]

        def compute_val_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            return torch.zeros(()), {"action_pred": self(batch)}

        @staticmethod
        def predict_action_chunk(batch: dict[str, torch.Tensor]) -> torch.Tensor:
            return batch["images"].new_tensor([[[0.5, -0.5], [1.5, 0.0]]])

    def initialize(self: Pi05, stats: dict, _weights_file: Path | None = None) -> None:
        self._dataset_stats = stats
        self.model = FixedModel()
        if self.config.use_lora:
            self._inject_lora()
        self._preprocessor, self._postprocessor = self._make_preprocessors(stats)

    monkeypatch.setattr(Pi05, "_initialize_model", initialize)
    monkeypatch.setattr(
        Pi05Preprocessor,
        "_tokenize",
        lambda _self, texts: (
            torch.zeros(len(texts), 1, dtype=torch.long),
            torch.ones(len(texts), 1, dtype=torch.bool),
        ),
    )
    stats = {
        "action": {
            "name": "action",
            "shape": (2,),
            "mean": [1.0, 2.0],
            "std": [2.0, 2.0],
            "relative_action_mask": (True, False),
        },
        "observation.state": {"name": "observation.state", "shape": (2,), "mean": [9.0, 49.0], "std": [2.0, 2.0]},
    }
    policy = Pi05(
        pretrained_name_or_path=None,
        chunk_size=2,
        n_action_steps=1,
        use_relative_actions=True,
        lora_enabled=True,
        normalization_mode="MEAN_STD",
        dataset_stats=stats,
    )
    image = torch.zeros(1, 3, 224, 224)
    state = torch.tensor([[10.0, 50.0]])
    absolute = torch.tensor([[[12.0, 1.0], [14.0, 2.0]]])
    batch = Observation(state=state, action=absolute, images={"left": image})
    normalized = torch.tensor([[[0.5, -0.5], [1.5, 0.0]]])
    torch.testing.assert_close(policy(batch), normalized)
    policy.eval()
    _, val_outputs = policy.compute_val_loss(batch)
    torch.testing.assert_close(val_outputs["action_pred"], absolute)
    torch.testing.assert_close(policy.predict_action_chunk(batch), absolute)

    openvino = policy.extra_export_args["openvino"]
    assert [spec.type for spec in openvino.postprocessors_specs] == [
        "denormalize",
        "absolute_actions",
        "action_chunk_trimmer",
    ]
    policy.export(tmp_path, backend="torch")
    assert is_lora_injected(policy.model)
    model = InferenceModel(tmp_path, backend="torch", device="cpu")
    inputs = {"state": state.numpy(), "images.left": image.numpy()}
    np.testing.assert_array_equal(model.predict_action_chunk(inputs), [[12.0, 1.0]])
    np.testing.assert_array_equal(model.predict_action_chunk({**inputs, "state": state.numpy() + 10}), [[22.0, 1.0]])


@pytest.mark.parametrize(
    ("random_noise", "device"),
    [
        pytest.param(False, "CPU", id="deterministic-cpu"),
        pytest.param(False, "GPU", id="deterministic-gpu"),
        pytest.param(True, "CPU", id="runtime-noise-cpu"),
        pytest.param(True, "GPU", id="runtime-noise-gpu"),
    ],
)
def test_relative_openvino_export_matches_native(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    random_noise: bool,
    device: str,
) -> None:
    """Exercise the full π0.5 export and Runtime pipeline with a reduced model."""
    ov = pytest.importorskip("openvino")
    pytest.importorskip("openvino_tokenizers")
    if device == "GPU" and not any(name.startswith("GPU") for name in ov.Core().available_devices):
        pytest.skip("OpenVINO GPU is unavailable")
    _patch_tokenizer(monkeypatch)
    policy = _small_pi05(monkeypatch, random_noise=random_noise).eval()
    policy.export(tmp_path, backend="openvino")

    assert (tmp_path / "pi05.xml").is_file()
    assert (tmp_path / "pi05.bin").is_file()
    assert (tmp_path / "tokenizer.xml").is_file()
    manifest = Manifest.load(tmp_path / "manifest.json")
    assert [spec.type for spec in manifest.model.preprocessors] == [
        "normalize",
        "pi05",
        *(["noise"] if random_noise else []),
        "ov_tokenizer",
    ]
    assert [spec.type for spec in manifest.model.postprocessors] == [
        "denormalize",
        "absolute_actions",
        "action_chunk_trimmer",
    ]

    with InferenceModel(tmp_path, backend="openvino", device=device) as exported:
        assert ("noise" in exported.adapter.input_names) == random_noise
        _check_openvino_actions(policy, exported, random_noise=random_noise)


def _patch_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    from tokenizers import Tokenizer  # noqa: PLC0415
    from tokenizers.models import WordLevel  # noqa: PLC0415
    from tokenizers.pre_tokenizers import Whitespace  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    pad, unk = "[PAD]", "[UNK]"
    backend_tokenizer = Tokenizer(WordLevel({pad: 0, unk: 1, "move": 2, "128": 3, "192": 4}, unk_token=unk))
    backend_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend_tokenizer, pad_token=pad, unk_token=unk)
    monkeypatch.setattr(Pi05Preprocessor, "tokenizer", property(lambda _: tokenizer))


def _small_pi05(monkeypatch: pytest.MonkeyPatch, *, random_noise: bool, n_action_steps: int = 2) -> Pi05:
    """Keep real vision, language and action modules, but shrink them for export tests.

    Returns:
        A seeded policy with OpenArm-shaped action and state vectors.
    """
    paligemma = pi05_model.PaliGemmaForConditionalGenerationWithPiGemma
    gemma = pi05_model.PiGemmaForCausalLM

    def small_paligemma(config: PaliGemmaConfig) -> pi05_model.PaliGemmaForConditionalGenerationWithPiGemma:
        config._vocab_size = config.image_token_index = config.text_config.vocab_size = 32  # noqa: SLF001
        vision = config.vision_config
        vision.hidden_size = vision.projection_dim = 32
        vision.intermediate_size = 64
        vision.num_hidden_layers = 1
        vision.num_attention_heads = 4
        vision.patch_size = 16
        return paligemma(config)

    def small_gemma(config: GemmaConfig) -> pi05_model.PiGemmaForCausalLM:
        config.vocab_size = 32
        return gemma(config)

    monkeypatch.setattr(pi05_model, "get_gemma_config", lambda _: pi05_model.GemmaVariantConfig(32, 1, 64, 8, 1, 4))
    monkeypatch.setattr(pi05_model, "PaliGemmaForConditionalGenerationWithPiGemma", small_paligemma)
    monkeypatch.setattr(pi05_model, "PiGemmaForCausalLM", small_gemma)
    stats = {
        "action": {
            "name": "action",
            "shape": (16,),
            "q01": [-1.0] * 16,
            "q99": [1.0] * 16,
            "relative_action_mask": (True,) * 7 + (False,) + (True,) * 7 + (False,),
        },
        "observation.state": {"name": "observation.state", "shape": (16,), "q01": [8.0] * 16, "q99": [12.0] * 16},
        "observation.images.left": {"type": "VISUAL", "shape": (3, 16, 16)},
        "observation.images.right": {"type": "VISUAL", "shape": (3, 16, 16)},
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return Pi05(
            pretrained_name_or_path=None,
            use_relative_actions=True,
            use_random_input_noise=random_noise,
            dtype="bfloat16",
            chunk_size=3,
            n_action_steps=n_action_steps,
            num_inference_steps=2,
            image_resolution=(16, 16),
            tokenizer_max_length=64,
            dataset_stats=stats,
        )


def _check_openvino_actions(policy: Pi05, exported: InferenceModel, *, random_noise: bool) -> None:
    images = {"left": torch.zeros(1, 3, 16, 16), "right": torch.full((1, 3, 16, 16), 0.75)}
    for angle in (10.0, 11.0):
        state = torch.full((1, 16), angle)
        observation = Observation(state=state, images=images, task=["move"])
        inputs = {
            "state": state.numpy(),
            "task": ["move"],
            # The plugin need not supply camera keys in training order.
            **{f"images.{key}": value.numpy() for key, value in reversed(images.items())},
        }
        actual = exported.predict_action_chunk(inputs)
        assert actual.shape == (2, 16)
        assert np.isfinite(actual).all()
        if random_noise:
            assert not np.allclose(actual, exported.predict_action_chunk(inputs))
        else:
            native = policy.predict_action_chunk(observation)[0].numpy()
            # BF16 eager and OpenVINO kernels can round differently.
            np.testing.assert_allclose(actual, native, rtol=0, atol=1e-2)


@pytest.mark.parametrize("device", ["CPU", "GPU"])
def test_relative_rtc_openvino_matches_native_on_the_next_chunk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    """Feed the first prediction's absolute tail back after the observed state changes."""
    ov = pytest.importorskip("openvino")
    pytest.importorskip("openvino_tokenizers")
    if device == "GPU" and not any(name.startswith("GPU") for name in ov.Core().available_devices):
        pytest.skip("OpenVINO GPU is unavailable")
    _patch_tokenizer(monkeypatch)
    policy = _small_pi05(monkeypatch, random_noise=False, n_action_steps=3).eval()
    policy.rtc_enabled = True
    policy.export(tmp_path, backend="openvino")
    manifest = Manifest.load(tmp_path / "manifest.json")
    assert [spec.type for spec in manifest.model.preprocessors][:2] == ["relative_rtc_prefix", "normalize"]

    images = {"left": torch.zeros(1, 3, 16, 16), "right": torch.full((1, 3, 16, 16), 0.75)}
    inputs = {
        "state": torch.full((1, 16), 10.0),
        "prev_chunk_left_over": torch.zeros(1, 3, 16),
        "inference_delay": torch.tensor(0),
        "execution_horizon": torch.tensor(1),
        "max_guidance_weight": torch.tensor(0.0),
    }
    with InferenceModel(tmp_path, backend="openvino", device=device) as exported:
        frames = {f"images.{key}": value.numpy() for key, value in images.items()}
        first_observation = {**frames, "task": ["move"], "state": inputs["state"].numpy()}
        for iteration in range(2):
            observation = Observation(images=images, task=["move"], **inputs)
            native = policy.predict_action_chunk(observation)[0].numpy()
            payload = {**frames, "task": ["move"], **{key: value.numpy() for key, value in inputs.items()}}
            actual = exported.predict_action_chunk(payload)
            np.testing.assert_allclose(actual, native, rtol=0, atol=1e-2)
            assert actual.shape == (3, 16)
            if iteration == 0:
                # The first command was consumed. Feed back the two real rows and one padded row.
                tail = torch.as_tensor(actual[None, 1:], dtype=torch.float32)
                inputs["prev_chunk_left_over"] = torch.nn.functional.pad(tail, (0, 0, 0, 1))
                inputs["state"] = inputs["state"] + 0.5
                inputs["max_guidance_weight"] = torch.tensor(3.0)
            else:
                unguided = exported.predict_action_chunk({**payload, "max_guidance_weight": np.float32(0.0)})
                assert np.max(np.abs(actual - unguided)) > 0.1

        # Exercise the actual Runtime worker as well, without a robot or wall-clock sleeps.
        queue = RTCActionQueue()
        execution = RTCExecution(chunk_size=3, execution_horizon=1, max_guidance_weight=3.0, queue_threshold=3)
        execution.start(exported, queue)
        try:
            execution.warmup(first_observation)
            assert queue.pop() is not None
            execution.warmup({**first_observation, "state": inputs["state"].numpy()})
            assert execution.inference_count == 2
            np.testing.assert_allclose(queue.get_left_over(), native, rtol=0, atol=1e-2)
        finally:
            execution.stop()


def test_relative_rtc_export_requires_full_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scheduler, not the chunk trimmer, decides how much of a chunk to execute."""
    policy = _small_pi05(monkeypatch, random_noise=False)
    policy.rtc_enabled = True
    with pytest.raises(ValueError, match="RTC export requires n_action_steps to match chunk_size"):
        _ = policy.extra_export_args
