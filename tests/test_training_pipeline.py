"""Tests for the MLX-LM training pipeline configuration and planning."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from training.config import (
    DatasetSettings,
    LoraSettings,
    ModelSettings,
    OutputSettings,
    TrainingConfig,
    TrainingSettings,
)
from training.train import (
    TrainingConfigError,
    build_lora_config,
    build_mlx_command,
    estimate_iters,
    parse_training_output,
    resolve_model,
    run_training,
    select_backend,
    steps_per_epoch,
    update_stats,
    validate_data_files,
)


def _write_jsonl(path: Path, split: str, count: int) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for index in range(count):
            record = {
                "id": f"{split}_{index:04d}",
                "messages": [
                    {"role": "user", "content": "Describe a RAG pipeline."},
                    {"role": "assistant", "content": "Retrieve, then generate."},
                ],
            }
            handle.write(json.dumps(record) + "\n")


def make_config(
    root: Path,
    *,
    train_count: int = 93,
    valid_count: int = 11,
    test_count: int = 13,
    batch_size: int = 1,
    epochs: int = 2,
    grad_accum: int = 4,
    max_iters: int | None = None,
    load_in_4bit: bool = False,
    quantized_name: str | None = None,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
) -> TrainingConfig:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(data_dir / "train.jsonl", "train", train_count)
    _write_jsonl(data_dir / "valid.jsonl", "valid", valid_count)
    _write_jsonl(data_dir / "test.jsonl", "test", test_count)
    manifest = {
        "totals": {"train": train_count, "validation": valid_count, "test": test_count},
    }
    (data_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return TrainingConfig(
        model=ModelSettings(
            name=model_name,
            quantized_name=quantized_name,
            load_in_4bit=load_in_4bit,
        ),
        training=TrainingSettings(
            backend="mlx",
            epochs=epochs,
            batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            max_iters=max_iters,
        ),
        lora=LoraSettings(rank=16, alpha=16, dropout=0.05, num_layers=16),
        dataset=DatasetSettings(output_dir=data_dir),
        output=OutputSettings(directory=root / "out"),
    )


class IterationCalculationTests(unittest.TestCase):
    def test_case_a_current_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp))
            self.assertEqual(estimate_iters(config, 93), 186)

    def test_case_b_batch_size_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp), train_count=100, batch_size=2, epochs=3)
            self.assertEqual(steps_per_epoch(config, 100), 50)
            self.assertEqual(estimate_iters(config, 100), 150)

    def test_case_c_max_iters_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp), max_iters=50)
            self.assertEqual(estimate_iters(config, 93), 50)

    def test_batch_size_rounds_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp), train_count=101, batch_size=4, epochs=2)
            self.assertEqual(steps_per_epoch(config, 101), 26)
            self.assertEqual(estimate_iters(config, 101), 52)

    def test_gradient_accumulation_does_not_reduce_iterations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            no_accum = make_config(Path(tmp) / "a", grad_accum=1)
            heavy_accum = make_config(Path(tmp) / "b", grad_accum=8)
            self.assertEqual(estimate_iters(no_accum, 93), 186)
            self.assertEqual(estimate_iters(heavy_accum, 93), 186)

    def test_update_stats_reports_floor_and_remainder(self) -> None:
        stats = update_stats(186, 4)
        self.assertEqual(stats["optimizer_updates"], 46)
        self.assertEqual(stats["partial_accumulation_iterations"], 2)
        self.assertEqual(stats["effective_batch_size"], 4)


class LoraPropagationTests(unittest.TestCase):
    def test_rank_alpha_dropout_written_in_mlx_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            path = root / "out" / "configs" / "run.yaml"
            payload = build_lora_config(config, path)

            self.assertEqual(
                payload["lora_parameters"],
                {"rank": 16, "dropout": 0.05, "scale": 16.0},
            )
            self.assertNotIn("alpha", payload["lora_parameters"])

            on_disk = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["lora_parameters"]["rank"], 16)
            self.assertEqual(on_disk["lora_parameters"]["scale"], 16.0)
            self.assertEqual(on_disk["lora_parameters"]["dropout"], 0.05)

    def test_weight_decay_written_via_optimizer_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            payload = build_lora_config(config, root / "run.yaml")
            self.assertEqual(payload["optimizer_config"], {"adamw": {"weight_decay": 0.01}})


class QuantizationTests(unittest.TestCase):
    def test_unquantized_model_is_reported_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = resolve_model(make_config(Path(tmp), load_in_4bit=False))
            self.assertEqual(info["precision"], "unquantized")
            self.assertIsNone(info["quantization"])
            self.assertFalse(info["load_in_4bit_applied"])

    def test_load_in_4bit_without_quantized_repo_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp), load_in_4bit=True)
            with self.assertRaises(TrainingConfigError):
                resolve_model(config)

    def test_explicit_quantized_repo_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(
                Path(tmp),
                quantized_name="mlx-community/Qwen2.5-3B-Instruct-4bit",
                load_in_4bit=True,
            )
            info = resolve_model(config)
            self.assertEqual(info["source"], "mlx-community/Qwen2.5-3B-Instruct-4bit")
            self.assertEqual(info["precision"], "quantized")
            self.assertTrue(info["load_in_4bit_applied"])

    def test_quantized_repo_name_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(
                Path(tmp),
                model_name="mlx-community/Qwen2.5-3B-Instruct-4bit",
                load_in_4bit=True,
            )
            self.assertTrue(resolve_model(config)["load_in_4bit_applied"])


class BackendTests(unittest.TestCase):
    def test_unsupported_backend_without_cuda(self) -> None:
        hardware: dict[str, Any] = {"cuda_available": False, "machine": "arm64", "mlx": "0.32.4"}
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp))
            config.training.backend = "transformers"
            with self.assertRaises(RuntimeError):
                select_backend(config, hardware)

    def test_unknown_backend_rejected(self) -> None:
        hardware: dict[str, Any] = {"cuda_available": False, "machine": "arm64", "mlx": "0.32.4"}
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp))
            config.training.backend = "langchain"
            with self.assertRaises(TrainingConfigError):
                select_backend(config, hardware)


class CommandGenerationTests(unittest.TestCase):
    def test_command_uses_mlx_supported_flags_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            lora_path = root / "out" / "configs" / "run.yaml"
            build_lora_config(config, lora_path)
            cmd = build_mlx_command(config, root / "out" / "adapters" / "run", 186, lora_path)

            def value(flag: str) -> str:
                return cmd[cmd.index(flag) + 1]

            self.assertEqual(value("--iters"), "186")
            self.assertEqual(value("--num-layers"), "16")
            self.assertEqual(value("--batch-size"), "1")
            self.assertEqual(value("--grad-accumulation-steps"), "4")
            self.assertEqual(value("--steps-per-report"), "10")
            self.assertEqual(value("--steps-per-eval"), "50")
            self.assertEqual(value("--save-every"), "50")
            self.assertEqual(value("--optimizer"), "adamw")
            self.assertEqual(value("--config"), str(lora_path))
            self.assertIn("--mask-prompt", cmd)
            self.assertIn("--grad-checkpoint", cmd)
            for unsupported in ("--rank", "--alpha", "--lora-dropout", "--load-in-4bit"):
                self.assertNotIn(unsupported, cmd)


class DatasetSeparationTests(unittest.TestCase):
    def test_disjoint_splits_validate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config(Path(tmp))
            counts = validate_data_files(config)
            self.assertEqual(counts, {"train.jsonl": 93, "valid.jsonl": 11, "test.jsonl": 13})

    def test_overlapping_examples_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            leak = json.dumps({"id": "train_0000", "messages": []}) + "\n"
            with (config.dataset.output_dir / "test.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(leak)
            with self.assertRaises(ValueError):
                validate_data_files(config)

    def test_manifest_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            manifest_path = config.dataset.output_dir / "split_manifest.json"
            manifest_path.write_text(
                json.dumps({"totals": {"train": 1, "validation": 11, "test": 13}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                validate_data_files(config)


class OutputParsingTests(unittest.TestCase):
    def test_parses_train_and_val_loss(self) -> None:
        text = (
            "Iter 10: Train loss 2.500, Learning Rate 2.000e-04\n"
            "Iter 10: Val loss 2.250, Val took 1.0s\n"
            "Iter 186: Train loss 1.500, Learning Rate 2.000e-04\n"
            "Iter 186: Val loss 1.750, Val took 1.0s\n"
        )
        metrics = parse_training_output(text)
        self.assertEqual(metrics["last_reported_iteration"], 186)
        self.assertEqual(metrics["final_training_loss"], 1.5)
        self.assertEqual(metrics["final_validation_loss"], 1.75)
        self.assertEqual(len(metrics["training_loss"]), 2)


    def test_parses_mlx_table_format(self) -> None:
        text = (
            "  iter   train_loss     tok/s     tokens\n"
            "    10    2.500 \u25bc      1234    12.3k\n"
            "    10    val 2.250    1.00s\n"
            "\x1b[1mtype\x1b[0m lora \u00b7 16 layers \u00b7 rank 16\n"
            "   186    1.500 \u25b2      2345    45.6k\n"
            "   186    val 1.750    1.00s\n"
        )
        metrics = parse_training_output(text)
        self.assertEqual(metrics["last_reported_iteration"], 186)
        self.assertEqual(metrics["final_training_loss"], 1.5)
        self.assertEqual(metrics["final_validation_loss"], 1.75)
        self.assertEqual(metrics["reported_lora_rank"], 16)
        self.assertEqual(len(metrics["training_loss"]), 2)
        self.assertEqual(len(metrics["validation_loss"]), 2)


class ReportGenerationTests(unittest.TestCase):
    def test_dry_run_writes_planned_report_and_does_not_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = run_training(config, dry_run=True)
            self.assertEqual(exit_code, 0)

            reports = sorted((root / "out" / "reports").glob("training_run_*.json"))
            self.assertEqual(len(reports), 1)
            report = json.loads(reports[0].read_text(encoding="utf-8"))

            self.assertEqual(report["status"], "planned")
            self.assertEqual(report["dry_run"], True)
            self.assertEqual(report["training"]["requested_iterations"], 186)
            self.assertEqual(report["training"]["estimated_steps_per_epoch"], 93)
            self.assertIsNone(report["training"]["actual_iterations"])
            self.assertEqual(report["training"]["optimizer_updates_estimated"], 46)
            self.assertEqual(report["lora"]["rank"], 16)
            self.assertEqual(report["lora"]["mlx_scale"], 16.0)
            self.assertEqual(report["model"]["precision"], "unquantized")
            self.assertEqual(report["dataset"]["train_examples"], 93)
            self.assertTrue(any("final adapters.safetensors" in note for note in report["notes"]))

            lora_path = Path(report["lora"]["config_path"])
            self.assertTrue(lora_path.exists())
            lora_config = yaml.safe_load(lora_path.read_text(encoding="utf-8"))
            self.assertEqual(lora_config["lora_parameters"]["rank"], 16)

            adapter_path = Path(report["artifacts"]["adapter_path"])
            self.assertFalse(adapter_path.exists())
            self.assertEqual(report["metrics"]["training_loss"], [])

    def test_completed_run_records_actual_metrics_and_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_config(root)

            def fake_run(cmd: list[str]) -> tuple[int, str]:
                adapter = Path(cmd[cmd.index("--adapter-path") + 1])
                adapter.mkdir(parents=True, exist_ok=True)
                (adapter / "adapter_config.json").write_text(
                    json.dumps(
                        {
                            "iters": 186,
                            "batch_size": 1,
                            "grad_accumulation_steps": 4,
                            "num_layers": 16,
                            "mask_prompt": True,
                            "lora_parameters": {"rank": 16, "scale": 16.0, "dropout": 0.05},
                        }
                    ),
                    encoding="utf-8",
                )
                (adapter / "adapters.safetensors").write_text("weights", encoding="utf-8")
                output = (
                    "  iter   train_loss     tok/s     tokens\n"
                    "   186    1.500 \u25b2      2345    45.6k\n"
                    "   186    val 1.750    1.00s\n"
                )
                return 0, output

            with patch("training.train._run_and_capture", side_effect=fake_run):
                with contextlib.redirect_stdout(io.StringIO()):
                    exit_code = run_training(config, dry_run=False)
            self.assertEqual(exit_code, 0)

            reports = sorted((root / "out" / "reports").glob("training_run_*.json"))
            report = json.loads(reports[0].read_text(encoding="utf-8"))

            self.assertEqual(report["status"], "completed")
            self.assertEqual(report["training"]["actual_iterations"], 186)
            self.assertEqual(report["training"]["optimizer_updates"], 46)
            self.assertEqual(report["metrics"]["final_training_loss"], 1.5)
            self.assertEqual(report["metrics"]["final_validation_loss"], 1.75)
            self.assertEqual(report["lora"]["reported_rank"], 16)
            self.assertEqual(
                report["lora"]["actual_from_adapter_config"],
                {"rank": 16, "scale": 16.0, "dropout": 0.05},
            )
            self.assertIn("adapters.safetensors", report["artifacts"]["checkpoints"])


if __name__ == "__main__":
    unittest.main()
