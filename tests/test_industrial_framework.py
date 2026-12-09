import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch

from mini_qwen4.config import (
    CheckpointConfig,
    DistributedConfig,
    PipelineConfig,
    PipelineStageSpec,
    load_experiment_config,
    load_pipeline_config,
)
from mini_qwen4.engine import (
    CheckpointManager,
    DistributedRuntime,
    MetricsTracker,
    PipelineRunner,
    cast_state_dict_preserving_int_buffers,
)
from mini_qwen4.rl import RewardPipeline, RewardRegistry
from mini_qwen4.trainers.base import cosine_lr_with_warmup


class TestIndustrialFramework(unittest.TestCase):
    def test_all_recipes_load_and_validate(self):
        from mini_qwen4.modeling import build_mini_qwen4_model

        # Verify model configs with inline `_comment_*` keys load cleanly and strip `_` keys
        for cfg_name in ("mini_qwen4_moe_80m.json", "mini_qwen4_moe_160m.json"):
            m, _ = build_mini_qwen4_model(
                config_path=os.path.join(ROOT_DIR, "configs", cfg_name),
                tokenizer_dir=os.path.join(ROOT_DIR, "tokenizer"),
                device="cpu",
                use_kernels=False,
            )
            exported_keys = [k for k in m.config.to_dict().keys() if k.startswith("_comment")]
            self.assertEqual(exported_keys, [], f"{cfg_name} leaked comment keys: {exported_keys}")
            del m

        recipes_dir = os.path.join(ROOT_DIR, "recipes")
        for fname in sorted(os.listdir(recipes_dir)):
            if not fname.endswith(".yaml"):
                continue
            fpath = os.path.join(recipes_dir, fname)
            if fname.startswith("pipeline_"):
                pcfg = load_pipeline_config(fpath)
                self.assertGreater(len(pcfg.stages), 0)
            else:
                cfg = load_experiment_config(
                    fpath,
                    overrides=[
                        "train.max_steps=5",
                        "checkpoint.mirror_dir=/tmp/mock_drive",
                    ],
                )
                self.assertEqual(cfg.train.max_steps, 5)
                self.assertEqual(cfg.checkpoint.mirror_dir, "/tmp/mock_drive")

    def test_unknown_config_field_rejected(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"stage": "pretrain", "train": {"nonexistent_key": 123}}, f)
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_experiment_config(path)
        finally:
            os.unlink(path)

    def test_invariant_preserve_integer_buffers(self):
        sd = {
            "weight_fp32": torch.randn(4, 4, dtype=torch.float32),
            "ple_hash_multipliers": torch.tensor([131, 257, 65537], dtype=torch.int64),
            "ple_offsets": torch.tensor([0, 128, 256], dtype=torch.int32),
            "mask_flag": torch.tensor([True, False], dtype=torch.bool),
        }
        for target_dtype, expected_float in [("bfloat16", torch.bfloat16), ("float16", torch.float16)]:
            out = cast_state_dict_preserving_int_buffers(sd, save_dtype=target_dtype)
            self.assertEqual(out["weight_fp32"].dtype, expected_float)
            self.assertEqual(out["ple_hash_multipliers"].dtype, torch.int64)
            self.assertEqual(out["ple_offsets"].dtype, torch.int32)
            self.assertEqual(out["mask_flag"].dtype, torch.bool)
            self.assertTrue(torch.equal(out["ple_hash_multipliers"], sd["ple_hash_multipliers"]))

    def test_checkpoint_manager_atomic_mirror_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = os.path.join(tmp, "work")
            mirror_dir = os.path.join(tmp, "drive_mirror")
            os.makedirs(local_dir, exist_ok=True)
            prev_cwd = os.getcwd()
            os.chdir(local_dir)
            try:
                rt = DistributedRuntime(DistributedConfig(strategy="single", device="cpu", dtype="float32"), seed=42)
                ckpt_cfg = CheckpointConfig(
                    save_dir="out/test_run",
                    resume_path="checkpoints/test_resume.pth",
                    from_resume=True,
                    keep_last_k=2,
                    mirror_dir=mirror_dir,
                    async_mirror=False,
                )
                mgr = CheckpointManager(ckpt_cfg, rt)
                model = torch.nn.Linear(4, 2)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
                os.makedirs(ckpt_cfg.save_dir, exist_ok=True)
                with open(os.path.join(ckpt_cfg.save_dir, "marker.txt"), "w") as f:
                    f.write("ok")

                mgr.save_resume(model, opt, None, epoch=0, step=500, swanlab_id="run123", extra={"samples_seen": 4000})
                mgr.mirror_now()

                # Simulate Colab VM wipe: delete local checkpoint & save_dir
                os.remove(ckpt_cfg.resume_path)
                self.assertFalse(os.path.exists(ckpt_cfg.resume_path))

                # Auto-restore from Drive mirror
                loaded = mgr.load_resume()
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["step"], 500)
                self.assertEqual(loaded["swanlab_id"], "run123")
                self.assertEqual(loaded["extra"]["samples_seen"], 4000)
                self.assertTrue(os.path.exists(ckpt_cfg.resume_path))
            finally:
                os.chdir(prev_cwd)

    def test_reward_pipeline_signals(self):
        self.assertIn("exact_math_verifier", RewardRegistry.available())
        self.assertIn("format_think_tags", RewardRegistry.available())
        pipe = RewardPipeline(
            [
                {"name": "length_integrity", "weight": 1.0},
                {"name": "eos_completion", "weight": 1.0},
                {"name": "anti_repetition", "weight": 1.0},
                {"name": "format_think_tags", "weight": 1.0},
                {"name": "exact_math_verifier", "weight": 2.0},
            ]
        )
        prompts = ["2+3等于多少？", "2+3等于多少？"]
        responses = [
            "<think>先计算 2 加 3，得到结果 5。</think> 答案是 \\boxed{5}。",
            "55555555555555555555555555555555",
        ]
        scores, breakdown = pipe.score_batch(
            prompts,
            responses,
            [True, False],
            metas=[{"ground_truth": "5"}, {"ground_truth": "5"}],
        )
        self.assertGreater(scores[0].item(), scores[1].item())
        self.assertIn("reward/exact_math_verifier", breakdown)

    def test_pipeline_dag_skip_and_auto_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            mirror_dir = os.path.join(tmp, "drive_state")
            recipe1 = os.path.join(tmp, "r1.json")
            recipe2 = os.path.join(tmp, "r2.json")
            with open(recipe1, "w") as f:
                json.dump({"stage": "pretrain", "train": {"max_steps": 2}}, f)
            with open(recipe2, "w") as f:
                json.dump({"stage": "sft", "train": {"max_steps": 2}}, f)

            pcfg = PipelineConfig(
                name="test-dag",
                mirror_dir=mirror_dir,
                state_file=os.path.join(tmp, "state.json"),
                auto_resume=True,
                stages=[
                    PipelineStageSpec(name="stage1", recipe=recipe1),
                    PipelineStageSpec(name="stage2", recipe=recipe2),
                ],
            )

            calls = []

            def flaky_executor(cfg):
                calls.append((cfg.stage, cfg.checkpoint.from_resume))
                if cfg.stage == "sft" and not cfg.checkpoint.from_resume:
                    raise RuntimeError("Simulated Colab disconnect")
                return {"ok": True}

            # Run 1: stage1 completes, stage2 fails mid-way
            with self.assertRaises(RuntimeError):
                PipelineRunner(pcfg, flaky_executor, base_dir=tmp).run()

            # Delete local state to simulate fresh Colab VM; PipelineRunner restores from mirror_dir
            os.remove(pcfg.state_file)
            final_state = PipelineRunner(pcfg, flaky_executor, base_dir=tmp).run()

            self.assertEqual(final_state["stages"]["stage1"]["status"], "completed")
            self.assertEqual(final_state["stages"]["stage2"]["status"], "completed")
            # stage1 ran once; stage2 ran twice with from_resume=True on retry!
            self.assertEqual(calls, [("pretrain", False), ("sft", False), ("sft", True)])

    def test_cosine_lr_schedule(self):
        self.assertAlmostEqual(cosine_lr_with_warmup(1, 100, 1e-3, warmup_ratio=0.1, min_lr_ratio=0.1), 1e-4)
        self.assertAlmostEqual(cosine_lr_with_warmup(10, 100, 1e-3, warmup_ratio=0.1, min_lr_ratio=0.1), 1e-3)
        self.assertAlmostEqual(cosine_lr_with_warmup(100, 100, 1e-3, warmup_ratio=0.1, min_lr_ratio=0.1), 1e-4)

    def test_metrics_tracker_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            from mini_qwen4.config import TrackingConfig

            rt = DistributedRuntime(DistributedConfig(strategy="single", device="cpu", dtype="float32"))
            tr = MetricsTracker(
                TrackingConfig(use_swanlab=False),
                rt,
                default_metrics_dir=tmp,
                run_config={"test": True},
                default_experiment_name="unit",
            )
            tr.log_metrics(10, {"loss": 2.5, "aux_loss": 2.01})
            tr.finish()
            with open(os.path.join(tmp, "metrics.jsonl")) as f:
                rec = json.loads(f.readline())
            self.assertEqual(rec["step"], 10)
            self.assertAlmostEqual(rec["loss"], 2.5)

    def test_cli_validate_and_doctor(self):
        r1 = subprocess.run(
            [sys.executable, os.path.join(ROOT_DIR, "train.py"), "validate", "--recipe", os.path.join(ROOT_DIR, "recipes/pretrain_160m_l4.yaml")],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = json.loads(r1.stdout)
        self.assertEqual(parsed["stage"], "pretrain")
        self.assertEqual(parsed["train"]["batch_size"], 16)

        r2 = subprocess.run(
            [sys.executable, os.path.join(ROOT_DIR, "train.py"), "doctor"],
            capture_output=True,
            text=True,
            check=True,
        )
        doc = json.loads(r2.stdout)
        self.assertIn("registered_rewards", doc)

    def test_eval_stage_metrics_and_verdicts(self):
        from scripts.eval_stage import compute_bpb, compute_distinct_n, judge_verdict

        bpb = compute_bpb(loss_nats=2.4, total_tokens=100, total_utf8_bytes=200)
        self.assertGreater(bpb, 1.5)
        self.assertLess(bpb, 2.0)

        self.assertGreater(compute_distinct_n(["这是一个不重复的流畅中文测试句子。"], 4), 0.9)
        self.assertLess(compute_distinct_n(["复读机复读机复读机复读机复读机"], 4), 0.4)

        v_pass, _ = judge_verdict("pretrain", {"val_ppl": 11.2, "distinct_4": 0.85, "moe_dead_experts": 0})
        self.assertEqual(v_pass, "PASS")
        v_fail, _ = judge_verdict("dpo", {"win_rate": 0.42, "mean_margin": -0.1})
        self.assertEqual(v_fail, "FAIL")
        v_warn, _ = judge_verdict("vl", {"visual_concept_hit_rate": 0.45, "text_retention_distinct_4": 0.85})
        self.assertEqual(v_warn, "WARN")

    def test_e2e_tiny_qwen4_pretrain_resume_and_sft(self):
        """Real end-to-end CPU smoke test on a shrunk Qwen4MoeForCausalLM (Pretrain -> Mirror -> Resume -> SFT)."""
        from mini_qwen4.config import (
            DataConfig,
            ExperimentConfig,
            ModelConfig,
            OptimConfig,
            TrackingConfig,
            TrainConfig,
        )
        from mini_qwen4.trainers import create_trainer

        with tempfile.TemporaryDirectory() as tmp:
            # Tiny structurally faithful Qwen4-MoE config (4 layers: 3 DeltaNet + 1 QSA, PLE, 4 experts top-2)
            with open(os.path.join(ROOT_DIR, "configs/mini_qwen4_moe_80m.json"), "r", encoding="utf-8") as f:
                tiny_cfg = json.load(f)
            tiny_cfg.update(
                {
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 16,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 16,
                    "linear_num_value_heads": 4,
                    "linear_value_head_dim": 16,
                    "hc_count": 2,
                    "hc_lowrank": 16,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 64,
                    "ngram_vocab_size_base": 256,
                    "split_ngram_parts": 4,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32,
                    "shared_expert_intermediate_size": 32,
                }
            )
            tiny_cfg_path = os.path.join(tmp, "tiny_qwen4.json")
            with open(tiny_cfg_path, "w", encoding="utf-8") as f:
                json.dump(tiny_cfg, f)

            pretrain_jsonl = os.path.join(tmp, "pretrain.jsonl")
            with open(pretrain_jsonl, "w", encoding="utf-8") as f:
                for i in range(12):
                    f.write(json.dumps({"text": f"Mini-Qwen4 是缩小版混合架构模型，第 {i} 条测试语料用于验证预训练流程。"}, ensure_ascii=False) + "\n")

            sft_jsonl = os.path.join(tmp, "sft.jsonl")
            with open(sft_jsonl, "w", encoding="utf-8") as f:
                for i in range(6):
                    f.write(
                        json.dumps(
                            {
                                "conversations": [
                                    {"role": "user", "content": f"介绍一下 Qwen4 第 {i} 题"},
                                    {"role": "assistant", "content": "Qwen4 融合了 Gated DeltaNet、QSA、PLE 和 MoE。"},
                                ]
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            mirror_dir = os.path.join(tmp, "drive_mirror")
            pretrain_out = os.path.join(tmp, "out_pretrain")
            pretrain_res = os.path.join(tmp, "ckpt_pretrain.pth")
            sft_out = os.path.join(tmp, "out_sft")
            sft_res = os.path.join(tmp, "ckpt_sft.pth")

            # 1. Pretrain 2 steps + save + mirror
            pt_cfg = ExperimentConfig(
                stage="pretrain",
                model=ModelConfig(config_path=tiny_cfg_path, tokenizer_dir=os.path.join(ROOT_DIR, "tokenizer")),
                data=DataConfig(data_path=pretrain_jsonl, max_samples=12, max_seq_len=32, pack=False, num_workers=0),
                optim=OptimConfig(learning_rate=1e-3, fused_adamw=False),
                dist=DistributedConfig(strategy="single", device="cpu", dtype="float32"),
                train=TrainConfig(epochs=1, batch_size=2, accumulation_steps=1, log_interval=1, max_steps=2),
                checkpoint=CheckpointConfig(
                    save_dir=pretrain_out,
                    resume_path=pretrain_res,
                    save_interval=2,
                    keep_last_k=1,
                    mirror_dir=mirror_dir,
                    async_mirror=False,
                    save_on_preempt=False,
                ),
                tracking=TrackingConfig(use_swanlab=False),
            )
            res1 = create_trainer(pt_cfg).run()
            self.assertEqual(res1["steps_executed"], 2)
            self.assertTrue(os.path.exists(os.path.join(pretrain_out, "model.safetensors")))

            # 2. Resume 1 more step
            pt_cfg.checkpoint.from_resume = True
            pt_cfg.train.max_steps = 1
            res2 = create_trainer(pt_cfg).run()
            self.assertEqual(res2["steps_executed"], 1)

            # 3. SFT from Pretrain export (verifies PLE int64 buffers reload cleanly without gather crash!)
            sft_cfg = ExperimentConfig(
                stage="sft",
                model=ModelConfig(
                    config_path=tiny_cfg_path,
                    tokenizer_dir=os.path.join(ROOT_DIR, "tokenizer"),
                    from_pretrained=pretrain_out,
                    use_kernels=False,
                ),
                data=DataConfig(data_path=sft_jsonl, max_samples=6, max_seq_len=48, dynamic_pad=True, num_workers=0),
                optim=OptimConfig(learning_rate=5e-4, fused_adamw=False),
                dist=DistributedConfig(strategy="single", device="cpu", dtype="float32"),
                train=TrainConfig(epochs=1, batch_size=2, accumulation_steps=1, log_interval=1, max_steps=2),
                checkpoint=CheckpointConfig(
                    save_dir=sft_out,
                    resume_path=sft_res,
                    save_interval=2,
                    keep_last_k=1,
                    save_on_preempt=False,
                ),
                tracking=TrackingConfig(use_swanlab=False),
            )
            res3 = create_trainer(sft_cfg).run()
            self.assertEqual(res3["steps_executed"], 2)
            self.assertTrue(os.path.exists(os.path.join(sft_out, "model.safetensors")))


if __name__ == "__main__":
    unittest.main()
