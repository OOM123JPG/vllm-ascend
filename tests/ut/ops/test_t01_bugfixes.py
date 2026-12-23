# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Red-green verification tests for T01 bugfixes (PR #24719, PR #25736, R4 085).

Usage on Linux 910C host (red-green check):
  # 1. Baseline (expected FAIL on all 3 sub-items):
  ASCEND_RT_VISIBLE_DEVICES=8 \
    PYTHONPATH=/data_work/wyh/framework-opt/vllm-ascend-baseline \
    /data_work/liangliang/glm53/venv_034/bin/python -m unittest \
    /data_work/wyh/framework-opt/vllm-ascend/tests/ut/ops/test_t01_bugfixes.py -v

  # 2. Dev (expected ALL PASS):
  ASCEND_RT_VISIBLE_DEVICES=8 \
    PYTHONPATH=/data_work/wyh/framework-opt/vllm-ascend \
    /data_work/liangliang/glm53/venv_034/bin/python -m unittest \
    /data_work/wyh/framework-opt/vllm-ascend/tests/ut/ops/test_t01_bugfixes.py -v
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import site
import sys
import sysconfig
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _resolve_vllm_ascend_pkg_dir() -> Path:
    """Resolve the active vllm_ascend package directory from PYTHONPATH / sys.path."""
    # Prefer PYTHONPATH entries explicitly so red-green runs target the chosen checkout.
    py_path = os.environ.get("PYTHONPATH", "")
    for entry in py_path.split(os.pathsep):
        if not entry:
            continue
        candidate = Path(os.path.abspath(entry)) / "vllm_ascend"
        if candidate.is_dir() and (candidate / "__init__.py").is_file():
            return candidate
    spec = importlib.util.find_spec("vllm_ascend")
    if spec is not None and spec.submodule_search_locations:
        return Path(os.path.abspath(next(iter(spec.submodule_search_locations))))
    return Path(os.path.abspath(__file__)).parents[3] / "vllm_ascend"


def _find_installed_vllm_ascend_dirs(exclude_dir: Path) -> list[str]:
    """Find installed site-packages/vllm_ascend dirs for build-only artifacts (_build_info.py, *.so)."""
    roots: list[str] = []
    for key in ("platlib", "purelib"):
        val = sysconfig.get_paths().get(key)
        if val:
            roots.append(val)
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    roots.extend(sys.path)

    seen: set[str] = {os.path.abspath(str(exclude_dir))}
    result: list[str] = []
    for root in roots:
        if not root:
            continue
        cand = os.path.abspath(os.path.join(root, "vllm_ascend"))
        if cand in seen:
            continue
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "_build_info.py")):
            seen.add(cand)
            result.append(cand)
    return result


def _has_npu_runtime() -> bool:
    if torch is None:
        return False
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return False
    npu = getattr(torch, "npu", None)
    return bool(npu is not None and callable(getattr(npu, "is_available", None)) and npu.is_available())


class TestT01Bugfixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pkg_dir = _resolve_vllm_ascend_pkg_dir()
        print(f"\n[T01-TEST] Target vllm_ascend package: {cls.pkg_dir}")

    # -----------------------------------------------------------------------
    # T01-1 (PR #24719, Plan A): categorical_sample.py & resample.py
    # -----------------------------------------------------------------------
    def test_t01_1_categorical_sample_pr24719(self) -> None:
        path = self.pkg_dir / "ops/triton/sample/categorical_sample.py"
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))

        # PR #24719 bugfix contracts (Plan A: pure upstream bugfix, zero 910C overhead)
        self.assertNotIn("tl.minimum(tl.min(candidate_blocks, axis=0), num_blocks - 1)", src)
        self.assertNotIn("tl.minimum(tl.min(candidate_fine_blocks, axis=0), NUM_FINE_BLOCKS - 1)", src)
        self.assertNotIn("categorical_token = tl.where(has_total_mass, categorical_token, 0)", src)
        self.assertIn("fallback_block = tl.max(", src)
        self.assertIn("fallback_fine = tl.max(", src)
        self.assertIn("block_threshold = tl.maximum(threshold - prefix_before_block, 0.0)", src)
        self.assertIn("token_threshold = tl.maximum(block_threshold - prefix_before_fine, 0.0)", src)
        self.assertIn("tl.minimum(fine_base + selected_offset, vocab_size - 1)", src)
        self.assertIn("categorical_token = tl.where(has_total_mass, categorical_token, greedy_token)", src)

    def test_t01_1_resample_pr24719(self) -> None:
        path = self.pkg_dir / "ops/triton/spec_decode/resample.py"
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))

        # PR #24719 bugfix contracts (Plan A: pure upstream bugfix, zero 910C overhead)
        self.assertNotIn("zero_mass_fallback = tl.where(has_total_mass, selected_block * BLOCK_SIZE, 0)", src)
        self.assertNotIn("selected_block = tl.minimum(tl.min(candidate_blocks, axis=0), num_blocks - 1)", src)
        self.assertIn("last_nonzero_block = tl.max(", src)
        self.assertIn("remaining_threshold = tl.maximum(global_threshold - block_prefix_before, 0.0)", src)
        self.assertIn("needs_argmax_fallback = is_random & (~(has_total_mass & has_selected_block_mass))", src)
        self.assertGreaterEqual(
            src.count('float("-inf")) & (target_lse > float("-inf"))'),
            2,
        )
        self.assertGreaterEqual(
            src.count('float("-inf")) & (draft_lse > float("-inf"))'),
            2,
        )

    @unittest.skipUnless(_has_npu_runtime(), "Requires Ascend NPU runtime (run with ASCEND_RT_VISIBLE_DEVICES=8)")
    def test_t01_1_npu_real_kernels_non8k_and_zero_residual(self) -> None:
        """Real 910C single-die Triton kernel verification for PR #24719.

        On baseline: resample() zero-residual test FAILS by returning token 0 (<bos>).
        On dev: returns exact target argmax token 12345 and valid non-8K tail tokens.
        """
        assert torch is not None
        # Ensure import resolves strictly from self.pkg_dir (not cwd / other worktrees),
        # while falling back to venv site-packages/vllm_ascend for build-only artifacts
        # (_build_info.py, _version.py, *.so) that do not live in raw git checkouts.
        pkg_parent = os.path.abspath(str(self.pkg_dir.parent))
        cwd_abs = os.path.abspath(os.getcwd())
        cleaned_sys_path = [
            entry
            for entry in sys.path
            if entry != ""
            and os.path.abspath(entry) != pkg_parent
            and (cwd_abs == pkg_parent or os.path.abspath(entry) != cwd_abs)
        ]
        sys.path[:] = [pkg_parent, *cleaned_sys_path]
        if cwd_abs != pkg_parent:
            sys.path.append(cwd_abs)

        for mod_name in list(sys.modules):
            if mod_name == "vllm_ascend" or mod_name.startswith("vllm_ascend."):
                del sys.modules[mod_name]

        import vllm_ascend

        for installed_dir in _find_installed_vllm_ascend_dirs(self.pkg_dir):
            if installed_dir not in vllm_ascend.__path__:
                vllm_ascend.__path__.append(installed_dir)

        import vllm_ascend.ops.triton.sample.categorical_sample as cat_mod
        import vllm_ascend.ops.triton.spec_decode.resample as resample_mod

        target_prefix = os.path.abspath(str(self.pkg_dir)) + os.sep
        self.assertTrue(
            os.path.abspath(cat_mod.__file__ or "").startswith(target_prefix),
            f"categorical_sample loaded from wrong checkout: {cat_mod.__file__} (expected under {self.pkg_dir})",
        )
        self.assertTrue(
            os.path.abspath(resample_mod.__file__ or "").startswith(target_prefix),
            f"resample loaded from wrong checkout: {resample_mod.__file__} (expected under {self.pkg_dir})",
        )
        categorical_sample = cat_mod.categorical_sample
        resample = resample_mod.resample

        device = torch.device("npu:0")
        vocab_size = 154880  # GLM-5.3-Flash exact non-8K-aligned vocab (19 blocks, last=7424)

        # 1. categorical_sample: non-8K tail block & block 17 with empty tail block 18
        logits = torch.full((3, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)
        logits[0, 154879] = 10.0  # last valid token in non-8K trailing block 18
        logits[1, 139341] = 10.0  # token in block 17 while block 18 is completely -inf
        logits[2, 42] = 5.0
        logits[2, 85000] = 5.0
        logits[2, 140000] = 5.0
        logits[2, 154879] = 5.0

        idx_map = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        temp = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device=device)
        seed = torch.tensor([42, 43, 44], dtype=torch.int64, device=device)
        pos = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)

        out = categorical_sample(
            logits, idx_map, temp, seed, pos, apply_temperature=True, is_drafting=False
        )
        torch.npu.synchronize()
        vals = out.cpu().tolist()
        self.assertEqual(vals[0], 154879)
        self.assertEqual(vals[1], 139341)
        self.assertIn(vals[2], {42, 85000, 140000, 154879})

        # Also verify greedy path (temp=0.0)
        temp_greedy = torch.zeros(3, dtype=torch.float32, device=device)
        logits[2, 140000] = 20.0
        out_g = categorical_sample(
            logits, idx_map, temp_greedy, seed, pos, apply_temperature=True, is_drafting=False
        )
        torch.npu.synchronize()
        self.assertEqual(out_g.cpu().tolist(), [154879, 139341, 140000])

        # 2. resample: sharp single-token distribution where target_prob == draft_prob == 1.0
        # Residual mass underflows to exact 0.0 -> baseline returns 0 (<bos>); dev returns 12345!
        peak_tok = 12345
        target_logits = torch.full((2, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)
        target_logits[0, peak_tok] = 100.0
        target_logits[1, peak_tok] = 100.0
        draft_logits = torch.full((1, 2, vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)
        draft_logits[0, 0, peak_tok] = 100.0

        sampled = torch.full((1, 2), -1, dtype=torch.int64, device=device)
        num_sampled = torch.tensor([0], dtype=torch.int32, device=device)
        target_lse = torch.tensor([100.0], dtype=torch.float32, device=device)
        draft_lse = torch.tensor([100.0], dtype=torch.float32, device=device)
        cu_num_logits = torch.tensor([0, 2], dtype=torch.int32, device=device)
        exp_idx = torch.tensor([0, 0], dtype=torch.int32, device=device)
        draft_sampled = torch.tensor([0, peak_tok], dtype=torch.int64, device=device)
        temp_r = torch.tensor([1.0], dtype=torch.float32, device=device)
        seed_r = torch.tensor([123], dtype=torch.int64, device=device)
        pos_r = torch.tensor([5, 6], dtype=torch.int32, device=device)

        resample(
            sampled=sampled,
            num_sampled=num_sampled,
            target_logits=target_logits,
            target_rejected_logsumexp=target_lse,
            draft_logits=draft_logits,
            draft_rejected_logsumexp=draft_lse,
            cu_num_logits=cu_num_logits,
            expanded_idx_mapping=exp_idx,
            draft_sampled=draft_sampled,
            temperature=temp_r,
            seed=seed_r,
            pos=pos_r,
            has_draft_logits=True,
        )
        torch.npu.synchronize()
        self.assertEqual(
            int(sampled[0, 0].item()),
            peak_tok,
            "Zero-residual resample must fall back to target argmax (12345), never token 0 (<bos>)!",
        )
        self.assertEqual(int(num_sampled[0].item()), 1)

    # -----------------------------------------------------------------------
    # T01-2 (PR #25736 / 084): MRv2 DP-MoE draft skip vote sync guard
    # -----------------------------------------------------------------------
    def test_t01_2_dp_moe_draft_vote_sync_guard(self) -> None:
        utils_path = self.pkg_dir / "utils.py"
        mr_path = self.pkg_dir / "worker/v2/model_runner.py"
        utils_src = utils_path.read_text(encoding="utf-8")
        mr_src = mr_path.read_text(encoding="utf-8")
        utils_tree = ast.parse(utils_src, filename=str(utils_path))
        ast.parse(mr_src, filename=str(mr_path))

        # 1. Verify model_runner.py passes includes_draft_vote=True
        self.assertRegex(
            mr_src,
            r"should_skip_allreduce_across_dp_group\(\s*self\.vllm_config\s*,\s*includes_draft_vote=True\s*\)",
        )

        # 2. Extract and execute should_skip_allreduce_across_dp_group directly
        fn_node = next(
            n
            for n in utils_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "should_skip_allreduce_across_dp_group"
        )
        fake_ascend_cfg = SimpleNamespace(
            get_mc2_comm_alg=lambda: "fullmesh_v2",
            finegrained_tp_config=SimpleNamespace(
                qkv_iproj_tensor_parallel_size=1,
                requires_graph=lambda cfg: False,
            ),
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        )
        ns: dict[str, Any] = {
            "VllmConfig": Any,
            "get_ascend_config": lambda: fake_ascend_cfg,
            "is_mega_moe_supported": lambda: False,
            "is_moe_model": lambda cfg: False,  # dense target forces early True if guard is missing
            "is_drafter_moe_model": lambda cfg: True,
            "get_potential_max_tokens": lambda: 128,
        }
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(utils_path), "exec"), ns)
        fn = ns["should_skip_allreduce_across_dp_group"]

        dp_moe_draft_cfg = SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
            parallel_config=SimpleNamespace(data_parallel_size=4, enable_expert_parallel=True),
            kv_transfer_config=None,
        )
        # With includes_draft_vote=True, DP>1 + EP + MoE drafter MUST NOT skip DP sync!
        self.assertFalse(fn(dp_moe_draft_cfg, includes_draft_vote=True))
        # Without draft vote, original dense fast path stays intact.
        self.assertTrue(fn(dp_moe_draft_cfg, includes_draft_vote=False))
        # Dense drafter with includes_draft_vote=True may still skip.
        ns["is_drafter_moe_model"] = lambda cfg: False
        self.assertTrue(fn(dp_moe_draft_cfg, includes_draft_vote=True))

    # -----------------------------------------------------------------------
    # T01-3 (R4 085): Multimodal hf_text_config MTP layer detection fix
    # -----------------------------------------------------------------------
    def test_t01_3_multimodal_hf_text_config_mtp_layer_detection(self) -> None:
        utils_path = self.pkg_dir / "utils.py"
        sfa_path = self.pkg_dir / "attention/sfa_v1.py"
        utils_tree = ast.parse(utils_path.read_text(encoding="utf-8"), filename=str(utils_path))
        sfa_tree = ast.parse(sfa_path.read_text(encoding="utf-8"), filename=str(sfa_path))

        # Load real parse_layer_idx + is_mtp_layer from active utils.py
        util_nodes = [
            n
            for n in utils_tree.body
            if isinstance(n, ast.FunctionDef) and n.name in ("parse_layer_idx", "is_mtp_layer")
        ]
        util_ns: dict[str, Any] = {"Any": Any, "re": re}
        exec(compile(ast.Module(body=util_nodes, type_ignores=[]), str(utils_path), "exec"), util_ns)

        # Extract the exact _is_mtp_layer assignment slice from AscendSFAImpl.__init__
        cls_node = next(
            n for n in sfa_tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendSFAImpl"
        )
        init_node = next(
            n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        body = init_node.body

        def _lhs_name(stmt: ast.stmt) -> str | None:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                t = stmt.targets[0]
                if isinstance(t, ast.Name):
                    return t.id
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    return f"self.{t.attr}"
            return None

        end_idx = next(i for i, s in enumerate(body) if _lhs_name(s) == "self.skip_indexer_pre_process")
        start_idx = next(
            (i for i, s in enumerate(body[: end_idx + 1]) if _lhs_name(s) == "text_num_hidden_layers"),
            next(i for i, s in enumerate(body[: end_idx + 1]) if _lhs_name(s) == "self._is_mtp_layer"),
        )
        fn = ast.FunctionDef(
            name="_eval_mtp",
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg="self"), ast.arg(arg="hf_config"), ast.arg(arg="hf_text_config")],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=body[start_idx : end_idx + 1],
            decorator_list=[],
        )
        mod = ast.Module(body=[fn], type_ignores=[])
        ast.fix_missing_locations(mod)
        eval_ns: dict[str, Any] = {"is_mtp_layer": util_ns["is_mtp_layer"]}
        exec(compile(mod, str(sfa_path), "exec"), eval_ns)
        eval_mtp = eval_ns["_eval_mtp"]

        # Case 1: Multimodal GLM-5.3-Flash config (outer hf_config has no num_hidden_layers)
        mm_hf = SimpleNamespace(model_type="glm5_next")
        mm_text = SimpleNamespace(num_hidden_layers=45, num_nextn_predict_layers=1)

        mtp_obj = SimpleNamespace(layer_name="model.layers.45.self_attn.attn", skip_topk=True)
        eval_mtp(mtp_obj, mm_hf, mm_text)
        self.assertTrue(mtp_obj._is_mtp_layer, "Layer 45 MTP must be detected via hf_text_config")
        self.assertFalse(mtp_obj.skip_indexer_pre_process)

        bb_obj = SimpleNamespace(layer_name="model.layers.44.self_attn.attn", skip_topk=True)
        eval_mtp(bb_obj, mm_hf, mm_text)
        self.assertFalse(bb_obj._is_mtp_layer)
        self.assertTrue(bb_obj.skip_indexer_pre_process)

        # Case 2: Conflicting outer vision num_hidden_layers=24 must NOT override text depth=45
        outer_vision = SimpleNamespace(model_type="glm5_next", num_hidden_layers=24)
        bb24 = SimpleNamespace(layer_name="model.layers.24.self_attn.attn", skip_topk=True)
        eval_mtp(bb24, outer_vision, mm_text)
        self.assertFalse(bb24._is_mtp_layer, "Backbone layer 24 must not be misclassified as MTP")

        # Case 3: Text-only config fallback (hf_text_config is None)
        text_only = SimpleNamespace(num_hidden_layers=45)
        mtp_text_only = SimpleNamespace(layer_name="model.layers.45.self_attn.attn", skip_topk=True)
        eval_mtp(mtp_text_only, text_only, None)
        self.assertTrue(mtp_text_only._is_mtp_layer)


if __name__ == "__main__":
    unittest.main()
