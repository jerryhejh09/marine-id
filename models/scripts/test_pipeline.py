#!/usr/bin/env python3
"""Unit tests for the Marine ID CoreML, Catalog, & SAM 2 Tiny export pipeline."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))


class ModelPipelineTests(unittest.TestCase):
    def test_bioclip_prompt_generation_includes_taxa_and_negative_anchors(self) -> None:
        import export_coreml

        labels, prompts = export_coreml.build_bioclip_class_prompts(
            REPO_ROOT / "data" / "marine_species.json"
        )
        self.assertGreaterEqual(len(labels), 25)
        self.assertEqual(len(labels), len(prompts))
        for anchor in export_coreml.NEGATIVE_BACKGROUND_ANCHORS:
            self.assertIn(anchor, labels)
            idx = labels.index(anchor)
            self.assertTrue(len(prompts[idx]) > 10)
        self.assertIn("amphiprion_ocellaris", labels)
        clown_idx = labels.index("amphiprion_ocellaris")
        self.assertIn("Amphiprion ocellaris", prompts[clown_idx])

    def test_sam2_tiny_fetch_dry_run_lists_all_three_coreml_components(self) -> None:
        import fetch_sam2_tiny

        plan = fetch_sam2_tiny.build_fetch_plan(
            output_dir=REPO_ROOT / "models" / "weights",
            ios_resources_dir=REPO_ROOT / "ios" / "MarineID" / "Resources",
        )
        component_names = [c.name for c in plan.components]
        self.assertEqual(
            component_names,
            ["SAM2TinyImageEncoder", "SAM2TinyPromptEncoder", "SAM2TinyMaskDecoder"],
        )

        dry_run = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "fetch_sam2_tiny.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("SAM2TinyImageEncoder.mlpackage", dry_run.stdout)

    def test_catalog_builder_validate_only(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "build_catalog.py"), "--validate-only"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("[OK] Catalog validated:", result.stdout)

    def test_starter_export_cli_smoke_hermetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "export_coreml.py"),
                    "--mode",
                    "starter",
                    "--no-compile",
                    "--output-dir",
                    tmpdir,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[OK] Generated CoreML model", result.stdout)
            self.assertTrue((Path(tmpdir) / "MarineSpeciesClassifier.mlmodel").exists())


if __name__ == "__main__":
    unittest.main()
