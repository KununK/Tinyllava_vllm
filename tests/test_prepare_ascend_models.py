import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.prepare_ascend_models import prepare


class PrepareAscendModelTests(TestCase):
    def test_converts_metadata_without_copying_or_overwriting_weights(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            dest = Path(tmp) / "ascend"
            source.mkdir()
            (source / "config.json").write_text('{"model_type": "llava"}')
            (source / "model.safetensors").write_bytes(b"checkpoint")
            tokenizer = {"extra_special_tokens": ["<image>", "<extra>"], "additional_special_tokens": ["<image>"]}
            image = {"image_processor_type": "SiglipImageProcessor"}
            (source / "tokenizer_config.json").write_text(json.dumps(tokenizer))
            (source / "processor_config.json").write_text(json.dumps({"image_processor": image, "patch_size": 14}))

            prepare(source, dest)

            self.assertTrue((dest / "model.safetensors").is_symlink())
            self.assertEqual((dest / "model.safetensors").resolve(), source / "model.safetensors")
            self.assertEqual(json.loads((source / "tokenizer_config.json").read_text()), tokenizer)
            self.assertEqual(
                json.loads((dest / "tokenizer_config.json").read_text()),
                {"additional_special_tokens": ["<image>", "<extra>"]},
            )
            self.assertEqual(json.loads((dest / "processor_config.json").read_text()), {"patch_size": 14})
            self.assertEqual(json.loads((dest / "preprocessor_config.json").read_text()), image)
            with self.assertRaises(FileExistsError):
                prepare(source, dest)

    def test_keeps_existing_legacy_metadata(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            dest = Path(tmp) / "ascend"
            source.mkdir()
            (source / "config.json").write_text('{"model_type": "llava"}')
            (source / "model.safetensors").touch()
            metadata = {
                "tokenizer_config.json": {"extra_special_tokens": {"image_token": "<image>"}},
                "processor_config.json": {"processor_class": "LlavaProcessor"},
                "preprocessor_config.json": {"image_processor_type": "SiglipImageProcessor"},
            }
            for name, contents in metadata.items():
                (source / name).write_text(json.dumps(contents))
            prepare(source, dest)
            for name, contents in metadata.items():
                self.assertEqual(json.loads((dest / name).read_text()), contents)
