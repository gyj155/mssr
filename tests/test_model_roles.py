import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agents.agents import ProgramAgent
from engine.engine_utils import DEFAULT_MODEL, add_model_arguments
from engine.predefined_modules import ModulesList
from prompts.data_collection_prompt import DATA_COLLECTION_PROMPT_INITIAL, DATA_COLLECTION_PROMPT_TARGETED


class ModelRoleTests(unittest.TestCase):
    def test_overriding_one_model_leaves_the_other_defaults_in_place(self):
        parser = argparse.ArgumentParser()
        add_model_arguments(parser)
        for flag, role in (("--model-name", "model_name"), ("--sog-model", "sog_model"),
                           ("--find-obj-model", "find_obj_model"), ("--vqa-model", "find_obj_model")):
            with self.subTest(flag=flag):
                args = parser.parse_args([flag, "gpt-4o"])
                self.assertEqual(args.prompt_mode, "with-image")
                for name in ("model_name", "sog_model", "find_obj_model"):
                    self.assertEqual(getattr(args, name), "gpt-4o" if role == name else DEFAULT_MODEL)

    def test_models_reach_the_selected_tools(self):
        modules = ModulesList.__new__(ModulesList)
        modules.device = "cpu"
        modules.grounding_dino = modules.sam2_predictor = modules.vggt_model = Mock()
        with patch("engine.predefined_modules.Generator", side_effect=lambda model, **kw: model):
            tools = {m.name: m for m in modules.get_module_list("mmsi-bench", None, "search", "sog", "agents")}
        self.assertEqual(tools["loc"].vqa_model, "search")
        self.assertEqual(tools["find_obj"].generator, "search")
        self.assertEqual(tools["inspect_images"].generator, "agents")
        sog = tools["situated_orientation_grounding"]
        self.assertEqual((sog.identify_generator, sog.sog_generator), ("sog", "sog"))

    def test_images_reach_both_perception_rounds(self):
        question = {"id": 1, "question": "Which view shows the red object?", "image_paths": ["a.png", "b.png"]}
        with tempfile.TemporaryDirectory() as folder, patch("agents.agents.Generator") as generator:
            for path, color in zip(question["image_paths"], ("red", "blue")):
                Image.new("RGB", (4, 4), color).save(Path(folder, path))
            generate = generator.return_value.generate
            generate.return_value = ("<program>analysis_data = {}</program>", [])
            for mode in ("with-image", "text"):
                agent = ProgramAgent() if mode == "with-image" else ProgramAgent(prompt_mode=mode)
                agent(question, DATA_COLLECTION_PROMPT_INITIAL, folder)
                agent.generate_targeted(question, DATA_COLLECTION_PROMPT_TARGETED, "Check both views", "{}", folder)
                for call in generate.call_args_list:
                    content = call.kwargs["messages"][1]["content"]
                    if mode == "text":
                        self.assertIsInstance(content, str)
                    else:
                        images = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
                        self.assertEqual(len(images), 2)
                        self.assertNotEqual(*images)
                generate.reset_mock()
