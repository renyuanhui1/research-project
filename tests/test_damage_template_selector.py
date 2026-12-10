import asyncio
import base64
from contextlib import ExitStack, nullcontext
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from urllib.error import URLError

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor import damage_template_selector as selector_mod
from harbor import damage_template_worker as worker
from harbor import part_recheck
from perception import groundingdino_crop as dino


def assessment(level="D2"):
    return selector_mod.CropAssessment(
        "gdino_t025", "ship", .9, (60.0, 25.0, 140.0, 75.0), (40, 10, 160, 90),
        level, "重度毁伤" if level == "D2" else "无毁伤", "舱盖断裂", "raw", 11.0, 22.0,
    )


def grounding(box=None):
    return selector_mod.GroundingResult("cabin roof", box if box is not None else [200, 250, 600, 750],
                                        "Jagged opening", None, 33.0)


class GDINOCropTests(unittest.TestCase):
    def test_assess_road_uses_center_crop_without_detection(self):
        image = Image.new("RGB", (960, 540))
        with patch.object(dino, "detect_image") as detect:
            result = dino.assess_image(None, image, is_road=True)
        detect.assert_not_called()
        self.assertEqual(result["crop_source"], "road_center")
        self.assertEqual(result["crop_bbox_xyxy"], dino.center_crop(image.size))
        self.assertIsNone(result["det_bbox_xyxy"])

    def test_center_and_position_area_gate_scale_to_resolution(self):
        size = (960, 540)
        self.assertEqual(dino.center_crop(size), (216, 72, 744, 468))
        self.assertTrue(dino.in_crop_region((400, 190, 560, 350), size))
        for box in ((0, 190, 180, 350), (475, 265, 485, 275), (0, 0, 960, 540)):
            self.assertFalse(dino.in_crop_region(box, size))
        self.assertEqual(dino.clip_box([-2, -1, 970, 550], *size), [0, 0, 960, 540])

    def test_choose_crop_filters_decoys_keeps_low_threshold_and_has_fallbacks(self):
        size = (960, 540)
        decoy = ("ship", .99, (0, 190, 180, 350))
        target = ("building", .24, (400, 190, 560, 350))
        weak = ("hangar", .12, (410, 190, 570, 350))
        source, detection, crop = dino.choose_crop([decoy, weak, target], size=size)
        self.assertEqual((source, detection, crop), ("gdino_t010", target, (376, 166, 584, 374)))
        strong = ("building", .25, target[2])
        self.assertEqual(dino.choose_crop([strong], size=size)[0], "gdino_t025")
        self.assertEqual(dino.choose_crop([decoy], size=size), ("center_fallback", (None, None, None),
                                                               dino.center_crop(size)))
        self.assertEqual(dino.choose_crop([strong], is_road=True, size=size)[0], "road_center")

    def test_far_range_small_confident_target_beats_larger_off_center_neighbor(self):
        size = (1920, 1080)
        # Reproduces harbor Vehicle_092 (small centered truck) vs off-center neighbor house
        truck = ("vehicle", 0.882, (900.1, 514.9, 1065.4, 591.6))
        brown_house = ("building", 0.538, (1133.9, 306.4, 1388.5, 502.8))
        source, detection, crop = dino.choose_crop([brown_house, truck], size=size)
        self.assertEqual(source, "gdino_t025")
        self.assertEqual(detection, truck)
        # Tighter 112px min half-size (~225x225 crop) keeps adjacent houses out of crop
        self.assertLessEqual(crop[2] - crop[0], 226)
        self.assertLessEqual(crop[3] - crop[1], 226)
        # Reproduces harbor Building_071 (31.6k px^2 @ 0.385) vs off-center red stilt house
        target_shop = ("building", 0.385, (809.2, 485.2, 1004.8, 646.7))
        red_house = ("building", 0.254, (548.2, 191.4, 815.6, 375.7))
        source_b, det_b, _ = dino.choose_crop([red_house, target_shop], size=size)
        self.assertEqual((source_b, det_b), ("gdino_t025", target_shop))

    def test_center_weighted_ranking_beats_higher_confidence_off_center_neighbor(self):
        size = (1920, 1080)
        centered = ("building", 0.35, (860.0, 440.0, 1060.0, 640.0))
        off_center_neighbor = ("building", 0.85, (1160.0, 290.0, 1380.0, 500.0))
        source, detection, _ = dino.choose_crop([off_center_neighbor, centered], size=size)
        self.assertEqual((source, detection), ("gdino_t025", centered))

    def test_off_center_only_neighbor_falls_back_while_strong_midrange_is_kept(self):
        size = (1920, 1080)
        neighbor_only = ("building", 0.538, (1133.9, 306.4, 1388.5, 502.8))
        source, det, crop = dino.choose_crop([neighbor_only], size=size)
        self.assertEqual((source, det, crop), ("center_fallback", (None, None, None), dino.center_crop(size)))
        # Strong slightly off-center single target (M3 midrange style) stays above MIN_RANK_SCORE
        midrange_airplane = ("airplane", 0.969, (1005.0, 338.2, 1542.8, 705.0))
        src_m3, det_m3, _ = dino.choose_crop([midrange_airplane], size=size)
        self.assertEqual((src_m3, det_m3), ("gdino_t025", midrange_airplane))
        # Large lower/side-centered midrange subjects pass single-pass size-relative scoring
        for det in (
            ("airplane", 0.699, (847.6, 525.7, 1333.6, 1080.0)),
            ("airplane", 0.427, (1009.6, 620.0, 1485.2, 1079.9)),
            ("airplane", 0.900, (333.3, 449.5, 752.8, 801.3)),
            ("ship", 0.955, (834.7, 628.8, 1162.9, 992.4)),
        ):
            src_fg, det_fg, _ = dino.choose_crop([det], size=size)
            self.assertEqual((src_fg, det_fg), ("gdino_t025", det))

    def test_two_tier_area_gate_rejects_weak_small_or_far_off_center_small_boxes(self):
        size = (1920, 1080)
        weak_small = ("control tower", 0.146, (860.0, 460.0, 1002.0, 623.0))  # 23.1k px^2, score < 0.25
        far_off_small = ("building", 0.440, (1320.0, 680.0, 1450.0, 775.0))  # 12.3k px^2, off-center
        self.assertFalse(dino.in_crop_region(weak_small[2], size, weak_small[1]))
        self.assertFalse(dino.in_crop_region(far_off_small[2], size, far_off_small[1]))
        self.assertEqual(dino.choose_crop([weak_small, far_off_small], size=size)[0], "center_fallback")

    def test_jsonl_worker_recovers_after_invalid_request_and_uses_rgb(self):
        data = BytesIO()
        Image.new("L", (4, 3)).save(data, format="PNG")
        request = json.dumps({"image_b64": base64.b64encode(data.getvalue()).decode(), "is_road": True})
        output = StringIO()

        def assess(image, is_road):
            self.assertEqual((image.mode, image.size, is_road), ("RGB", (4, 3), True))
            return {"crop_source": "road_center"}

        dino.serve_jsonl(assess, stdin=StringIO("garbage\n" + request + "\n"), stdout=output)
        error, reply = map(json.loads, output.getvalue().splitlines())
        self.assertFalse(error["ok"])
        self.assertEqual(reply, {"ok": True, "crop_source": "road_center"})

    def test_lora_parsing_preserves_offline_levels_and_basis(self):
        self.assertEqual(worker.parse_json_loose('prefix ```json\n{"判断依据":"断裂","damage_level":"轻度毁伤"}\n```'),
                         {"判断依据": "断裂", "damage_level": "轻度毁伤"})
        self.assertEqual(worker.normalize_level("完好"), "D0")
        self.assertEqual(worker.normalize_level("D2"), "D2")
        self.assertEqual(worker.fallback_level("局部有变形，结论为轻度毁伤。"), "D1")
        self.assertIsNone(worker.fallback_level("输出不完整"))


class DamageTemplateSelectorTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.image_path = self.root / "SECRET_TARGET.jpg"
        Image.new("RGB", (200, 100), "grey").save(self.image_path)
        self.assessor = Mock(assess=Mock(return_value=assessment()))
        self.grounder = Mock(locate=Mock(return_value=grounding()))
        self.selector = selector_mod.DamageTemplateSelector(self.assessor, self.grounder)
        self.output = self.root / "selection"

    def test_select_and_detect_whole_forward_road_mode(self):
        road = assessment()._replace(crop_source="road_center", det_class=None, det_confidence=None,
                                     det_bbox_xyxy=None, crop_bbox_xyxy=dino.center_crop((200, 100)))
        self.assessor.assess.return_value = road
        self.assessor.detect_crop.return_value = selector_mod.CropDetection(
            *(getattr(road, field) for field in selector_mod.CropDetection._fields),
        )
        detected = self.selector.detect_whole(self.image_path, self.output, is_road=True)
        self.assessor.detect_crop.assert_called_once_with(self.image_path, is_road=True)
        self.assessor.assess.assert_not_called()
        assessed = self.selector.select(self.image_path, self.output, is_road=True)
        self.assessor.assess.assert_called_once_with(self.image_path, is_road=True)
        self.assertEqual((detected.crop_source, assessed.crop_source), ("road_center", "road_center"))

    def test_detect_whole_saves_only_whole_target_artifacts(self):
        detection = selector_mod.CropDetection("gdino_t025", "ship", .9, (60, 25, 140, 75), (40, 10, 160, 90), 11.0)
        self.assessor.detect_crop.return_value = detection
        self.selector.overrides = {"target": (.1, .1, .2, .2)}
        self.output.mkdir()
        stale = self.output / "damage_template.jpg"
        stale.touch()
        with patch.object(selector_mod.ImageDraw.ImageDraw, "text", autospec=True) as caption:
            spec = self.selector.detect_whole(self.image_path, self.output, target_id="target", role="oblique")
        self.assessor.detect_crop.assert_called_once_with(self.image_path)
        self.assessor.assess.assert_not_called()
        self.grounder.locate.assert_not_called()
        self.assertEqual(caption.call_args.args[2], "GDINO-only | deferred_midrange")
        self.assertEqual((spec.roi_source, spec.role, spec.selection_status), ("gdino_only", "oblique", "deferred_midrange"))
        self.assertEqual(spec.whole_target_bbox_xyxy, detection.crop_bbox_xyxy)
        self.assertEqual(spec.whole_target_roi_norm, (.2, .1, .8, .9))
        self.assertFalse(spec.has_suspected_damage)
        self.assertFalse(stale.exists())
        with Image.open(spec.whole_crop_path) as crop:
            self.assertEqual(crop.size, (120, 80))
        with Image.open(spec.overlay_path) as overlay:
            red, _, blue = overlay.getpixel((40, 50))
            self.assertGreater(blue, red)
        meta = json.loads(Path(spec.metadata_path).read_text())
        for field in ("damage_bbox_xyxy", "damage_roi_norm", "damage_template_path", "lora_level",
                      "bbox_1000", "confidence_percent", "vlm_latency_ms"):
            self.assertIsNone(meta[field], field)
        for field in ("lora_damage_level_zh", "lora_basis", "lora_raw_output", "located_part", "visual_verification_notes"):
            self.assertEqual(meta[field], "", field)
        self.assertEqual((meta["gdino_ms"], meta["lora_ms"]), (11.0, 0.0))

    def test_detect_whole_accepts_legacy_assessor_and_validates_crop(self):
        selector = selector_mod.DamageTemplateSelector(Mock(spec=["assess"]), self.grounder)
        selector.assessor.assess.return_value = assessment()
        self.output.mkdir()
        stale_crop = self.output / "whole_crop.jpg"
        stale_crop.touch()
        spec = selector.detect_whole(self.image_path, self.output, save_crops=False)
        self.assertEqual(spec.det_class, "ship")
        self.assertIsNone(spec.lora_level)
        self.assertIsNone(spec.whole_crop_path)
        self.assertFalse(stale_crop.exists())
        selector.assessor.assess.assert_called_once_with(self.image_path)
        self.grounder.locate.assert_not_called()

        selector.assessor.assess.return_value = assessment()._replace(crop_bbox_xyxy=(40, 10, 201, 90))
        with self.assertRaisesRegex(ValueError, "Invalid GDINO crop"):
            selector.detect_whole(self.image_path, self.output)

    def test_m1_maps_crop_box_with_six_percent_margin_and_saves_artifacts(self):
        spec = self.selector.select(self.image_path, self.output, target_id="SECRET_TARGET")
        self.assertEqual(spec.selection_status, "grounded")
        self.assertTrue(spec.has_suspected_damage)
        self.assertEqual(spec.whole_target_roi_norm, (.2, .1, .8, .9))
        np.testing.assert_allclose(spec.damage_roi_norm, (.3056, .276, .5744, .724))
        self.assessor.assess.assert_called_once_with(self.image_path)
        crop, level, description = self.grounder.locate.call_args.args
        self.assertEqual(self.grounder.locate.call_args.kwargs, {})
        self.assertEqual((crop.size, crop.mode, level, description), ((120, 80), "RGB", "D2", "舱盖断裂"))
        with Image.open(spec.damage_template_path) as saved:
            self.assertEqual(saved.size, (54, 46))
        for file in ("whole_crop.jpg", "selector_overlay.jpg", "selector_metadata.json"):
            self.assertTrue((self.output / file).is_file())
        metadata = json.loads(Path(spec.metadata_path).read_text())
        self.assertEqual(metadata["located_part"], "cabin roof")
        self.assertEqual(metadata["gdino_ms"], 11.0)

    def test_d0_skips_grounder_and_removes_stale_template(self):
        self.selector.select(self.image_path, self.output)
        self.grounder.reset_mock()
        self.assessor.assess.return_value = assessment("D0")
        spec = self.selector.select(self.image_path, self.output, save_crops=False)
        self.assertEqual(spec.selection_status, "intact_d0")
        self.assertFalse(spec.has_suspected_damage)
        self.assertIsNone(spec.damage_roi_norm)
        self.assertIsNone(spec.damage_template_path)
        self.assertFalse((self.output / "damage_template.jpg").exists())
        self.assertFalse((self.output / "whole_crop.jpg").exists())
        self.grounder.locate.assert_not_called()

    def test_local_override_honored_even_for_d0(self):
        override_path = self.root / "overrides.json"
        override_path.write_text('{"SECRET_TARGET":{"damage_roi_norm":[0.01,0.2,0.3,0.4]}}')
        self.assessor.assess.return_value = assessment("D0")
        selector = selector_mod.DamageTemplateSelector(
            self.assessor, self.grounder, overrides=selector_mod.load_overrides(override_path),
        )
        spec = selector.select(self.image_path, self.output, target_id="SECRET_TARGET", role="round2_relay")
        self.assertEqual((spec.roi_source, spec.selection_status), ("override", "override"))
        self.assertEqual(spec.damage_roi_norm, (.01, .2, .3, .4))
        self.assertTrue(spec.has_suspected_damage)
        self.grounder.locate.assert_not_called()
        other = selector.select(self.image_path, self.output, target_id="other")
        self.assertEqual(other.selection_status, "intact_d0")
        override_path.write_text('{"SECRET_TARGET":{"damage_roi_norm":[0,0,1,1],"evaluation_gt":{}}}')
        with self.assertRaises(ValueError):
            selector_mod.load_overrides(override_path)

    def test_invalid_box_or_exhausted_grounding_falls_back(self):
        for box in ([10, 50, 15, 80], [0, 500, 1000, 499], [-2, 0, 500, 500]):
            with self.subTest(box=box):
                self.grounder.locate.return_value = grounding(box)
                spec = self.selector.select(self.image_path, self.output)
                self.assertEqual(spec.selection_status, "fallback_whole")
                np.testing.assert_allclose(spec.damage_roi_norm, (.35, .3, .65, .7))
        self.grounder.locate.side_effect = selector_mod.GroundingError("temporarily down")
        spec = self.selector.select(self.image_path, self.output)
        self.assertEqual(spec.selection_status, "fallback_whole")
        self.assertIn("temporarily down", spec.visual_verification_notes)

    def test_clamps_margin_at_crop_boundary(self):
        self.grounder.locate.return_value = grounding([0, 0, 1000, 1000])
        spec = self.selector.select(self.image_path, self.output)
        self.assertEqual(spec.damage_roi_norm, spec.whole_target_roi_norm)

    def test_unknown_lora_level_is_reported_without_grounding(self):
        self.assessor.assess.return_value = assessment(None)
        spec = self.selector.select(self.image_path, self.output)
        self.assertEqual(spec.selection_status, "lora_level_unknown")
        self.assertIsNone(spec.damage_roi_norm)
        self.grounder.locate.assert_not_called()

    def test_round1_template_uses_only_current_rgb_and_depth(self):
        depth = np.full((100, 200), 87.0, dtype=np.float32)
        depth[27:73, 61:115] = 23.0
        depth[32, 70] = np.nan
        depth[33, 70] = 500.0
        template, servo_input, provenance = part_recheck.prepare_selected_template(
            {"jpg_path": self.image_path, "depth_arr": depth, "reference_depth_m": 9000,
             "evaluation_gt": {"part_center_ue": [12345, 54321, 9876]}},
            self.output, self.selector, target_id="SECRET_TARGET",
        )
        self.assertEqual(template, self.image_path)
        self.assertEqual(servo_input["template_roi"], [.2, .1, .8, .9])
        self.assertEqual(servo_input["part_tracking"]["reference_depth_m"], 23.0)
        self.assertEqual(provenance["selector"]["role"], "round1_far")
        self.assertNotIn("evaluation_gt", json.dumps(servo_input))
        self.assertNotIn("12345", json.dumps(servo_input))
        self.assertEqual(provenance["reference_depth_m"], 23.0)
        self.assertEqual(provenance["whole_roi_source"], "gdino_t025")

    def test_center_fallback_refines_whole_roi_around_located_part(self):
        self.assessor.assess.return_value = selector_mod.CropAssessment(
            "center_fallback", None, None, None, (45, 13, 155, 87),
            "D2", "重度毁伤", "屋面破损", "raw", 10.0, 20.0,
        )
        self.grounder.locate.return_value = grounding([400, 800, 500, 900])
        _, servo_input, provenance = part_recheck.prepare_selected_template(
            {"jpg_path": self.image_path, "depth_arr": None},
            self.output, self.selector, target_id="SECRET_TARGET",
        )
        self.assertEqual(provenance["whole_roi_source"], "refined_around_part_from_center_fallback")
        self.assertEqual(provenance["raw_whole_roi"], [0.225, 0.13, 0.775, 0.87])
        part = provenance["part_roi"]
        whole = servo_input["template_roi"]
        self.assertLessEqual(whole[0], part[0])
        self.assertLessEqual(whole[1], part[1])
        self.assertGreaterEqual(whole[2], part[2])
        self.assertGreaterEqual(whole[3], part[3])
        self.assertLess(whole[2] - whole[0], 0.30)
        self.assertLess(whole[3] - whole[1], 0.30)

    def test_midrange_callback_saves_current_frame_and_uses_its_depth(self):
        options = part_recheck._midrange_reselect_options(
            self.selector, {"selector": {"selection_status": "intact_d0"}}, self.output, "SECRET_TARGET", 30.0,
        )
        depth = np.full((100, 200), 24.0, dtype=np.float32)
        rgb = np.full((100, 200, 3), (240, 30, 0), dtype=np.uint8)
        result = options["midrange_reselect_cb"]({"rgb": rgb, "depth_arr": depth})
        self.assertEqual(result["selector"]["role"], "midrange")
        self.assertEqual(result["reference_depth_m"], 24.0)
        np.testing.assert_array_equal(np.load(result["depth_path"]), depth)
        self.assertGreater(int(cv2.imread(result["template_image"])[0, 0, 2]), 230)
        self.assessor.assess.assert_called_once_with(self.output / "midrange_rgb.jpg")
        self.assertEqual(part_recheck._midrange_reselect_options(
            self.selector, {"selector": {"selection_status": "intact_d0"}}, self.output, "SECRET_TARGET", 0,
        ), {})


class SelectorBackendTests(unittest.TestCase):
    def test_remote_worker_sends_road_mode_for_both_requests(self):
        backend = selector_mod.RemoteGDINOLoraWorker()
        image = Image.new("RGB", (16, 12))
        with patch.object(backend, "_request") as request:
            backend.assess(image, is_road=True)
            backend.detect_crop(image, is_road=True)
        full, detection = request.call_args_list
        self.assertIs(full.args[0]["is_road"], True)
        self.assertIs(full.args[1], selector_mod.CropAssessment)
        self.assertIs(detection.args[0]["is_road"], True)
        self.assertEqual(detection.args[0]["mode"], "detect_only")
        self.assertIs(detection.args[1], selector_mod.CropDetection)

    def test_detect_only_worker_skips_loading_and_running_lora(self):
        data = BytesIO()
        Image.new("L", (16, 12)).save(data, format="PNG")
        encoded = base64.b64encode(data.getvalue()).decode("ascii")
        detection = selector_mod.CropDetection("gdino_t025", "building", .9, None, (1, 2, 10, 7), 1.0)
        detector = Mock(
            DEFAULT_CHECKPOINT="checkpoint", DEFAULT_PROCESSOR="processor", decode_rgb=dino.decode_rgb,
            assess_image=Mock(return_value=detection._asdict()),
        )
        requests = [json.dumps({"mode": "detect_only", "image_b64": encoded, **options})
                    for options in ({}, {"is_road": True})]
        infer = Mock()
        with (
            patch.object(sys, "stdin", StringIO("\n".join(requests))),
            patch.object(sys, "stdout", StringIO()) as output,
            patch.object(worker, "load_lora_assessor", return_value=infer) as load,
        ):
            worker.run_worker(detector, serve_jsonl=True)
        ready, default, road = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(ready, {"ready": True})
        self.assertEqual(default, {"ok": True, **detection._asdict(), "crop_bbox_xyxy": [1, 2, 10, 7]})
        self.assertEqual(road, default)
        for call, is_road in zip(detector.assess_image.call_args_list, (False, True), strict=True):
            self.assertIs(call.args[0], detector.load_detector.return_value)
            self.assertEqual((call.args[1].mode, call.args[1].size, call.kwargs), ("RGB", (16, 12), {"is_road": is_road}))
        load.assert_not_called()
        infer.assert_not_called()

    def test_worker_accepts_legacy_crop_and_direct_reassessment_in_one_stream(self):
        def encode(mode, size):
            buffer = BytesIO()
            Image.new(mode, size).save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("ascii")

        r1 = encode("L", (16, 12))
        r2 = encode("RGBA", (20, 14))
        detector = Mock(
            DEFAULT_CHECKPOINT="checkpoint", DEFAULT_PROCESSOR="processor", decode_rgb=dino.decode_rgb,
            assess_image=Mock(return_value={"crop_bbox_xyxy": (1, 2, 10, 7)}),
        )
        prediction = dict(zip(selector_mod.LoraAssessment._fields, ("D2", "重度毁伤", "船体断裂", "原文", 10.0)))
        infer = Mock(return_value=prediction)
        requests = [
            {"image_b64": r1, "is_road": True},
            {"mode": "reassess", "images_b64": []},
            {"mode": "reassess", "images_b64": [r1, r2]},
            {"mode": "reassess", "images_b64": [r2]},
        ]
        with (
            patch.object(sys, "stdin", StringIO("\n".join(map(json.dumps, requests)))),
            patch.object(sys, "stdout", StringIO()) as output,
            patch.object(worker, "load_lora_assessor", return_value=infer) as load,
        ):
            worker.run_worker(detector, serve_jsonl=True)
        ready, legacy, invalid, reassess, single = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(ready, {"ready": True})
        self.assertEqual(legacy, {"ok": True, "crop_bbox_xyxy": [1, 2, 10, 7], **prediction})
        self.assertFalse(invalid["ok"])
        self.assertEqual(reassess, {"ok": True, **prediction})
        self.assertEqual(single, reassess)
        load.assert_called_once()
        detector.assess_image.assert_called_once()
        self.assertTrue(detector.assess_image.call_args.args[-1])
        self.assertIn("重度毁伤", output.getvalue())
        self.assertEqual([[image.size for image in call.args[0]] for call in infer.call_args_list],
                         [[(9, 5)], [(16, 12), (20, 14)], [(20, 14)]])
        self.assertTrue(all(image.mode == "RGB" for call in infer.call_args_list for image in call.args[0]))

    def test_lora_assessor_keeps_basis_prompt_and_orders_multiple_views(self):
        basis = "原始依据提示词"
        raw = '{"damage_level":"轻度毁伤","判断依据":"表面裂缝"}'
        model = Mock(device="cuda")
        model.generate.return_value = MagicMock()
        processor = Mock()
        processor.apply_chat_template.return_value.to.return_value = {
            "input_ids": Mock(shape=(1, 7)),
        }
        processor.batch_decode.return_value = [raw]
        modules = {
            "torch": SimpleNamespace(bfloat16="bf16", no_grad=nullcontext),
            "peft": SimpleNamespace(PeftModel=Mock()),
            "transformers": SimpleNamespace(AutoProcessor=Mock(), Qwen3_5ForConditionalGeneration=Mock()),
        }
        modules["peft"].PeftModel.from_pretrained.return_value.eval.return_value = model
        modules["transformers"].AutoProcessor.from_pretrained.return_value = processor
        with TemporaryDirectory() as tmp:
            prompt_path = Path(tmp) / "prompt.jsonl"
            prompt_path.write_text(json.dumps({"messages": [{"content": [{}, {"text": basis}]}]}), encoding="utf-8")
            with patch.dict(sys.modules, modules), patch.object(worker, "PROMPT_JSONL", prompt_path):
                infer = worker.load_lora_assessor()
                images = [Image.new("RGB", (size, size)) for size in (10, 20, 30)]
                for n in (1, 2, 3):
                    result = infer(images[:n])
                    self.assertEqual(result["lora_level"], "D1")
                    self.assertEqual(result["lora_basis"], "表面裂缝")
                    content = processor.apply_chat_template.call_args.args[0][0]["content"]
                    self.assertEqual([field["image"] for field in content[:-1]], images[:n])
                    prompt = content[-1]["text"]
                    if n == 1:
                        self.assertEqual(prompt, basis)
                    elif n == 2:
                        self.assertEqual(prompt, (
                            "以下两张图为同一目标的两次拍摄：图1为首次巡检采集图，图2为二次抵近采集图。"
                            "请综合两张图中的可见毁伤证据统一判定该目标的毁伤等级，按相同 JSON 格式输出。\n" + basis
                        ))
                    else:
                        self.assertIn("图2为中途采集图，图3为最终抵近巡检图", prompt)
                        self.assertTrue(prompt.endswith(basis))
        modules["peft"].PeftModel.from_pretrained.assert_called_once()

    def test_direct_assessment_reuses_the_legacy_ssh_worker(self):
        proc = Mock(stdin=BytesIO(), stdout=BytesIO(), poll=Mock(return_value=None))
        crop = assessment()
        detection = selector_mod.CropDetection(*(getattr(crop, field) for field in selector_mod.CropDetection._fields))
        grade = selector_mod.LoraAssessment(*(crop._asdict()[field] for field in selector_mod.LoraAssessment._fields))
        replies = [{"ready": True}, {"ok": True, **detection._asdict()}, {"ok": True, **crop._asdict()},
                   *([{"ok": True, **grade._asdict()}] * 2)]
        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "round1.jpg"
            Image.new("RGB", (11, 8)).save(photo)
            close = Image.new("RGBA", (20, 16))
            with (
                selector_mod.RemoteGDINOLoraWorker() as backend,
                patch.object(selector_mod.subprocess, "Popen", return_value=proc) as start,
                patch.object(backend, "_read_reply", side_effect=replies),
            ):
                self.assertEqual(backend.detect_crop(photo), detection)
                self.assertEqual(backend.assess(photo), crop)
                with self.assertRaises(ValueError):
                    backend.assess_images([])
                self.assertEqual(backend.assess_images([photo, close]), grade)
                self.assertEqual(backend.assess_images([close]), grade)
                start.assert_called_once()
                detect, _, multi, single = map(json.loads, proc.stdin.getvalue().splitlines())
                self.assertEqual(detect, {"mode": "detect_only", "is_road": False,
                                          "image_b64": multi["images_b64"][0]})
                self.assertEqual(multi["mode"], "reassess")
                self.assertEqual(base64.b64decode(multi["images_b64"][0]), photo.read_bytes())
                self.assertEqual(multi["images_b64"][1:], single["images_b64"])
                image = dino.decode_rgb(base64.b64decode(single["images_b64"][0]))
                self.assertEqual((image.mode, image.size), ("RGB", (20, 16)))
        self.assertTrue(proc.stdin.closed)

    def test_persistent_worker_sends_only_image_bytes_and_closes_stdin(self):
        proc = Mock(stdin=BytesIO(), stdout=BytesIO(), poll=Mock(return_value=None))
        backend = selector_mod.RemoteGDINOLoraWorker()
        reply = {"ok": True, **assessment()._asdict()}
        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "SECRET_TARGET_LABEL.jpg"
            Image.new("RGB", (10, 8), "grey").save(photo)
            with (
                patch.object(selector_mod.subprocess, "Popen", return_value=proc) as start,
                patch.object(backend, "_read_reply", side_effect=[{"ready": True}, reply, reply]),
                backend,
            ):
                self.assertEqual(backend.assess(photo), assessment())
                self.assertEqual(backend.assess(photo), assessment())
                start.assert_called_once()
                self.assertNotIn("SECRET_TARGET_LABEL", str(start.call_args))
                for line in proc.stdin.getvalue().splitlines():
                    payload = json.loads(line)
                    self.assertEqual(set(payload), {"image_b64", "is_road"})
                    self.assertFalse(payload["is_road"])
                    self.assertEqual(base64.b64decode(payload["image_b64"]), photo.read_bytes())
        self.assertTrue(proc.stdin.closed)
        proc.wait.assert_called_once_with(timeout=8)
        proc.terminate.assert_not_called()
        self.assertIsNone(backend._proc)

    def test_worker_shutdown_terminates_and_kills_if_eof_fails(self):
        proc = Mock(stdin=BytesIO(), stdout=BytesIO(), poll=Mock(return_value=None))
        proc.wait.side_effect = [subprocess.TimeoutExpired("ssh", 8), subprocess.TimeoutExpired("ssh", 3), 0]
        worker_backend = selector_mod.RemoteGDINOLoraWorker()
        worker_backend._proc = proc
        worker_backend.close()
        self.assertTrue(proc.stdin.closed)
        self.assertTrue(proc.stdout.closed)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 3)

    def test_ollama_reconnects_and_retries_invalid_json_without_leaking_metadata(self):
        grounder = selector_mod.OllamaReferringGrounder()
        first = Mock(stdout=None, poll=Mock(return_value=None))
        second = Mock(stdout=None, poll=Mock(return_value=None))
        result = {"located_part": "roof breach", "bbox_1000": [10, 20, 80, 90],
                  "visual_verification_notes": "visible torn edges"}

        def response(content):
            raw = json.dumps({"message": {"content": content}}).encode()
            return BytesIO(raw)

        with (
            patch.object(selector_mod.subprocess, "Popen", side_effect=[first, second]) as start,
            patch.object(selector_mod.urllib.request, "urlopen", side_effect=[
                BytesIO(), URLError("dropped socket"), BytesIO(), response("{"),
                response(json.dumps(result)), response(json.dumps(result)),
            ]) as http,
        ):
            first_result = grounder.locate(Image.new("RGB", (200, 120)), "D2", "舱盖断裂")
            grounder.locate(Image.new("RGB", (200, 120)), "D2", "舱盖断裂")
            grounder.close()
        self.assertEqual(first_result.bbox_1000, result["bbox_1000"])
        self.assertEqual(start.call_count, 2)
        first.terminate.assert_called_once()
        second.terminate.assert_called_once()
        requests = [call.args[0] for call in http.call_args_list if not isinstance(call.args[0], str)]
        self.assertEqual(len(requests), 4)
        for request in requests:
            payload = json.loads(request.data)
            self.assertEqual(payload["format"], selector_mod.GROUNDING_SCHEMA)
            self.assertEqual(payload["model"], "qwen3.5:27b")
            self.assertEqual(payload["options"]["temperature"], 0.0)
            self.assertFalse(payload["think"])
            self.assertEqual(payload["messages"][1]["content"],
                             "Same-view 12.1 LoRA damage description (Chinese):\n舱盖断裂\n\n"
                             "Image 1 is the clean crop. Use the visible pixels to verify and tightly locate the described defect.")
            with Image.open(BytesIO(base64.b64decode(payload["messages"][1]["images"][0]))) as crop:
                self.assertEqual(crop.size, (512, 307))


class PartRecheckSelectorTests(unittest.TestCase):
    def test_cli_default_and_explicit_selector_options(self):
        argv = ["--mode", "run", "--out", "test"]
        defaults = part_recheck.parse_args(argv)
        self.assertEqual(defaults.roi_source, "preset")
        self.assertEqual(defaults.planner, "vlm")
        self.assertEqual(defaults.initial_assess_mode, "far")
        self.assertEqual(defaults.midrange_reselect_depth_m, 30.0)
        self.assertEqual(defaults.selector_ssh_host, "ryh2025@192.168.31.237")
        self.assertEqual(defaults.selector_model, "qwen3.5:27b")
        options = part_recheck.parse_args(argv + [
            "--roi-source", "lora_27b", "--template-overrides", "overrides.json",
            "--selector-ssh-host", "host", "--selector-ssh-key", "key", "--selector-model", "local",
            "--midrange-reselect-depth-m", "0",
        ])
        self.assertEqual(options.roi_source, "lora_27b")
        self.assertEqual(options.template_overrides, Path("overrides.json"))
        self.assertEqual((options.selector_ssh_host, options.selector_ssh_key, options.selector_model),
                         ("host", "key", "local"))
        self.assertEqual(options.midrange_reselect_depth_m, 0.0)

    def test_benchmark_stages_once_and_refreshes_template_after_vlm_orbit(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            assessor = Mock(assess=Mock(side_effect=[assessment("D0"), assessment()]))
            grounder = Mock(locate=Mock(return_value=grounding()))
            cfg = {
                "scene_config": "coastal_harbor.json", "drone_id": "drone", "camera_id": "cam",
                "rgb_resolution": [200, 100], "camera_fov_deg": 90, "scoring": {},
                "budget": {
                    "max_duration_s": 60, "max_captures": 3, "target_stop_dist_m": 6,
                    "orbit_speed_mps": 2, "orbit_min_alt_m": 20, "reposition_min_radius_m": 10,
                    "reposition_max_radius_m": 40,
                },
                "servo_defaults": {"max_duration_s": 40},
                "targets": [{
                    "target_id": "SECRET_TARGET", "neutral_id": "OBJ-A", "min_alt_m": 4,
                    "target_class_hint": "ship", "focus_part_request": "visible surface",
                    "evaluation_gt": {"damage_gt": "damaged", "part_center_ue": [12345, 54321, 9876]},
                    "inspection_reference": {"image": "do-not-load.jpg"},
                    "starts": {"occluded": {"position_ned": [0, 0, -20], "yaw_deg": 0, "camera_pitch_deg": -30}},
                }],
            }

            def capture(_drone, _camera, stem):
                path = stem.with_suffix(".jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (200, 100), "grey").save(path)
                return {
                    "jpg_path": str(path), "drone_pos_ned": [0, 0, -20], "drone_yaw_rad": 0,
                    "cam_pos_ned": [0, 0, -20], "cam_rot_matrix": np.eye(3),
                    "depth_arr": np.full((16, 16), 19.0), "rgb_shape": [100, 200, 3],
                }

            api = SimpleNamespace(World=type("FakeWorld", (), {"load_scene": Mock()}),
                                  Drone=Mock(return_value=Mock(robot_info={})), ProjectAirSimClient=Mock())
            geometry = {
                "part_visible": True, "part_clear": False, "legacy_part_visible": True, "legacy_part_clear": False,
                "dist_to_part_m": 19.0, "view_angle_deg": 12.0, "depth_occluded": False, "part_pixel_uv": [5, 5],
            }
            dob = [0.5, -0.2, 0.0]
            servo = AsyncMock(return_value={
                "stop_reason": "range_confirmed", "trace": [], "final_depth_m": 6,
                "cbf_summary": {"final_dob_ned_mps": dob},
            })
            final_pulse = AsyncMock()
            vlm = Mock(backend="mock", model_name="fake")
            vlm.plan_viewpoint.return_value = Mock(result={"recommended_maneuver": "reposition_opposite",
                                                            "part_visibility": "occluded_or_backside"}, latency_ms=0)
            vlm.assess_damage.return_value = Mock(result={"verdict": "confirmed", "damage_severity": "severe",
                                                            "part_clearly_visible": True}, latency_ms=0)
            with ExitStack() as stack:
                stack.enter_context(patch.dict(sys.modules, {"projectairsim": api}))
                stack.enter_context(patch.object(part_recheck, "configure_client_log"))
                stack.enter_context(patch.object(part_recheck, "_load_runtime_scene", return_value={}))
                stack.enter_context(patch.object(part_recheck, "SharedDinoMatcher", return_value=Mock(device="cpu")))
                stack.enter_context(patch.object(part_recheck, "NativeWindDriver", return_value=Mock(stop=AsyncMock(), samples=[],
                                                                                 metadata=Mock(return_value={}))))
                stack.enter_context(patch.object(part_recheck, "_await_task", new_callable=AsyncMock))
                stage = stack.enter_context(patch.object(part_recheck, "_stage_drone_at_start", new_callable=AsyncMock))
                stack.enter_context(patch.object(part_recheck, "_needs_sim_reset", return_value=False))
                stack.enter_context(patch.object(part_recheck, "_capture_rgbd", side_effect=capture))
                orbit = stack.enter_context(patch.object(part_recheck, "_fly_orbit_waypoints", new_callable=AsyncMock))
                stack.enter_context(patch.object(part_recheck, "evaluate_capture_geometry", return_value=geometry))
                stack.enter_context(patch.object(part_recheck, "_part_capture_record", return_value={}))
                stack.enter_context(patch.object(part_recheck, "run_dino_visual_servo", servo))
                hover = stack.enter_context(patch.object(part_recheck, "hold_dob_hover", new_callable=AsyncMock))
                hover.side_effect = lambda *args, **kwargs: {"final_pulse": final_pulse()}
                stack.enter_context(patch.object(part_recheck, "RemoteGDINOLoraWorker", return_value=assessor))
                stack.enter_context(patch.object(part_recheck, "OllamaReferringGrounder", return_value=grounder))
                stack.enter_context(patch.object(part_recheck, "prepare_round1_template", side_effect=AssertionError("used frozen reference")))
                stack.enter_context(patch.object(part_recheck, "render_report_md", return_value="report"))
                recorder = stack.enter_context(patch.object(part_recheck, "HarborVideoRecorder", return_value=Mock(stop=Mock(return_value={}))))
                stack.enter_context(patch.object(part_recheck.asyncio, "sleep", new_callable=AsyncMock))
                stack.enter_context(patch.object(part_recheck, "_build_starts_collage"))
                report = asyncio.run(part_recheck.run_benchmark(
                    cfg=cfg, address="mock", out_dir=out, vlm=vlm, think=False, roi_source="lora_27b",
                    record_video=True, controller="cbf_qp", cbf_overrides={"enable_depth_cbf": False},
                    wind_ned_mps=(2.0, -1.0, 0.0),
                ))
            orbit.assert_awaited_once()
            self.assertEqual(report["meta"]["initial_assess_mode"], "far")
            stage.assert_awaited_once_with(
                api.Drone.return_value, [0, 0, -20], 0, -30, precise=True,
            )
            self.assertEqual([c.args[0].stem for c in assessor.assess.call_args_list],
                             ["round1_far", "round2_relay"])
            trial, = report["trials"]
            self.assertEqual(trial["condition"], "inspect")
            self.assertEqual(trial["maneuver_taken"], "reposition_opposite")
            self.assertEqual(trial["round1_template"]["initial_assess_mode"], "far")
            assessor.detect_crop.assert_not_called()
            self.assertEqual(trial["selector_relay"]["role"], "round2_relay")
            self.assertEqual(trial["servo_template"]["reference_depth_m"], 19.0)
            servo.assert_awaited_once()
            relay_kw = servo.await_args.kwargs
            self.assertEqual(relay_kw["template_image_path"].stem, "round2_relay")
            self.assertNotIn("midrange_reselect_cb", relay_kw)
            self.assertNotIn("12345", json.dumps(relay_kw["servo_cfg"]))
            self.assertEqual(relay_kw["servo_cfg"]["controller"], "cbf_qp")
            self.assertEqual(relay_kw["servo_cfg"]["cbf_config"], {"enable_depth_cbf": False})
            self.assertEqual(relay_kw["servo_cfg"]["wind_disturbance_ned"], [2.0, -1.0, 0.0])
            hover.assert_awaited_once_with(api.Drone.return_value, dob, duration_s=0.4, leave_active_s=1.2)
            final_pulse.assert_awaited_once()
            recorder.assert_called_once_with(
                out / "captures" / "SECRET_TARGET" / "occluded" / "flight.mp4",
                title="海港 · 部件抵近巡检",
                record_frame_times=True,
            )
            recorder.return_value.set_badge.assert_not_called()
            grounder.locate.assert_called_once()
            grounder.close.assert_called_once()
            assessor.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
