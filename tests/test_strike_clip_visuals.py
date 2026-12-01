"""
Testes do visual dos cortes da Fila de Curadoria (src/utils/strike_clip_manager.py):
1 s congelado no impacto, nome do golpe na moldura e círculo no ponto atingido do oponente; cortes de versão
anterior refeitos uma vez. Tudo em pasta temporária: nada é gravado em data/.
"""

import os
import tempfile
import unittest

import cv2
import numpy as np

from src.utils import strike_clip_manager as scm
from src.utils.demo_generator import generate_demo_kendo_video


def _pose():
    return {"NOSE": {"x": 0.60, "y": 0.30}, "LEFT_SHOULDER": {"x": 0.56, "y": 0.40}, "RIGHT_SHOULDER": {"x": 0.64, "y": 0.40},
            "LEFT_HIP": {"x": 0.57, "y": 0.60}, "RIGHT_HIP": {"x": 0.63, "y": 0.60},
            "RIGHT_WRIST": {"x": 0.55, "y": 0.50}}


def _frames(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


class TestStrikeLabelAndPoint(unittest.TestCase):
    def test_strike_label(self):
        self.assertEqual(scm.strike_label("Men"), "MEN")
        self.assertEqual(scm.strike_label("メ MEN"), "MEN")
        self.assertEqual(scm.strike_label("kote_men"), "KOTE")
        self.assertEqual(scm.strike_label("TSUKI"), "TSUKI")
        self.assertIsNone(scm.strike_label("GOLPE"))
        self.assertIsNone(scm.strike_label("MODALIDADE"))

    def test_impact_point_by_strike(self):
        p = _pose()
        men = scm.impact_point_from_pose("MEN", p)
        tsuki = scm.impact_point_from_pose("TSUKI", p)
        kote = scm.impact_point_from_pose("KOTE", p)
        do = scm.impact_point_from_pose("DO", p)
        self.assertLess(men["y"], 0.30, "MEN fica acima do nariz (topo da cabeça)")
        self.assertTrue(0.30 < tsuki["y"] < 0.40, "TSUKI fica entre o nariz e os ombros (garganta)")
        self.assertEqual((kote["x"], kote["y"]), (0.55, 0.50), "KOTE é o pulso")
        self.assertTrue(0.40 < do["y"] < 0.60, "DO fica no tronco, entre ombros e quadril")
        self.assertAlmostEqual(men["raio"], 0.22 * 0.20, places=3)
        self.assertEqual(men["fonte"], "alvo_no_oponente")

    def test_no_point_without_pose_or_strike(self):
        self.assertIsNone(scm.impact_point_from_pose("MEN", None))
        self.assertIsNone(scm.impact_point_from_pose("GOLPE", _pose()))
        no_nose = {k: v for k, v in _pose().items() if k != "NOSE"}
        self.assertIsNone(scm.impact_point_from_pose("MEN", no_nose), "Sem rosto visível não dá para achar a cabeça")


class TestClipVisuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "luta_teste.mp4")
        generate_demo_kendo_video(cls.video, duration_sec=6, fps=30)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_freeze_adds_one_second_and_draws_marker(self):
        out = os.path.join(self.tmp.name, "c1.mp4")
        pt = scm.impact_point_from_pose("MEN", _pose())
        scm.extract_strike_subclip(self.video, out, target_time_sec=3.0, strike_type="MEN", impact_point=pt)
        n, fps = _frames(out)
        self.assertEqual(n, int(4.5 * 30) + 30, "4,5 s de corte + 1 s congelado")
        no_freeze = os.path.join(self.tmp.name, "c0.mp4")
        scm.extract_strike_subclip(self.video, no_freeze, target_time_sec=3.0, strike_type="MODALIDADE", freeze_sec=0.0)
        self.assertEqual(_frames(no_freeze)[0], int(4.5 * 30))
        # Os quadros congelados são iguais entre si e têm o círculo vermelho no ponto
        cap = cv2.VideoCapture(out)
        imp = int(round(3.0 * 30)) - int((3.0 - 2.0) * 30)
        cap.set(cv2.CAP_PROP_POS_FRAMES, imp + 5)
        _, a = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, imp + 25)
        _, b = cap.read()
        cap.release()
        self.assertLess(float(np.mean(cv2.absdiff(a, b))), 2.0)
        h, w = a.shape[:2]
        x, y = int(pt["x"] * w), int(pt["y"] * h)
        r = int(np.clip(pt["raio"] * h, 6, 34))
        ring = a[max(0, y - r - 3):y + r + 3, max(0, x - r - 3):x + r + 3].astype(int)
        red = (ring[..., 2] > 150) & (ring[..., 1] < 90) & (ring[..., 0] < 90)
        self.assertGreater(int(red.sum()), 20, "Círculo vermelho desenhado no ponto do alvo")

    def test_old_clip_is_recreated_once_and_version_saved(self):
        out_dir = os.path.join(self.tmp.name, "clips")
        os.makedirs(out_dir, exist_ok=True)
        old = os.path.join(out_dir, "unc_antigo_corte.mp4")
        scm.extract_strike_subclip(self.video, old, target_time_sec=3.0, freeze_sec=0.0)   # corte "v1"
        item = {"id": "item1", "video_source": self.video, "clip_path": old,
                "strike_data": {"strike_type": "KOTE", "timestamp_seconds": 3.0, "impact_point": scm.impact_point_from_pose("KOTE", _pose())}}
        path = scm.get_or_create_strike_clip(item, output_dir=out_dir)
        self.assertEqual(item["clip_versao"], scm.CLIP_VERSION)
        self.assertFalse(os.path.isfile(old), "O corte antigo com outro nome é apagado")
        self.assertEqual(_frames(path)[0], int(4.5 * 30) + 30)
        mtime = os.path.getmtime(path)
        self.assertEqual(scm.get_or_create_strike_clip(item, output_dir=out_dir), path)
        self.assertEqual(os.path.getmtime(path), mtime, "Corte já na versão atual não é refeito")

    def test_old_clip_without_source_video_is_kept(self):
        out_dir = os.path.join(self.tmp.name, "clips2")
        os.makedirs(out_dir, exist_ok=True)
        old = os.path.join(out_dir, "item2_corte.mp4")
        scm.extract_strike_subclip(self.video, old, target_time_sec=3.0, freeze_sec=0.0)
        item = {"id": "item2", "video_source": os.path.join(self.tmp.name, "nao_existe_xyz.mp4"), "clip_path": old,
                "strike_data": {"strike_type": "MEN", "timestamp_seconds": 3.0}}
        self.assertEqual(scm.get_or_create_strike_clip(item, output_dir=out_dir), old)
        self.assertNotIn("clip_versao", item)

    def test_modality_clip_is_not_recreated(self):
        out_dir = os.path.join(self.tmp.name, "clips3")
        os.makedirs(out_dir, exist_ok=True)
        old = os.path.join(out_dir, "item3_corte.mp4")
        scm.extract_strike_subclip(self.video, old, target_time_sec=3.0, freeze_sec=0.0)
        mtime = os.path.getmtime(old)
        item = {"id": "item3", "tipo_duvida": "modalidade", "video_source": self.video, "clip_path": old,
                "strike_data": {"strike_type": "Kihon", "timestamp_seconds": 3.0}}
        self.assertEqual(scm.get_or_create_strike_clip(item, output_dir=out_dir), old)
        self.assertEqual(os.path.getmtime(old), mtime)


if __name__ == "__main__":
    unittest.main()
