"""
Espaço dos cortes da Fila de Curadoria: o corte que a fila recusa é apagado na hora, os órfãos (dúvida já
resolvida) são encontrados e apagados pelo ciclo, e o corte sai em 720p compacto. Tudo na sandbox de teste.
"""

import json
import os
import tempfile
import time
import unittest

import cv2
import numpy as np

from src.engine import active_learning as al
from src.utils import strike_clip_manager as scm


def _touch(path, age_sec=0.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x00corte")
    if age_sec:
        t = time.time() - age_sec
        os.utime(path, (t, t))
    return path


class TestOrphanClips(unittest.TestCase):
    def setUp(self):
        self.clips = scm.get_clips_dir()
        self.assertNotIn(os.path.normcase(os.path.abspath(scm.DEFAULT_CLIPS_DIR)),
                         os.path.normcase(os.path.abspath(self.clips)), "Teste nunca mexe em data/")
        os.makedirs(self.clips, exist_ok=True)
        for n in os.listdir(self.clips):
            os.remove(os.path.join(self.clips, n))
        self.tmp = tempfile.TemporaryDirectory()
        self.queue_file = os.path.join(self.tmp.name, "fila.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_orphans_are_the_unreferenced_old_clips(self):
        used = _touch(os.path.join(self.clips, "usado_corte.mp4"), age_sec=3600)
        orphan = _touch(os.path.join(self.clips, "orfao_corte.mp4"), age_sec=3600)
        fresh = _touch(os.path.join(self.clips, "recente_corte.mp4"))   # análise em andamento
        with open(self.queue_file, "w", encoding="utf-8") as f:
            json.dump([{"id": "a", "status": "pending_curation", "clip_path": "data\\active_learning_clips\\usado_corte.mp4"}], f)
        self.assertEqual(al.orphan_clips(self.queue_file), [orphan])
        res = al.remove_orphan_clips(self.queue_file)
        self.assertEqual(res["apagados"], 1)
        self.assertTrue(os.path.isfile(used) and os.path.isfile(fresh))
        self.assertFalse(os.path.isfile(orphan))

    def test_clip_folder_used_for_deletion_is_the_sandbox(self):
        """Limpar a fila ou apagar o treinamento num teste já apagou os cortes reais (caminho fixo em data/)."""
        real = os.path.normcase(os.path.abspath(scm.DEFAULT_CLIPS_DIR))
        self.assertNotEqual(os.path.normcase(os.path.abspath(al._clips_path())), real)
        self.assertNotIn(real, os.path.normcase(os.path.abspath(al._clips_path("x_corte.mp4"))))

    def test_unreadable_queue_deletes_nothing(self):
        _touch(os.path.join(self.clips, "x_corte.mp4"), age_sec=3600)
        with open(self.queue_file, "w", encoding="utf-8") as f:
            f.write("{corrompido")
        self.assertEqual(al.orphan_clips(self.queue_file), [])

    def test_discard_only_inside_clips_dir(self):
        inside = _touch(os.path.join(self.clips, "recusado_corte.mp4"))
        outside = _touch(os.path.join(self.tmp.name, "video_do_usuario.mp4"))
        self.assertTrue(al.discard_unused_clip(inside))
        self.assertFalse(al.discard_unused_clip(outside))
        self.assertTrue(os.path.isfile(outside))

    def test_refused_doubt_does_not_leave_clip(self):
        sampler = al.UncertaintySampler(queue_file=self.queue_file)
        sampler.llm_assistant = None
        strike = {"strike_type": "MEN", "timestamp_seconds": 5.0, "kenshi": "AKA"}
        first = _touch(os.path.join(self.clips, "primeiro_corte.mp4"))
        self.assertIsNotNone(sampler.evaluate_and_enqueue(dict(strike), 0.55, video_source="luta.mp4",
                                                          enrich_with_llm=False, clip_path=first))
        # A mesma luta analisada de novo: a dúvida já está pendente e o corte novo é apagado
        dup = _touch(os.path.join(self.clips, "repetido_corte.mp4"))
        self.assertIsNone(sampler.evaluate_and_enqueue(dict(strike), 0.55, video_source="luta.mp4",
                                                       enrich_with_llm=False, clip_path=dup))
        self.assertFalse(os.path.isfile(dup))
        self.assertTrue(os.path.isfile(first))
        # Nota fora da faixa de incerteza: não entra na fila e o corte também é apagado
        out = _touch(os.path.join(self.clips, "certo_corte.mp4"))
        self.assertIsNone(sampler.evaluate_and_enqueue(dict(strike, timestamp_seconds=20.0), 0.95,
                                                       video_source="luta.mp4", enrich_with_llm=False, clip_path=out))
        self.assertFalse(os.path.isfile(out))


class TestCompactClip(unittest.TestCase):
    def test_full_hd_source_becomes_720p(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "luta_1080.mp4")
            w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
            rng = np.random.default_rng(0)
            for i in range(150):
                frame = np.full((1080, 1920, 3), 40, np.uint8)
                cv2.circle(frame, (200 + i * 8, 540), 80, (0, 0, 220), -1)
                frame[::40] = rng.integers(0, 255, (27, 1920, 3), dtype=np.uint8)
                w.write(frame)
            w.release()
            out = os.path.join(tmp, "corte.mp4")
            scm.extract_strike_subclip(src, out, target_time_sec=2.5, strike_type="MEN")
            cap = cv2.VideoCapture(out)
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            cap.release()
            codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).lower()
            if codec not in ("h264", "avc1", "x264"):
                self.skipTest("FFmpeg indisponível: o corte ficou no codec do OpenCV")
            self.assertEqual(size, (1280, 720))


if __name__ == "__main__":
    unittest.main()
