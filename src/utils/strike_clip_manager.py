"""
Módulo de Gerenciamento de Clipes de Demonstração de Golpes (Strike Clip Manager).
Responsável por:
1. Localizar o arquivo físico de vídeo real da luta gravada.
2. Extrair o corte real do golpe controverso em torno do impacto da luta original.
3. Excluir o arquivo de vídeo do clipe com segurança após a homologação e retreinamento.
"""

import os
import re
import cv2
import tempfile
import numpy as np
from typing import Dict, Any, Optional, Tuple

from src.utils.hardware import ensure_browser_compatible_video
from src.utils.logger_manager import log_event


DEFAULT_CLIPS_DIR = "data/active_learning_clips"
DEFAULT_UPLOADS_DIR = "data/tmp/senpai_uploads"


def get_clips_dir() -> str:
    """Pasta dos clipes da curadoria; em modo de teste, fica na sandbox (nunca em data/)."""
    from src.utils.test_isolation import is_test_mode, get_test_sandbox_dir
    return os.path.join(get_test_sandbox_dir(), "active_learning_clips") if is_test_mode() else DEFAULT_CLIPS_DIR


def get_senpai_uploads_dir(ensure_exists: bool = True) -> str:
    """
    Retorna o caminho do diretório padrão para armazenamento de uploads e downloads de vídeos do SenpAI.
    Prioriza uma pasta dentro do projeto ('data/tmp/senpai_uploads'), garantindo:
      1. Permissões de escrita estáveis dentro do workspace da aplicação.
      2. Persistência dos vídeos de combate entre sessões para curadoria ativa (evitando apagamento pelo SO).
      3. Prevenção de estouro de memória RAM por tmpfs no Linux.
    Possui fallback automático para a pasta temporária do sistema operacional caso a pasta do projeto
    seja somente leitura (ex: contêiner imutável).
    Permite customização via variável de ambiente 'SENPAI_UPLOADS_DIR'.
    """
    env_dir = os.environ.get("SENPAI_UPLOADS_DIR")
    candidates = [
        env_dir,
        DEFAULT_UPLOADS_DIR,
        "data/uploads",
    ]
    for cand in candidates:
        if not cand:
            continue
        try:
            if ensure_exists:
                os.makedirs(cand, exist_ok=True)
                test_file = os.path.join(cand, f".write_test_{os.getpid()}")
                with open(test_file, "w") as f:
                    f.write("test")
                if os.path.exists(test_file):
                    os.remove(test_file)
            return cand
        except Exception:
            continue

    fallback_dir = os.path.join(tempfile.gettempdir(), "senpai_uploads")
    if ensure_exists:
        try:
            os.makedirs(fallback_dir, exist_ok=True)
        except Exception:
            pass
    return fallback_dir


def cleanup_senpai_uploads(
    max_age_hours: float = 24.0,
    keep_paths: Optional[list] = None
) -> Dict[str, Any]:
    """
    Remove arquivos e diretórios temporários obsoletos de 'data/tmp/senpai_uploads'
    (upload_*, yt_*, imported_pkg_*, training_session_*), liberando espaço em disco.

    Preserva:
      1. Arquivos com última modificação inferior a max_age_hours (default 24h).
      2. Arquivos informados explicitamente em keep_paths (ex: vídeo da sessão ativa).
      3. Arquivos de curadoria ativa/marcação de clipes.

    Retorna estatísticas com total de arquivos removidos, pastas removidas e bytes liberados.
    """
    import shutil
    import time

    stats = {"files_deleted": 0, "dirs_deleted": 0, "bytes_freed": 0, "errors": 0}
    uploads_dir = get_senpai_uploads_dir(ensure_exists=False)
    if not uploads_dir or not os.path.exists(uploads_dir):
        return stats

    now = time.time()
    cutoff_time = now - (max_age_hours * 3600.0)

    # Normalizar caminhos protegidos
    normalized_keep = set()
    if keep_paths:
        for p in keep_paths:
            if p and isinstance(p, str):
                normalized_keep.add(os.path.abspath(p).replace("\\", "/").lower())
                normalized_keep.add(os.path.basename(p).lower())

    try:
        entries = os.listdir(uploads_dir)
    except Exception as ex:
        log_event("WARNING", f"Não foi possível listar diretório de uploads para limpeza: {ex}", "strike_clip_manager")
        return stats

    for item_name in entries:
        item_path = os.path.join(uploads_dir, item_name)
        norm_item_abs = os.path.abspath(item_path).replace("\\", "/").lower()
        norm_item_base = item_name.lower()

        # Checa proteção
        if norm_item_abs in normalized_keep or norm_item_base in normalized_keep:
            continue

        try:
            mtime = os.path.getmtime(item_path)
            if mtime > cutoff_time and max_age_hours > 0:
                continue

            if os.path.isfile(item_path):
                file_size = os.path.getsize(item_path)
                os.remove(item_path)
                stats["files_deleted"] += 1
                stats["bytes_freed"] += file_size
            elif os.path.isdir(item_path):
                dir_size = 0
                for root, _, files in os.walk(item_path):
                    for f in files:
                        try:
                            dir_size += os.path.getsize(os.path.join(root, f))
                        except Exception:
                            pass
                shutil.rmtree(item_path, ignore_errors=True)
                stats["dirs_deleted"] += 1
                stats["bytes_freed"] += dir_size
        except Exception as ex:
            stats["errors"] += 1

    if stats["files_deleted"] > 0 or stats["dirs_deleted"] > 0:
        mb_freed = stats["bytes_freed"] / (1024 * 1024)
        log_event(
            "INFO",
            f"Limpeza de temporários concluída: {stats['files_deleted']} arquivo(s) e {stats['dirs_deleted']} pasta(s) removidos ({mb_freed:.1f} MB liberados).",
            "strike_clip_manager"
        )

    return stats


def get_cross_platform_basename(path_str: str) -> str:
    """
    Extrai o nome do arquivo preservando compatibilidade entre Windows e Linux
    (suporta caminhos contendo tanto barras normais '/' quanto invertidas '\\').
    """
    if not path_str or not isinstance(path_str, str):
        return ""
    clean = path_str.strip().replace("\\", "/")
    return os.path.basename(clean).strip()


def resolve_source_video_path(video_source: str) -> str:
    """
    Normaliza o caminho do vídeo de origem para o ambiente/servidor atual.
    Se o vídeo físico já existir em disco, retorna o caminho correspondente no host atual.
    Se não existir, ajusta caminhos de senpai_uploads ou pastas do projeto para a
    localização esperada no servidor/máquina atual (evitando referências fixas a pastas de outro computador).
    """
    if not video_source or not video_source.strip():
        return ""

    found = find_source_video(video_source)
    if found:
        return found

    # Se não foi encontrado no disco, adaptar a indicação para a estrutura do host atual
    base_name = get_cross_platform_basename(video_source)
    video_source_clean = video_source.replace("\\", "/")

    if "senpai_uploads" in video_source_clean or base_name.startswith("yt_") or base_name.startswith("upload_"):
        target_dir = get_senpai_uploads_dir(ensure_exists=False)
        return os.path.join(target_dir, base_name)
    elif "data/uploads" in video_source_clean:
        return os.path.join("data", "uploads", base_name)
    elif "data/videos" in video_source_clean:
        return os.path.join("data", "videos", base_name)
    elif "data/" in video_source_clean:
        return os.path.join("data", base_name)
    else:
        return base_name


def find_source_video(video_source: str) -> Optional[str]:
    """
    Localiza o arquivo físico de vídeo real do combate no disco.
    Varre o caminho direto, o diretório de uploads/downloads do SenpAI,
    o diretório raiz e pastas de dados.
    Retorna o caminho do vídeo correspondente ou None caso o arquivo de origem não exista.
    """
    if not video_source or not video_source.strip():
        return None

    video_source_clean = video_source.strip()

    # 1. Caminho direto se for válido e existir no SO atual
    if os.path.isfile(video_source_clean) and os.path.getsize(video_source_clean) > 0:
        return os.path.abspath(video_source_clean)

    base_name = get_cross_platform_basename(video_source_clean)
    if not base_name:
        return None
    clean_stem = re.sub(r"^(upload_\d+_|yt_[^_]+_)", "", os.path.splitext(base_name)[0]).strip().lower()

    # 2. Diretórios potenciais onde o vídeo original da luta pode residir no host atual
    active_uploads = get_senpai_uploads_dir(ensure_exists=False)
    search_dirs = [
        active_uploads,
        DEFAULT_UPLOADS_DIR,
        "data/uploads",
        os.path.join(tempfile.gettempdir(), "senpai_uploads"),
        "data/videos",
        "data",
        "."
    ]

    for s_dir in search_dirs:
        if not os.path.isdir(s_dir):
            continue

        # 2a. Correspondência direta por nome base
        cand = os.path.join(s_dir, base_name)
        if os.path.isfile(cand) and os.path.getsize(cand) > 0:
            return os.path.abspath(cand)

        # 2b. Correspondência por nome limpo descartando prefixos de upload
        try:
            for f in os.listdir(s_dir):
                if not f.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
                    continue
                if f.endswith("_demo.mp4") or f.endswith("_clip.mp4") or f.endswith("_corte.mp4"):
                    continue

                f_path = os.path.join(s_dir, f)
                if not (os.path.isfile(f_path) and os.path.getsize(f_path) > 0):
                    continue

                f_clean_stem = re.sub(r"^(upload_\d+_|yt_[^_]+_)", "", os.path.splitext(f)[0]).strip().lower()

                if clean_stem and (clean_stem == f_clean_stem or clean_stem in f_clean_stem or f_clean_stem in clean_stem):
                    return os.path.abspath(f_path)
        except Exception:
            continue

    # Não faz fallback arbitrário para outro vídeo: integridade estrita entre descrição e vídeo
    return None


def parse_strike_timestamp(item: Dict[str, Any]) -> float:
    """
    Extrai com precisão o momento do golpe na luta (em segundos).
    Descarta strings de data ISO de sistema e prioriza timecodes reais de combate.
    """
    if not item:
        return 0.0

    # 1. Campo explícito em segundos na raiz do item
    if "timestamp_seconds" in item and item["timestamp_seconds"] is not None:
        try:
            val = float(item["timestamp_seconds"])
            if val >= 0:
                return val
        except Exception:
            pass

    # 2. Dados do golpe (strike_data)
    strike_data = item.get("strike_data") or {}
    if "timestamp_seconds" in strike_data and strike_data["timestamp_seconds"] is not None:
        try:
            val = float(strike_data["timestamp_seconds"])
            if val >= 0:
                return val
        except Exception:
            pass

    # 3. Timecode em impact_frame / fps
    if "impact_frame" in strike_data:
        try:
            imp_f = float(strike_data["impact_frame"])
            fps = float(strike_data.get("fps") or 30.0)
            if imp_f > 0 and fps > 0:
                return imp_f / fps
        except Exception:
            pass

    # 4. Campo time numérico
    if "time" in strike_data:
        try:
            return float(strike_data["time"])
        except Exception:
            pass

    # 5. Parsing de string timestamp em strike_data ou item
    for ts_val in [strike_data.get("timestamp"), item.get("timestamp")]:
        if not ts_val:
            continue
        ts_str = str(ts_val).strip()

        # Ignorar datas ISO de registro do sistema (ex: 2026-10-01T22:05:45...)
        if "T" in ts_str or (ts_str.count("-") >= 2 and len(ts_str) >= 10):
            continue

        ts_str_clean = ts_str.replace("s", "").replace("S", "").strip()
        if ":" in ts_str_clean:
            try:
                parts = ts_str_clean.split(":")
                if len(parts) == 2:
                    return float(parts[0]) * 60.0 + float(parts[1])
                elif len(parts) == 3:
                    return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
            except Exception:
                pass
        else:
            try:
                val = float(ts_str_clean)
                if val >= 0:
                    return val
            except Exception:
                pass

    return 0.0


def format_strike_timestamp(seconds: float) -> str:
    """Formata o tempo do golpe em MM:SS.mmm (XX.Xs)."""
    if seconds is None or seconds < 0:
        return "00:00.000 (0.0s)"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:06.3f} ({seconds:.1f}s)"


IMPACT_HIGHLIGHT_SEC = 0.2  # janela (±) em que a borda vermelha do impacto fica acesa
FREEZE_SEC = 1.0            # o quadro do impacto fica congelado por este tempo no corte
# Versão do desenho dos cortes: cortes de versão anterior são refeitos uma vez (se o vídeo original existir)
# v2: 1 s congelado no impacto, nome do golpe na moldura e ponto do alvo atingido no oponente
CLIP_VERSION = 2
CLIP_MAX_HEIGHT = 720       # altura máxima dos cortes da curadoria (vídeos menores não são aumentados)
CLIP_CRF = 24              # qualidade H.264 dos cortes (17 = vídeo anotado final; 24 = revisão do golpe)
STRIKE_NAMES = ("MEN", "KOTE", "DO", "TSUKI")


def strike_label(strike_type: Any) -> Optional[str]:
    """MEN / KOTE / DO / TSUKI a partir do tipo do golpe (aceita 'Men', 'メ MEN', 'kote_...'); None se não for golpe."""
    t = str(strike_type or "").upper()
    for ch in ("メ", "コ", "ド", "ツ"):
        t = t.replace(ch, " ")
    t = t.strip()
    for name in STRIKE_NAMES:
        if t == name or t.startswith(name + " ") or t.startswith(name + "_"):
            return name
    return None


def _lm_xy(lm: Optional[Dict[str, Any]], *names: str) -> Optional[Tuple[float, float]]:
    if not lm:
        return None
    for n in names:
        p = lm.get(n)
        if p and "x" in p and "y" in p:
            return float(p["x"]), float(p["y"])
    return None


def impact_point_from_pose(strike_type: Any, defender_lm: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Ponto atingido no corpo do oponente, em coordenadas normalizadas (0-1) da imagem, pela pose dele no
    quadro do impacto: MEN = topo da cabeça, KOTE = pulso, DO = lateral do tronco, TSUKI = garganta.
    None quando o golpe não é MEN/KOTE/DO/TSUKI ou a pose do oponente não tem os pontos necessários.
    """
    name = strike_label(strike_type)
    if not name or not defender_lm:
        return None
    nose = _lm_xy(defender_lm, "NOSE")
    sh = [p for p in (_lm_xy(defender_lm, "LEFT_SHOULDER"), _lm_xy(defender_lm, "RIGHT_SHOULDER")) if p]
    hp = [p for p in (_lm_xy(defender_lm, "LEFT_HIP"), _lm_xy(defender_lm, "RIGHT_HIP")) if p]
    sh_mid = (sum(p[0] for p in sh) / len(sh), sum(p[1] for p in sh) / len(sh)) if sh else None
    hp_mid = (sum(p[0] for p in hp) / len(hp), sum(p[1] for p in hp) / len(hp)) if hp else None
    torso = abs(hp_mid[1] - sh_mid[1]) if (sh_mid and hp_mid) else None
    pt = None
    if name == "MEN" and nose:
        pt = (nose[0], nose[1] - 0.35 * (torso or 0.15))
    elif name == "TSUKI" and nose and sh_mid:
        pt = (nose[0] + 0.45 * (sh_mid[0] - nose[0]), nose[1] + 0.45 * (sh_mid[1] - nose[1]))
    elif name == "KOTE":
        pt = _lm_xy(defender_lm, "RIGHT_WRIST", "LEFT_WRIST")
    elif name == "DO" and sh_mid and hp_mid:
        side = _lm_xy(defender_lm, "RIGHT_HIP") or hp_mid
        side_sh = _lm_xy(defender_lm, "RIGHT_SHOULDER") or sh_mid
        pt = (side_sh[0] + 0.65 * (side[0] - side_sh[0]), sh_mid[1] + 0.65 * (hp_mid[1] - sh_mid[1]))
    if not pt or not (0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0):
        return None
    # Raio do círculo proporcional ao corpo do oponente (pessoa pequena no quadro = círculo pequeno)
    raio = round(0.22 * torso, 4) if torso else None
    return {"x": round(pt[0], 4), "y": round(pt[1], 4), "raio": raio, "fonte": "alvo_no_oponente"}


def _draw_impact_point(frame: np.ndarray, point: Dict[str, Any], label: str, scale: float, bar_h: int) -> None:
    """Ponto atingido: círculo vermelho com contorno escuro em volta do local, e o nome do golpe ao lado."""
    h, w = frame.shape[:2]
    cx, cy = int(float(point["x"]) * w), int(float(point["y"]) * h)
    cy = max(bar_h + 4, cy)
    if point.get("raio"):
        r = int(np.clip(float(point["raio"]) * h, 6, 34 * max(scale, 1.0)))
    else:
        r = max(8, int(18 * scale))
    th = max(2, int(round(r / 7)))
    cv2.circle(frame, (cx, cy), r, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r, (0, 0, 255), th, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.7 * scale
    (tw, tht), _ = cv2.getTextSize(label, font, fs, th)
    tx = cx + int(r * 1.3) if cx + int(r * 1.3) + tw < w else cx - int(r * 1.3) - tw
    ty = max(bar_h + tht + 4, cy - int(r * 0.6))
    cv2.putText(frame, label, (tx, ty), font, fs, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(frame, label, (tx, ty), font, fs, (255, 255, 255), th, cv2.LINE_AA)


def draw_impact_marker(
    frame: np.ndarray,
    current_f: int,
    start_frame: int,
    end_frame: int,
    impact_frame: int,
    fps: float,
    strike_type: str = "GOLPE",
    impact_point: Optional[Dict[str, Any]] = None,
    frozen: bool = False,
) -> np.ndarray:
    """
    Desenha (in-place) a marcação do momento do golpe no quadro do corte:
      - faixa escura no topo com golpe + timecode da luta (legível sobre logos de transmissão);
      - linha do tempo do corte com um traço vermelho no impacto e o cursor do quadro atual;
      - contagem regressiva antes do impacto e borda vermelha + nome do golpe (MEN, KOTE, DO, TSUKI) em volta dele;
      - círculo no ponto atingido do oponente (impact_point), no impacto e durante a pausa;
      - frozen=True: quadro da pausa de 1 s no impacto.
    """
    h, w = frame.shape[:2]
    scale = max(0.5, w / 1280.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    bar_h = int(46 * scale)
    fps = fps or 30.0
    label = strike_label(strike_type) or "IMPACTO"

    # Faixa superior semitransparente
    frame[:bar_h] = (frame[:bar_h] * 0.35).astype(frame.dtype)
    dt = (current_f - impact_frame) / fps
    is_impact = frozen or abs(dt) <= IMPACT_HIGHLIGHT_SEC
    if frozen:
        status, color = f"{label} - pausa de {FREEZE_SEC:.0f}s no impacto", (0, 0, 255)
    elif is_impact:
        status, color = label, (0, 0, 255)
    elif dt < 0:
        status, color = f"impacto em {-dt:.1f}s", (0, 255, 255)
    else:
        status, color = f"+{dt:.1f}s apos impacto", (200, 200, 200)
    txt = f"SenpAI | {strike_type.upper()} @ {current_f / fps:.2f}s | {status}"
    cv2.putText(frame, txt, (int(12 * scale), int(30 * scale)), font, 0.6 * scale, color,
                max(1, int(2 * scale)), cv2.LINE_AA)

    # Linha do tempo do corte (metade direita da faixa)
    total = max(1, end_frame - start_frame)
    x0, x1 = int(w * 0.62), w - int(14 * scale)
    y = bar_h // 2
    cv2.line(frame, (x0, y), (x1, y), (120, 120, 120), max(2, int(4 * scale)), cv2.LINE_AA)
    if start_frame <= impact_frame <= end_frame:
        xi = x0 + int((impact_frame - start_frame) / total * (x1 - x0))
        cv2.line(frame, (xi, y - int(13 * scale)), (xi, y + int(13 * scale)), (0, 0, 255),
                 max(2, int(4 * scale)), cv2.LINE_AA)
    xc = x0 + int((current_f - start_frame) / total * (x1 - x0))
    cv2.circle(frame, (xc, y), max(4, int(7 * scale)), (255, 255, 255), -1, cv2.LINE_AA)

    # Destaque do impacto: borda vermelha grossa + nome do golpe no centro + círculo no ponto atingido
    if is_impact:
        th = max(6, int(12 * scale))
        cv2.rectangle(frame, (th // 2, bar_h + th // 2), (w - th // 2, h - th // 2), (0, 0, 255), th)
        if impact_point:
            _draw_impact_point(frame, impact_point, label, scale, bar_h)
        fs = 1.6 * scale
        (tw, tht), _ = cv2.getTextSize(label, font, fs, max(2, int(4 * scale)))
        org = ((w - tw) // 2, bar_h + tht + int(24 * scale))
        cv2.putText(frame, label, org, font, fs, (0, 0, 0), max(4, int(9 * scale)), cv2.LINE_AA)
        cv2.putText(frame, label, org, font, fs, (0, 0, 255), max(2, int(4 * scale)), cv2.LINE_AA)
    return frame


def extract_strike_subclip(
    video_path: str,
    output_path: str,
    target_time_sec: float = 0.0,
    window_before_sec: float = 2.0,
    window_after_sec: float = 2.5,
    strike_type: str = "GOLPE",
    impact_point: Optional[Dict[str, Any]] = None,
    freeze_sec: float = FREEZE_SEC,
) -> Optional[str]:
    """
    Extrai o corte real do vídeo da luta em torno do timestamp do golpe. O quadro do impacto fica
    congelado por `freeze_sec` (com o nome do golpe e o círculo no ponto atingido, se `impact_point`).
    """
    if not os.path.isfile(video_path):
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    # Se target_time for 0.0 mas tiver duração, posicionar no primeiro terço ou metade
    if target_time_sec <= 0.0 and total_frames > 0:
        duration_s = total_frames / fps
        target_time_sec = min(3.0, duration_s / 2.0)

    start_frame = max(0, int((target_time_sec - window_before_sec) * fps))
    end_frame = min(total_frames, int((target_time_sec + window_after_sec) * fps))
    if end_frame <= start_frame:
        end_frame = min(total_frames, start_frame + int(4.5 * fps))
    impact_frame = int(round(target_time_sec * fps))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_f = start_frame

    while current_f < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        raw = frame.copy() if current_f == impact_frame and freeze_sec > 0 else None
        draw_impact_marker(frame, current_f, start_frame, end_frame, impact_frame, fps, strike_type,
                           impact_point=impact_point)
        out.write(frame)
        if raw is not None:
            # Pausa no impacto: o mesmo quadro repetido por freeze_sec
            frozen = draw_impact_marker(raw, current_f, start_frame, end_frame, impact_frame, fps, strike_type,
                                        impact_point=impact_point, frozen=True)
            for _ in range(max(1, int(round(freeze_sec * fps)))):
                out.write(frozen)
        current_f += 1

    cap.release()
    out.release()

    try:
        # 720p e CRF 24: nítido para revisar o golpe e ~8x menor que 1080p a CRF 17 (pesa menos na exportação)
        ensure_browser_compatible_video(output_path, max_height=CLIP_MAX_HEIGHT, crf=CLIP_CRF)
    except Exception:
        pass

    if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
        return output_path
    return None


def get_or_create_strike_clip(
    item: Dict[str, Any],
    output_dir: str = DEFAULT_CLIPS_DIR,
    force_recreate: bool = False
) -> Optional[str]:
    """
    Localiza ou extrai o corte real do vídeo da luta original em torno do golpe controverso.
    Se o clipe recortado já existir em disco, reaproveita-o imediatamente sem exigir o vídeo original.
    Retorna None se o clipe ainda não existir e o vídeo original da luta não estiver acessível no disco.
    """
    os.makedirs(output_dir, exist_ok=True)
    item_id = str(item.get("id", "strike_uncertain"))
    expected_file = os.path.join(output_dir, f"{item_id}_corte.mp4")
    strike_data = item.get("strike_data") or {}

    # Corte de versão anterior (sem a pausa no impacto e sem o nome do golpe): refaz uma vez, se o vídeo
    # original da luta existir; sem ele, continua usando o corte antigo
    clip_version = int(item.get("clip_versao") or strike_data.get("clip_versao") or 1)
    is_strike_clip = item.get("tipo_duvida") != "modalidade"   # o corte de modalidade não é de um golpe
    if not force_recreate and is_strike_clip and clip_version < CLIP_VERSION:
        src_check = find_source_video(str(item.get("video_source", "")).strip())
        if src_check and os.path.isfile(src_check):
            force_recreate = True

    # 1. Se não for recriação forçada, verificar se o clipe já existe em disco
    if not force_recreate:
        existing_clip = item.get("clip_path")
        if existing_clip:
            # 1a. Caminho direto se for válido e existir
            if os.path.isfile(existing_clip) and os.path.getsize(existing_clip) > 0:
                if not existing_clip.endswith("_demo.mp4"):
                    return existing_clip

            # 1b. Por nome base no diretório de clipes (suporte a consolidação servidor -> local / caminhos relativos)
            clip_base = get_cross_platform_basename(existing_clip)
            if clip_base:
                cand_output = os.path.join(output_dir, clip_base)
                if os.path.isfile(cand_output) and os.path.getsize(cand_output) > 0:
                    if not cand_output.endswith("_demo.mp4"):
                        norm_cand = cand_output.replace("\\", "/")
                        item["clip_path"] = norm_cand
                        return norm_cand

        # 1c. Pelo padrão esperado {item_id}_corte.mp4
        if os.path.isfile(expected_file) and os.path.getsize(expected_file) > 0:
            norm_exp = expected_file.replace("\\", "/")
            item["clip_path"] = norm_exp
            return norm_exp

    # 2. Se o corte ainda não existe (ou force_recreate=True), localizar o vídeo real da luta original
    video_source = str(item.get("video_source", "")).strip()
    source_file = find_source_video(video_source)

    if not source_file or not os.path.isfile(source_file):
        log_event(
            "INFO",
            f"Vídeo real de origem não encontrado no disco para o item {item_id} (video_source='{video_source}')",
            "strike_clip_manager"
        )
        return None

    # 3. Calcular tempo exato do golpe para recorte a partir da descrição
    target_time = parse_strike_timestamp(item)
    strike_t = str(item.get("strike_type", "GOLPE")).upper()

    # 4. Extrair o corte real da luta
    extracted = extract_strike_subclip(
        source_file,
        expected_file,
        target_time_sec=target_time,
        strike_type=strike_t,
        impact_point=strike_data.get("impact_point"),
    )
    if extracted:
        norm_ext = extracted.replace("\\", "/")
        old_clip = item.get("clip_path")
        if old_clip and os.path.abspath(str(old_clip)) != os.path.abspath(norm_ext) and os.path.isfile(str(old_clip)):
            delete_strike_clip(str(old_clip))   # corte da versão anterior com outro nome de arquivo
        item["clip_path"] = norm_ext
        item["clip_versao"] = CLIP_VERSION
        log_event("INFO", f"Corte real do golpe extraído da luta com sucesso: {norm_ext} (Fonte: {source_file}, t={target_time:.2f}s)", "strike_clip_manager")
        return norm_ext

    return None


def delete_strike_clip(clip_path: Optional[str]) -> bool:
    """
    Apaga com segurança o arquivo de vídeo do corte do golpe após o retreinamento.
    Suporta caminhos diretos e resolução no diretório padrão de clipes.
    """
    if not clip_path:
        return False

    deleted = False
    candidates = [clip_path]
    base_name = get_cross_platform_basename(clip_path)
    if base_name:
        candidates.append(os.path.join(get_clips_dir(), base_name))   # sandbox em modo de teste

    for path in candidates:
        try:
            if path and os.path.isfile(path):
                os.remove(path)
                log_event("INFO", f"Corte do golpe excluído com segurança após retreinamento: {path}", "strike_clip_manager")
                deleted = True
        except Exception as e:
            log_event("WARNING", f"Falha ao apagar arquivo de corte {path}: {e}", "strike_clip_manager")

    return deleted
