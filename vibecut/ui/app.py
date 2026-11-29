"""바이브컷 화면 (Gradio): 영상 선택·분석 + 에이전트 채팅 + 판단 로그 + 결과·내보내기."""

from __future__ import annotations

import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Iterator

import gradio as gr

from vibecut.agent.log import AgentLogger
from vibecut.agent.loop import AgentReply, EditAgent
from vibecut.config import PROJECT_ROOT, load_config, project_path
from vibecut.detectors import DETECTORS
from vibecut.media.ingest import META_FILE, ingest
from vibecut.media.preview import make_preview
from vibecut.scoring.score import score
from vibecut.storage.cache import AlreadyRunning, analysis_lock, cache_dir, compute_video_id, read_json
from vibecut.storage.edits import latest_edit
from vibecut.stt.run import transcribe

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
LOG_HEADERS = ["시간", "구분", "도구", "내용"]
CLIP_HEADERS = ["#", "시작", "끝", "길이(초)", "마커", "선택 이유"]
DOWNLOADS = [("timeline.otio", "타임라인"), ("subtitles.srt", "자막"), ("markers.edl", "마커")]  # 내보내기 파일 이름, 버튼 이름


def _t(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:05.2f}"


def _data_dir() -> Path:
    return PROJECT_ROOT / "data"


def list_videos() -> list[str]:
    d = _data_dir()
    return sorted(str(p.relative_to(PROJECT_ROOT)) for p in d.iterdir() if p.suffix.lower() in VIDEO_EXTS) \
        if d.exists() else []


def save_upload(file_path: str | None) -> Any:
    """업로드한 영상을 data/로 복사한다 (Gradio 임시 파일은 사라지므로 원본 경로로 쓰지 않음)."""
    if not file_path:
        return gr.update()
    src = Path(file_path)
    dest = _data_dir() / src.name
    if not dest.exists():
        shutil.copy2(src, dest)
    return gr.update(choices=list_videos(), value=str(dest.relative_to(PROJECT_ROOT)))


def analyze(video: str | None, state: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    if not video:
        yield "영상을 먼저 선택하세요.", state
        return
    lines: list[str] = []

    def step(msg: str) -> str:
        lines.append(msg)
        return "\n".join(lines)

    try:
        with analysis_lock(compute_video_id(PROJECT_ROOT / video)):
            yield from _analyze_steps(video, state, step)
    except AlreadyRunning as e:
        yield step(f"⚠ {e}"), state


def _analyze_steps(video: str, state: dict[str, Any], step) -> Iterator[tuple[str, dict[str, Any]]]:
    yield step(f"영상 등록 중: {video}"), state
    meta = ingest(PROJECT_ROOT / video)
    vid = meta["video_id"]
    yield step(f"✔ 등록 완료 — video_id {vid}, 길이 {_t(meta['duration'])}"), state
    yield step("음성 인식 중 (영상당 한 번, 이후 캐시 사용)..."), state
    t = transcribe(vid)
    yield step(f"✔ 음성 인식 — 문장 {len(t['segments'])}개"), state
    for name, detect in DETECTORS.items():
        yield step(f"{name} 탐지 중..."), state
        doc = detect(vid)
        yield step(f"✔ {name} — 이벤트 {len(doc['events'])}개"), state
    cands = score(vid)["events"]
    yield step(f"✔ 하이라이트 후보 {len(cands)}개\n\n분석 완료. 오른쪽 채팅에 편집 방향을 말해 주세요."), \
        {**state, "video_id": vid, "agent": None}


def _new_agent(video_id: str, q: queue.Queue) -> EditAgent:
    logger = AgentLogger(video_id, on_entry=q.put, echo=False)
    return EditAgent(video_id, logger=logger)


def _log_rows(entries: list[dict[str, Any]]) -> list[list[str]]:
    return [[e["time"][11:], e["label"], e.get("tool", ""), e["summary"]] for e in entries]


def _edit_view(video_id: str) -> tuple[list[list[Any]], list[str], list[str]]:
    """최신 편집 결정 목록 표, 내보낸 파일 목록, 미리보기 선택지."""
    path = latest_edit(video_id)
    if path is None:
        return [], [], []
    edit = read_json(path)
    rows = [[c["order"], _t(c["start"]), _t(c["end"]), round(c["end"] - c["start"], 1),
             c["marker"]["name"], c["reason"]] for c in edit["clips"]]
    exp = cache_dir(video_id) / "exports" / path.stem
    files = [str(p) for p in sorted(exp.glob("*"))] if exp.exists() else []
    choices = [f"클립 {c['order']} | {c['start']:.2f}-{c['end']:.2f}" for c in edit["clips"]]
    return rows, files, choices


def _download_updates(files: list[str]) -> list[Any]:
    """내보낸 파일 목록 → 다운로드 버튼 3개(otio, srt, edl)의 갱신값. 파일이 없으면 버튼을 비활성화한다."""
    by_name = {Path(f).name: f for f in files}
    return [gr.DownloadButton(value=by_name.get(name), interactive=name in by_name) for name, _ in DOWNLOADS]


def chat(message: str, history: list[dict[str, Any]], state: dict[str, Any]):
    """출력: 대화, 판단 로그, 편집 결과 표, 다운로드 버튼 3개, 미리보기 선택지, 상태, 메시지 칸, 왼쪽 탭, 오른쪽 탭."""
    vid = state.get("video_id")
    keep = gr.update()
    dl_keep = [keep] * len(DOWNLOADS)
    if not message.strip():
        yield history, keep, keep, *dl_keep, keep, state, "", keep, keep
        return
    if not vid:
        history = history + [{"role": "user", "content": message},
                             {"role": "assistant", "content": "먼저 왼쪽에서 영상을 선택하고 [분석]을 눌러 주세요."}]
        yield history, keep, keep, *dl_keep, keep, state, "", keep, keep
        return

    q: queue.Queue = queue.Queue()
    agent: EditAgent | None = state.get("agent")
    if agent is None or agent.video_id != vid:
        agent = _new_agent(vid, q)
        state = {**state, "agent": agent, "log": []}
    else:
        agent.log.on_entry = q.put
    log: list[dict[str, Any]] = list(state.get("log", []))

    history = history + [{"role": "user", "content": message}]
    edit_before = latest_edit(vid)
    # 작업을 시작하면 오른쪽을 판단 로그 탭으로 돌려 진행 과정을 보여준다
    yield (history + [{"role": "assistant", "content": "⏳ 작업 중..."}], _log_rows(log),
           keep, *dl_keep, keep, state, "", keep, gr.Tabs(selected="log"))
    result: dict[str, AgentReply] = {}
    worker = threading.Thread(target=lambda: result.setdefault("reply", agent.send(message)), daemon=True)
    worker.start()

    # 에이전트가 일하는 동안 판단 로그를 실시간으로 갱신
    while worker.is_alive() or not q.empty():
        try:
            log.append(q.get(timeout=0.3))
            yield (history + [{"role": "assistant", "content": "⏳ 작업 중..."}], _log_rows(log),
                   keep, *dl_keep, keep, state, "", keep, keep)
        except queue.Empty:
            continue

    reply = result.get("reply") or AgentReply("응답을 받지 못했습니다.")
    text = reply.text or ""
    preview_choices: list[str] = []
    if reply.questions:
        qs = "\n".join(f"**{i}. [{_t(x['start'])} ~ {_t(x['end'])}]** {x['summary']}\n   - 고민되는 이유: {x['why_unsure']}"
                       for i, x in enumerate(reply.questions, start=1))
        text = (text + "\n\n" if text else "") + f"**질문**\n{qs}\n\n왼쪽에서 구간을 미리보고 답해 주세요."
        preview_choices = [f"질문 {i} | {x['start']:.2f}-{x['end']:.2f}" for i, x in enumerate(reply.questions, 1)]
    history = history + [{"role": "assistant", "content": text or "(응답 없음)"}]

    rows, files, clip_choices = _edit_view(vid)
    choices = preview_choices + clip_choices
    state = {**state, "log": log}
    # 질문이 있으면 왼쪽을 구간 미리보기 탭으로, 이번 대화에서 새 편집이 만들어졌으면 오른쪽을 편집 결과 탭으로 전환
    left_tab = gr.Tabs(selected="preview") if preview_choices else keep
    right_tab = gr.Tabs(selected="result") if latest_edit(vid) != edit_before else keep
    yield (history, _log_rows(log), rows, *_download_updates(files),
           gr.update(choices=choices, value=choices[0] if preview_choices else None), state, "",
           left_tab, right_tab)


def preview(choice: str | None, state: dict[str, Any]) -> Any:
    vid = state.get("video_id")
    if not choice or not vid:
        return None
    start, end = (float(x) for x in choice.split("|")[1].strip().split("-"))
    return str(make_preview(vid, start, end))


def reset(state: dict[str, Any]):
    return ([], [], [], *_download_updates([]), gr.update(choices=[], value=None),
            {**state, "agent": None, "log": []}, gr.Tabs(selected="log"))


def analyzed_videos() -> list[str]:
    root = project_path(load_config()["paths"]["cache_dir"])
    out = []
    for meta_path in sorted(root.glob(f"*/{META_FILE}")) if root.exists() else []:
        m = read_json(meta_path)
        out.append(f"{Path(m['source_path']).name} | {m['video_id']}")
    return out


def select_analyzed(choice: str | None, state: dict[str, Any]):
    """분석된 영상을 고르면 그 영상의 최근 편집 결과(표, 다운로드 버튼, 클립 미리보기)를 불러온다.
    출력: 진행 상황, 상태, 편집 결과 표, 다운로드 버튼 3개, 미리보기 선택지, 오른쪽 탭."""
    keep = gr.update()
    if not choice:
        return keep, state, keep, *[keep] * len(DOWNLOADS), keep, keep
    vid = choice.split("|")[1].strip()
    state = {**state, "video_id": vid, "agent": None}
    msg = f"분석된 영상 선택: {choice}\n"
    rows, files, clip_choices = _edit_view(vid)
    path = latest_edit(vid)
    if path is None:
        msg += "아직 이 영상으로 만든 편집이 없습니다.\n오른쪽 채팅에 편집 방향을 말해 주세요."
        right_tab = keep
    else:
        edit = read_json(path)
        msg += (f"최근 편집 결과를 불러왔습니다 ({edit.get('created_at', path.stem)}, 클립 {len(rows)}개, "
                f"총 {_t(edit.get('total_duration', 0.0))}).\n"
                + ("" if files else "이 편집은 아직 내보내지 않았습니다.\n")
                + "새로 편집하려면 오른쪽 채팅에 편집 방향을 말해 주세요.")
        right_tab = gr.Tabs(selected="result")
    return (msg, state, rows, *_download_updates(files), gr.update(choices=clip_choices, value=None), right_tab)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="바이브컷 VibeCut", fill_height=True) as app:
        state = gr.State({})
        gr.Markdown("## 🎬 바이브컷 — 말로 하는 게임 하이라이트 편집\n"
                    "영상을 분석하고, 원하는 편집 방향을 말하면 에이전트가 컷 구성 초안을 만들어 다빈치 리졸브로 내보냅니다.")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                gr.Markdown("### 1. 영상")
                with gr.Tabs(elem_id="left-tabs") as left_tabs:
                    with gr.Tab("새 영상 분석", id="new", elem_classes="left-tab"):
                        video_dd = gr.Dropdown(choices=list_videos(), label="data/ 폴더의 영상", interactive=True)
                        upload = gr.File(label="또는 영상 업로드 (data/로 복사됨)", file_types=["video"],
                                         type="filepath", elem_id="upload-box")
                        analyze_btn = gr.Button("분석", variant="primary")
                    with gr.Tab("분석된 영상", id="analyzed", elem_classes="left-tab"):
                        analyzed_dd = gr.Dropdown(choices=analyzed_videos(), value=None, label="이미 분석한 영상",
                                                  interactive=True)
                    with gr.Tab("구간 미리보기", id="preview", elem_classes="left-tab"):
                        preview_dd = gr.Dropdown(choices=[], label="질문 구간 또는 편집 클립", interactive=True)
                        video = gr.Video(label="미리보기", interactive=False, elem_id="preview-video")
                status = gr.Textbox(label="진행 상황", lines=8, interactive=False, elem_id="status-box")
            with gr.Column(scale=4):
                gr.Markdown("### 2. 편집 에이전트")
                chatbot = gr.Chatbot(label="대화", elem_id="chatbot")  # 높이는 CSS에서 화면 높이에 맞춘다
                msg = gr.Textbox(placeholder="예: 10분짜리로, 반응 큰 장면 위주로 만들어줘 / 질문에 대한 답 (Enter로 전송)",
                                 label="메시지", lines=1)
                with gr.Row():
                    send_btn = gr.Button("보내기", variant="primary")
                    reset_btn = gr.Button("새 대화")
            with gr.Column(scale=4):
                gr.Markdown("### 3. 판단 로그 · 편집 결과")
                with gr.Tabs(elem_id="right-tabs") as right_tabs:
                    with gr.Tab("판단 로그", id="log"):
                        log_df = gr.Dataframe(headers=LOG_HEADERS, wrap=True, interactive=False,
                                              column_widths=["16%", "16%", "18%", "50%"], max_height=TABLE_MAX_H,
                                              elem_id="log-table")
                    with gr.Tab("편집 결과", id="result"):
                        clips_df = gr.Dataframe(headers=CLIP_HEADERS, wrap=True, interactive=False,
                                                max_height=TABLE_MAX_H, elem_id="clips-table")
                        # 다빈치 리졸브용 파일: 종류별 다운로드 버튼을 가로로 나란히 (내보내기 전에는 비활성)
                        with gr.Row(elem_id="downloads"):
                            downloads = [gr.DownloadButton(f"{label}\n{name}", interactive=False, size="md",
                                                           variant="primary" if name.endswith(".otio") else "secondary")
                                         for name, label in DOWNLOADS]

        upload.upload(save_upload, upload, video_dd)
        analyze_btn.click(analyze, [video_dd, state], [status, state]).then(
            lambda: gr.update(choices=analyzed_videos()), None, analyzed_dd)
        analyzed_dd.change(select_analyzed, [analyzed_dd, state],
                           [status, state, clips_df, *downloads, preview_dd, right_tabs])
        outputs = [chatbot, log_df, clips_df, *downloads, preview_dd, state, msg, left_tabs, right_tabs]
        send_btn.click(chat, [msg, chatbot, state], outputs)
        msg.submit(chat, [msg, chatbot, state], outputs)
        reset_btn.click(reset, state, [chatbot, log_df, clips_df, *downloads, preview_dd, state, right_tabs])
        preview_dd.change(preview, [preview_dd, state], video)
    return app


# 화면 한 장에 모두 들어오고 세 열의 아래 끝이 같은 선(화면 아래)에 오도록, 늘어나는 칸의 높이를
# "화면 높이(100vh) - 그 칸 위아래에 있는 다른 요소들의 높이"로 정한다. 작은 화면에서는 최소 높이를 지키고 페이지가 스크롤된다.
# 표·진행 상황은 내용이 넘쳐도 칸을 늘리지 않고 칸 안에서 스크롤한다 (Gradio 자동 높이 조절보다 우선).
TABLE_MAX_H = 4000  # 표 높이는 CSS가 정하므로 Gradio의 최대 높이 제한은 사실상 끈다


def _fit(offset_px: int, min_px: int) -> str:
    return f"max({min_px}px, calc(100vh - {offset_px}px))"


CSS = f"""
#chatbot {{ height: {_fit(320, 300)} !important; max-height: none !important; }}
#log-table .table-wrap, #log-table .virtual-table-viewport {{
    height: {_fit(232, 200)} !important; max-height: {_fit(232, 200)} !important; }}
#clips-table .table-wrap, #clips-table .virtual-table-viewport {{
    height: {_fit(297, 150)} !important; max-height: {_fit(297, 150)} !important; }}
#downloads button {{ white-space: pre-line; line-height: 1.3; }}
/* 왼쪽 탭 세 개의 높이를 같게 해서, 어느 탭을 보든 진행 상황 칸 위치가 같도록 한다 */
.left-tab {{ height: 336px; }}
#upload-box {{ height: 170px !important; min-height: 0 !important; }}
#upload-box .upload-container {{ height: 100%; }}
#preview-video {{ height: 226px !important; }}
#status-box textarea {{ height: {_fit(608, 120)} !important; overflow-y: auto !important; }}
/* 아래쪽 Gradio 안내 줄을 숨겨 페이지 스크롤이 생기지 않게 한다 */
footer {{ display: none !important; }}
"""


def launch(port: int = 7860) -> None:
    build_app().launch(server_port=port, allowed_paths=[str(PROJECT_ROOT / "data")], theme=gr.themes.Soft(),
                       css=CSS)
