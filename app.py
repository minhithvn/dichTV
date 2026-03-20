import os
import io
import queue
import threading
import time
import wave
from typing import Optional

import av
import numpy as np
import streamlit as st
from openai import OpenAI
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

# ---------- Config ----------
st.set_page_config(page_title="Auto mic → Dịch sang tiếng Việt", page_icon="🎙️", layout="wide")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("Thiếu OPENAI_API_KEY. Đặt biến môi trường rồi chạy lại.")
    st.stop()
client = OpenAI(api_key=OPENAI_API_KEY)

RTC_CFG = RTCConfiguration({
    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}],
})

# ---------- Audio buffer & state ----------
if "pcm_queue" not in st.session_state:
    st.session_state.pcm_queue: "queue.Queue[bytes]" = queue.Queue()
if "last_result" not in st.session_state:
    st.session_state.last_result: Optional[dict] = None
if "worker_running" not in st.session_state:
    st.session_state.worker_running = False
if "stop_worker" not in st.session_state:
    st.session_state.stop_worker = False


class AudioProcessor:
    def __init__(self):
        self.sample_rate = 48000
        self.channels = 1

    def recv_audio(self, frame: av.AudioFrame) -> av.AudioFrame:
        pcm = frame.to_ndarray()
        # If stereo -> mono
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=0)
        pcm_int16 = pcm.astype(np.int16)
        st.session_state.pcm_queue.put(pcm_int16.tobytes())
        return frame


def _bytes_to_wav(raw_bytes: bytes, sample_rate: int = 48000, channels: int = 1) -> io.BytesIO:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_bytes)
    buf.seek(0)
    return buf


def transcribe_and_translate(raw_audio: bytes) -> dict:
    wav_file = _bytes_to_wav(raw_audio)
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=("audio.wav", wav_file, "audio/wav"),
        response_format="json",
    )
    text = transcript.text.strip()
    translation = client.responses.create(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": "Bạn là dịch giả. Dịch sang tiếng Việt, chỉ trả về bản dịch."},
            {"role": "user", "content": text},
        ],
    ).output_text.strip()
    return {
        "detected_language": getattr(transcript, "language", "N/A"),
        "transcript": text,
        "translation": translation,
    }


def worker_loop(sample_rate: int = 48000):
    """Background thread: every chunk_seconds of audio -> transcribe & translate."""
    bytes_per_second = sample_rate * 2  # int16 mono
    buf = bytearray()
    while not st.session_state.stop_worker:
        chunk_seconds = st.session_state.get("chunk_seconds", 2)
        try:
            chunk = st.session_state.pcm_queue.get(timeout=0.5)
            buf.extend(chunk)
        except queue.Empty:
            chunk = None
        if len(buf) >= bytes_per_second * chunk_seconds:
            raw = bytes(buf)
            buf.clear()
            try:
                result = transcribe_and_translate(raw)
                st.session_state.last_result = result
            except Exception as e:
                st.session_state.last_result = {"error": str(e)}
        time.sleep(0.01)


st.title("🎙️ Tự động thu âm và dịch sang tiếng Việt")
st.markdown("Cho phép quyền mic khi trình duyệt hỏi. Ứng dụng sẽ tự thu và dịch theo từng đoạn ngắn.")

chunk_seconds = st.slider("Độ dài mỗi đoạn (giây)", 1, 8, 2)
st.session_state.chunk_seconds = chunk_seconds

col_status, col_result = st.columns([1, 2])

with col_status:
    st.subheader("Trạng thái mic")
    ctx = webrtc_streamer(
        key="auto-translator",
        mode=WebRtcMode.SENDONLY,
        audio_receiver_size=256,
        rtc_configuration=RTC_CFG,
        media_stream_constraints={"audio": True, "video": False},
        audio_processor_factory=AudioProcessor,
    )
    if ctx.state.playing:
        st.success("Mic đang chạy. Đang tự động thu âm...")
    else:
        st.info("Đang chờ bật mic...")

    # Auto-click start button after render (needs user gesture the first time for permission)
    st.markdown(
        """
        <script>
        // cố gắng tự bấm nút Start khi nút xuất hiện
        const tryClick = () => {
          const btns = Array.from(document.querySelectorAll('button'));
          const startBtn = btns.find(b => b.textContent.trim().toLowerCase() === 'start');
          if (startBtn) startBtn.click();
        };
        setTimeout(tryClick, 500);
        setInterval(tryClick, 2000);
        </script>
        """,
        unsafe_allow_html=True,
    )

with col_result:
    st.subheader("Kết quả mới nhất (mỗi ~5 giây)")
    placeholder = st.empty()

# Start worker once context is ready
if ctx and ctx.state.playing and not st.session_state.worker_running:
    st.session_state.stop_worker = False
    threading.Thread(target=worker_loop, daemon=True).start()
    st.session_state.worker_running = True

# Stop worker when user stops
if ctx and not ctx.state.playing and st.session_state.worker_running:
    st.session_state.stop_worker = True
    st.session_state.worker_running = False

# Display result
if st.session_state.last_result:
    res = st.session_state.last_result
    if "error" in res:
        placeholder.error(f"Lỗi: {res['error']}")
    else:
        placeholder.success("Đã dịch")
        placeholder.markdown(f"**Ngôn ngữ phát hiện:** {res['detected_language']}")
        placeholder.markdown("**Bản gốc:**\n" + res["transcript"])
        placeholder.markdown("**Dịch sang tiếng Việt:**\n" + res["translation"])
else:
    placeholder.info("Chưa có dữ liệu. Cho phép mic và nói thử.")
