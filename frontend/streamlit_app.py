"""
Retroactive Director — Streamlit Frontend Cockpit
A unified, single-page dialogue editor with zero-shot voice cloning.
Backend: http://localhost:8000
"""
import streamlit as st
import requests
import pandas as pd
import json
import time
from pathlib import Path

BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Retroactive Director — Dialogue Editor",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Language Mapping ──────────────────────────────────────────────────
LANGUAGES_MAP = {
    "English (CosyVoice)": "en",
    "Telugu (Indic-F5)": "te",
    "Tamil (Indic-F5)": "ta",
    "Hindi (Indic-F5)": "hi",
    "Kannada (Indic-F5)": "kn",
    "Malayalam (Indic-F5)": "ml",
    "Marathi (Indic-F5)": "mr",
    "Gujarati (Indic-F5)": "gu",
    "Punjabi (Indic-F5)": "pa",
    "Bengali (Indic-F5)": "bn",
    "Assamese (Indic-F5)": "as",
    "Odia (Indic-F5)": "or",
}
LANGUAGES_LIST = list(LANGUAGES_MAP.keys())
LANGUAGES_REV = {v: k for k, v in LANGUAGES_MAP.items()}

# ─── Premium Glassmorphic Styles ───────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }

.app-header {
    background: linear-gradient(135deg, #09090b 0%, #1e1b4b 50%, #030712 100%);
    padding: 30px; border-radius: 16px;
    border: 1px solid rgba(99, 102, 241, 0.2);
    margin-bottom: 24px; text-align: center;
    box-shadow: 0 10px 30px rgba(99, 102, 241, 0.15);
}
.title-text {
    font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(135deg, #a5b4fc 0%, #c084fc 50%, #818cf8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 6px;
}
.subtitle-text { font-size: 1.05rem; color: #94a3b8; font-weight: 300; }

.glass-card {
    background: rgba(255, 255, 255, 0.02); backdrop-filter: blur(10px);
    border-radius: 14px; padding: 22px;
    border: 1px solid rgba(255, 255, 255, 0.05); margin-bottom: 20px;
    transition: all 0.3s ease;
}
.glass-card:hover {
    background: rgba(255, 255, 255, 0.04);
    border-color: rgba(99, 102, 241, 0.2);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
    transform: translateY(-1px);
}

.badge {
    background: rgba(99, 102, 241, 0.12); color: #a5b4fc;
    padding: 4px 10px; border-radius: 12px; font-size: 0.8rem;
    font-weight: 600; border: 1px solid rgba(99, 102, 241, 0.25);
    display: inline-block; margin-bottom: 6px;
}
.changed-badge {
    background: rgba(16, 185, 129, 0.12); color: #34d399;
    border-color: rgba(16, 185, 129, 0.3);
}
.spk-badge {
    background: rgba(192, 132, 252, 0.12); color: #d8b4fe;
    border-color: rgba(192, 132, 252, 0.3);
}

div.stButton > button:first-child {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
    color: white !important; border: none !important;
    border-radius: 8px !important; padding: 9px 20px !important;
    font-weight: 600 !important; transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
}
div.stButton > button:first-child:hover {
    transform: scale(1.01) !important;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.5) !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #09090b 0%, #030712 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

.orig-text-box {
    background: rgba(255, 255, 255, 0.03);
    padding: 10px 14px; border-radius: 8px;
    border-left: 3px solid rgba(255, 255, 255, 0.2);
    font-size: 0.9rem; color: #cbd5e1;
    min-height: 42px;
}
</style>
""", unsafe_allow_html=True)

# ─── Initialize Session State ──────────────────────────────────────────
_defaults = {
    "video_id": None,
    "filename": None,
    "video_path": None,
    "audio_path": None,
    "transcript": None,
    "sentences": None,
    "language": "en",
    "speakers": [],
    "render_output": None,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── Helper to fetch workspace details ───────────────────────────────
def restore_workspace(video_id: str):
    """Restore workspace parameters by query."""
    try:
        res = requests.get(f"{BACKEND_URL}/api/workspace/{video_id}", timeout=10)
        if res.status_code == 200:
            d = res.json()
            st.session_state.video_id = d["video_id"]
            st.session_state.filename = d["filename"]
            st.session_state.video_path = d["video_path"]
            st.session_state.audio_path = d["audio_path"]
            st.session_state.render_output = None
            
            # Fetch existing transcript if any
            t_res = requests.get(f"{BACKEND_URL}/api/transcript/{video_id}", timeout=10)
            if t_res.status_code == 200:
                td = t_res.json()
                st.session_state.transcript = td["words"]
                st.session_state.language = td.get("language", "en")
                
                # Check for cached speakers
                spk_res = requests.get(f"{BACKEND_URL}/api/speakers/{video_id}", timeout=10)
                if spk_res.status_code == 200:
                    spd = spk_res.json().get("speakers", {})
                    st.session_state.speakers = list(spd.keys())
                
                # Setup sentences
                raw_sentences = td.get("sentences", [])
                default_lang_name = LANGUAGES_REV.get(st.session_state.language, "English (CosyVoice)")
                sentences_list = []
                for s in raw_sentences:
                    s["original_speaker"] = s.get("original_speaker", s["speaker"])
                    s["target_language"] = s.get("target_language", default_lang_name)
                    sentences_list.append(s)
                st.session_state.sentences = sentences_list
                
                # Pre-populate session state widget values
                for s in sentences_list:
                    st.session_state[f"text_{s['id']}"] = s.get("edited_text", s["original_text"])
                    st.session_state[f"spk_{s['id']}"] = s.get("speaker", s["speaker"])
                    st.session_state[f"lang_{s['id']}"] = s.get("target_language", default_lang_name)
            else:
                st.session_state.transcript = None
                st.session_state.sentences = None
                st.session_state.speakers = []
            
            return True
        else:
            st.sidebar.error(f"Workspace not found: {res.text}")
            return False
    except Exception as e:
        st.sidebar.error(f"Restoration error: {e}")
        return False

# ─── Sidebar Dashboard ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:15px 0;'>
      <h2 style='color:#818cf8;font-weight:700;margin:0;'>🎬 Retroactive</h2>
      <p style='color:#4b5563;font-size:0.85rem;margin-top:2px;'>Unified Dialogue Replacer</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    
    # ── Workspace Loader ──
    st.subheader("🔗 Load Workspace ID")
    load_id = st.text_input("Enter video_id:", value="", placeholder="e.g. 54fc6be96361", label_visibility="collapsed")
    if st.button("🔄 Restore Session", use_container_width=True) and load_id.strip():
        with st.spinner("Restoring workspace ..."):
            if restore_workspace(load_id.strip()):
                st.toast("Workspace restored successfully!", icon="✅")
                st.rerun()

    st.markdown("---")

    if st.session_state.video_id:
        st.success(f"Active ID: `{st.session_state.video_id}`")
        st.info(f"📄 File: {st.session_state.filename}")
        
        st.markdown("---")
        if st.button("🔄 Reset Workspace", use_container_width=True):
            for k in _defaults:
                st.session_state[k] = _defaults[k]
            st.rerun()
    else:
        st.warning("No video loaded.")

    st.markdown("---")
    st.markdown("""<div style='font-size:0.75rem;color:#4b5563;'>
    <b>Offline Engines:</b><br>
    - Indic-F5 CFM (Indian TTS)<br>
    - CosyVoice (Intl TTS)<br>
    - Wav2Lip (CPU Sync)<br>
    - Faster-Whisper ASR
    </div>""", unsafe_allow_html=True)


# ─── Main Banner ────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <div class="title-text">Retroactive Director</div>
  <div class="subtitle-text">
    AI Zero-Shot Dialogue replacement dashboard with automatic speaker consistent voice cloning.
  </div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# STEP 1: Upload & Transcribe
# ════════════════════════════════════════════════════════════════════════
st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
st.subheader("📁 Step 1 — Upload Video & Run Transcription")
st.write("Upload video track. Audio is automatically extracted and diarized by Pyannote.")

uploaded = st.file_uploader("Upload video file:", type=["mp4","mov","avi","mkv","webm"], label_visibility="collapsed")
if uploaded and st.button("⚙️ Upload & Extract Audio"):
    with st.spinner("Processing video upload locally ..."):
        try:
            res = requests.post(f"{BACKEND_URL}/api/upload",
                                files={"file": (uploaded.name, uploaded.getvalue())}, timeout=120)
            if res.status_code == 200:
                d = res.json()
                st.session_state.video_id    = d["video_id"]
                st.session_state.filename    = uploaded.name
                st.session_state.video_path  = d["video_path"]
                st.session_state.audio_path  = d["audio_path"]
                st.session_state.transcript  = None
                st.session_state.sentences   = None
                st.session_state.speakers    = []
                st.session_state.render_output = None
                st.success(f"✅ Video Uploaded! ID: `{d['video_id']}`")
                st.rerun()
            else:
                st.error(f"Upload failed: {res.text}")
        except Exception as e:
            st.error(f"Connection error: {e}")

if st.session_state.video_id:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("🎬 Video Preview")
        ext = Path(st.session_state.filename).suffix
        st.video(f"{BACKEND_URL}/temp/{st.session_state.video_id}/original_video{ext}")
    with col2:
        st.subheader("🧠 Transcription & Alignment")
        if not st.session_state.transcript:
            if st.button("▶️ Start ASR & Diarization Engine"):
                with st.spinner("Running Whisper + Pyannote diarization (100% offline) …"):
                    try:
                        res = requests.post(
                            f"{BACKEND_URL}/api/transcript/{st.session_state.video_id}",
                            timeout=900)
                        if res.status_code == 200:
                            d = res.json()
                            st.session_state.transcript = d["words"]
                            st.session_state.language   = d.get("language", "en")
                            st.session_state.speakers   = sorted(list({w["speaker"] for w in d["words"]}))
                            
                            # Build sentences with defaults
                            raw_sentences = d.get("sentences", [])
                            default_lang_name = LANGUAGES_REV.get(st.session_state.language, "English (CosyVoice)")
                            sentences_list = []
                            for s in raw_sentences:
                                s["original_speaker"] = s.get("original_speaker", s["speaker"])
                                s["target_language"] = s.get("target_language", default_lang_name)
                                sentences_list.append(s)
                            st.session_state.sentences = sentences_list
                            
                            # Initialize session widgets
                            for s in sentences_list:
                                st.session_state[f"text_{s['id']}"] = s["original_text"]
                                st.session_state[f"spk_{s['id']}"] = s["speaker"]
                                st.session_state[f"lang_{s['id']}"] = default_lang_name
                            
                            st.success(f"✅ {len(d['words'])} words · {d['speaker_count']} speakers detected!")
                            st.rerun()
                        else:
                            st.error(f"Transcription failed: {res.text}")
                    except Exception as e:
                        st.error(f"Error: {e}")
        else:
            st.success(f"ASR complete. Detected main language: `{st.session_state.language.upper()}`")
            st.info(f"Registry holds {len(st.session_state.speakers)} active speakers.")
            for spk in st.session_state.speakers:
                st.markdown(f"<span class='badge spk-badge'>{spk}</span>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)


# ─── Step 2: Speaker Registry ───────────────────────────────────────────
if st.session_state.video_id and st.session_state.transcript:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("🔊 Step 2 — Speaker Voice References (Auto-Harvested)")
    st.write("Voice reference clips extracted automatically from high-confidence zones in the source track.")

    try:
        res = requests.get(f"{BACKEND_URL}/api/speakers/{st.session_state.video_id}", timeout=10)
        if res.status_code == 200:
            speakers_data = res.json().get("speakers", {})
            if not speakers_data:
                st.info("Generating speaker mappings...")
            else:
                spk_cols = st.columns(len(speakers_data))
                for i, (spk_id, info) in enumerate(speakers_data.items()):
                    with spk_cols[i % len(speakers_data)]:
                        st.markdown(f"<span class='badge spk-badge' style='font-size:0.9rem;padding:5px 14px;'>👤 {spk_id}</span>", unsafe_allow_html=True)
                        st.caption(f"📊 {info.get('word_count', 0)} words ({info.get('total_speech_duration', 0):.1f}s total)")
                        best_ref = f"{BACKEND_URL}/temp/{st.session_state.video_id}/refs/{spk_id}/best_ref.wav"
                        st.audio(best_ref)
        else:
            st.error(f"Failed to load speakers: {res.text}")
    except Exception as e:
        st.error(f"Error loading speaker references: {e}")
    st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# STEP 3: Custom Card-Based Transcript Editor (No Spreadsheet)
# ════════════════════════════════════════════════════════════════════════
if st.session_state.video_id and st.session_state.sentences:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("✏️ Step 3 — Transcript Dialogue Editor & Mapping")
    st.write("Edit dialogue text, assign speaker voices, and route targets to local cloning models in real-time.")

    sentences = st.session_state.sentences or []
    spk_list = st.session_state.speakers or ["SPEAKER_00"]
    default_lang_name = LANGUAGES_REV.get(st.session_state.language, "English (CosyVoice)")

    # ── Table Header ──
    h_col1, h_col2, h_col3, h_col4, h_col5 = st.columns([1, 2.5, 3.5, 1.5, 2])
    with h_col1: st.markdown("**Line / Timing**")
    with h_col2: st.markdown("**Original Dialogue**")
    with h_col3: st.markdown("**Edit Dialogue Text ✎**")
    with h_col4: st.markdown("**Speaker Voice 👤**")
    with h_col5: st.markdown("**Target Language 🌐**")
    st.markdown("<hr style='margin: 8px 0 16px 0; border:0; border-top:1px solid rgba(255,255,255,0.08);'>", unsafe_allow_html=True)

    # ── Dialogue Rows ──
    changed_rows = []
    
    for idx, s in enumerate(sentences):
        # Double check state initializations
        t_key = f"text_{s['id']}"
        s_key = f"spk_{s['id']}"
        l_key = f"lang_{s['id']}"
        
        if t_key not in st.session_state:
            st.session_state[t_key] = s.get("edited_text", s["original_text"])
        if s_key not in st.session_state:
            st.session_state[s_key] = s.get("speaker", s["speaker"])
        if l_key not in st.session_state:
            st.session_state[l_key] = s.get("target_language", default_lang_name)

        r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns([1, 2.5, 3.5, 1.5, 2])
        
        # Check changes relative to original state
        cur_text = st.session_state[t_key].strip()
        cur_spk = st.session_state[s_key]
        cur_lang = st.session_state[l_key]
        
        txt_changed = cur_text != s["original_text"].strip()
        spk_changed = cur_spk != s.get("original_speaker", s["speaker"])
        lang_changed = cur_lang != default_lang_name
        is_changed = txt_changed or spk_changed or lang_changed

        with r_col1:
            st.markdown(f"**Line {s['id']}**")
            st.caption(f"⏱️ {s['start']:.1f}s - {s['end']:.1f}s")
            if is_changed:
                st.markdown("<span class='badge changed-badge'>Edited</span>", unsafe_allow_html=True)
            else:
                st.markdown("<span class='badge'>Original</span>", unsafe_allow_html=True)

        with r_col2:
            st.markdown(f"<div class='orig-text-box'>{s['original_text']}</div>", unsafe_allow_html=True)

        with r_col3:
            st.text_input(
                f"Edit Text Line {s['id']}",
                key=t_key,
                label_visibility="collapsed"
            )

        with r_col4:
            st.selectbox(
                f"Speaker Line {s['id']}",
                options=spk_list,
                key=s_key,
                label_visibility="collapsed"
            )

        with r_col5:
            st.selectbox(
                f"Lang Line {s['id']}",
                options=LANGUAGES_LIST,
                key=l_key,
                label_visibility="collapsed"
            )

        # Accumulate changes dynamically
        if is_changed:
            lang_code = LANGUAGES_MAP[cur_lang]
            changed_rows.append({
                "start_word_id": s.get("start_word_id", s["word_ids"][0] if s.get("word_ids") else 0),
                "end_word_id":   s.get("end_word_id", s["word_ids"][-1] if s.get("word_ids") else 0),
                "new_text":      cur_text,
                "original_text": s["original_text"],
                "speaker":       cur_spk,
                "language":      lang_code,
                "sentence_id":   s["id"],
                "target_lang_display": cur_lang,
            })
        st.markdown("<hr style='margin: 8px 0; border:0; border-top:1px solid rgba(255,255,255,0.03);'>", unsafe_allow_html=True)

    # Save compile list in session state for Step 4 processing
    st.session_state.pending_edits = changed_rows
    
    if changed_rows:
        st.success(f"⚡ **{len(changed_rows)} line(s) modified.** They are compiled in real-time. Review changes in Step 4 below.")
    else:
        st.info("No edits detected. Modify any **Edit Dialogue Text** box above to begin.")
    st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# STEP 4: Process Dialogue Replacements
# ════════════════════════════════════════════════════════════════════════
if st.session_state.video_id and st.session_state.transcript:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("⚡ Step 4 — Queue & Process Edits")
    
    if not st.session_state.pending_edits:
        st.info("Your queue is currently empty. Edit any sentence in Step 3 above.")
    else:
        st.markdown(f"##### 📋 Active Edits Queue ({len(st.session_state.pending_edits)} lines)")
        q_df = pd.DataFrame([{
            "Sentence":  f"Line {e['sentence_id']}",
            "Speaker":   e.get("speaker", ""),
            "Original":  e.get("original_text", "")[:40],
            "New Dialogue":  e["new_text"][:50],
            "Cloning Target": e.get("target_lang_display", "English"),
        } for e in st.session_state.pending_edits])
        st.dataframe(q_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        enable_upscale = st.checkbox("✨ Enable Real-ESRGAN Face/Mouth Enhancement (Upscaling)", value=False, help="Enhance the lip-sync quality using Real-ESRGAN (runs offline-first)")
        st.markdown("---")
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("🚀 Process All Queue (Batch Pipeline)", type="primary"):
                ph = st.empty()
                ph.info(f"Synthesizing speech via CosyVoice/Indic-F5 & aligning Wav2Lip sync...")
                try:
                    payload = {
                        "video_id": st.session_state.video_id,
                        "edits": [
                            {
                                "start_word_id": e["start_word_id"],
                                "end_word_id": e["end_word_id"],
                                "new_text": e["new_text"],
                                "speaker": e.get("speaker"),
                                "language": e.get("language", "en"),
                                "upscale": enable_upscale
                            }
                            for e in st.session_state.pending_edits
                        ],
                    }
                    res = requests.post(f"{BACKEND_URL}/api/editor/batch-edit", json=payload, timeout=900)
                    if res.status_code == 200:
                        d = res.json()
                        ph.empty()
                        st.success(f"✅ Sync Batch complete! {d['edit_count']} edits synthesized.")
                        
                        # Reset modified states in session state to reflect database merge
                        for e in st.session_state.pending_edits:
                            s_id = e["sentence_id"]
                            for s in st.session_state.sentences:
                                if s["id"] == s_id:
                                    s["original_text"] = e["new_text"]
                                    s["edited_text"] = e["new_text"]
                                    s["speaker"] = e["speaker"]
                                    s["original_speaker"] = e["speaker"]
                                    s["target_language"] = e["target_lang_display"]
                                    s["changed"] = False
                                    
                        st.session_state.pending_edits = []
                        if d["video_path"]:
                            st.session_state.render_output = d["video_path"]
                        st.rerun()
                    else:
                        ph.empty()
                        st.error(f"Process failed: {res.text}")
                except Exception as e:
                    ph.empty()
                    st.error(f"Exception: {e}")
        with c2:
            if st.button("🧹 Reset All Edits", key="clear_all_edits"):
                for s in st.session_state.sentences:
                    st.session_state[f"text_{s['id']}"] = s["original_text"]
                    st.session_state[f"spk_{s['id']}"] = s.get("original_speaker", s["speaker"])
                    st.session_state[f"lang_{s['id']}"] = LANGUAGES_REV.get(st.session_state.language, "English (CosyVoice)")
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# STEP 5: Final Rendered Output Preview
# ════════════════════════════════════════════════════════════════════════
if st.session_state.video_id and st.session_state.render_output:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("🎬 Step 5 — Synced Output Video")
    st.write("Verify the side-by-side sync comparison below:")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📌 Original Video")
        ext = Path(st.session_state.filename).suffix
        st.video(f"{BACKEND_URL}/temp/{st.session_state.video_id}/original_video{ext}")
    with c2:
        st.markdown("##### 🔊 Edited & Sync Video")
        st.video(f"{BACKEND_URL}/{st.session_state.render_output}?t={time.time()}")

    st.markdown("---")
    st.download_button(
        "⬇&nbsp; Download Synced Output Video",
        data=requests.get(f"{BACKEND_URL}/{st.session_state.render_output}").content,
        file_name=Path(st.session_state.render_output).name,
        mime="video/mp4",
        use_container_width=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
