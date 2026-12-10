import os
import json
import re
import sqlite3
import base64
from io import BytesIO
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image
from groq import Groq

# -------------------- App configuration --------------------
st.set_page_config(
    page_title="My Vocabulary Notebook",
    page_icon="📚",
    layout="wide",
)

DB_PATH = "vocabulary.db"
TEXT_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "qwen/qwen3.8-27b"


# -------------------- Database --------------------
def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def initialize_database():
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vocabulary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                word TEXT NOT NULL UNIQUE COLLATE NOCASE,
                part_of_speech TEXT DEFAULT '',
                meaning TEXT NOT NULL,
                sentence_1 TEXT NOT NULL,
                sentence_2 TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def get_all_words():
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT id, word, part_of_speech, meaning, sentence_1, sentence_2, created_at "
            "FROM vocabulary ORDER BY word COLLATE NOCASE",
            conn,
        )


def save_word(item):
    word = item["word"].strip()
    if not word:
        return False, "Please enter a word."

    with get_connection() as conn:
        existing = conn.execute(
            "SELECT id FROM vocabulary WHERE word = ? COLLATE NOCASE", (word,)
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE vocabulary
                SET part_of_speech = ?, meaning = ?, sentence_1 = ?, sentence_2 = ?
                WHERE id = ?
                """,
                (
                    item.get("part_of_speech", ""),
                    item["meaning"],
                    item["sentence_1"],
                    item["sentence_2"],
                    existing[0],
                ),
            )
            conn.commit()
            return True, f"Updated '{word}'."

        conn.execute(
            """
            INSERT INTO vocabulary
            (word, part_of_speech, meaning, sentence_1, sentence_2, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                word,
                item.get("part_of_speech", ""),
                item["meaning"],
                item["sentence_1"],
                item["sentence_2"],
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ),
        )
        conn.commit()
    return True, f"Saved '{word}'."


def delete_word(word_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM vocabulary WHERE id = ?", (int(word_id),))
        conn.commit()


# -------------------- Groq helpers --------------------
def get_groq_client():
    api_key = None
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        pass
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def clean_json_response(content):
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    return json.loads(content)


def extract_words_from_image(client, uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    # Resize very large photos to keep requests manageable while retaining legibility.
    image.thumbnail((2200, 2200))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    data_url = f"data:image/jpeg;base64,{encoded}"

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an accurate assistant for reading handwritten English vocabulary notes. "
                    "Extract only vocabulary words or short vocabulary phrases written by the user. "
                    "Do not invent words. If a word is unclear, omit it rather than guessing. "
                    "Return valid JSON only, in this format: "
                    '{"words":["word one","word two"]}'
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Read this handwritten vocabulary page. Extract every clearly readable "
                            "English vocabulary word or short phrase. Ignore meanings, example sentences, "
                            "page numbers, and unrelated text. Preserve the spelling as written."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
        temperature=0.1,
        max_completion_tokens=2000,
        response_format={"type": "json_object"},
    )
    result = clean_json_response(response.choices[0].message.content)
    words = result.get("words", [])
    cleaned = []
    seen = set()
    for word in words:
        if isinstance(word, str):
            word = word.strip().strip(".,;:")
            key = word.casefold()
            if word and key not in seen:
                cleaned.append(word)
                seen.add(key)
    return cleaned


def generate_word_details(client, words):
    prompt = f"""
Create a beginner-friendly personal English vocabulary notebook entry for each word below.

For every word provide:
- word: the exact vocabulary word
- part_of_speech: for example noun, verb, adjective, or adverb
- meaning: a clear, simple English definition (one or two sentences)
- sentence_1: a natural, everyday example sentence
- sentence_2: a different natural example sentence, ideally in an academic or workplace context

Use simple, correct English. Do not use the word in a misleading way.
Return valid JSON only, with this structure:
{{
  "entries": [
    {{
      "word": "example",
      "part_of_speech": "noun",
      "meaning": "simple definition",
      "sentence_1": "First example.",
      "sentence_2": "Second example."
    }}
  ]
}}

Words:
{json.dumps(words, ensure_ascii=False)}
"""
    response = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a patient English vocabulary tutor. Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_completion_tokens=5000,
        response_format={"type": "json_object"},
    )
    result = clean_json_response(response.choices[0].message.content)
    entries = result.get("entries", [])
    # Only accept entries that contain all required fields.
    valid = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        required = ["word", "meaning", "sentence_1", "sentence_2"]
        if all(str(entry.get(k, "")).strip() for k in required):
            entry.setdefault("part_of_speech", "")
            valid.append(entry)
    return valid


# -------------------- UI --------------------
initialize_database()

st.title("📚 My Vocabulary Notebook")
st.caption("Save words, understand their meanings, and build your personal English vocabulary collection.")

client = get_groq_client()
if not client:
    st.warning(
        "Add your Groq API key to start using AI. See the setup instructions below the app."
    )

all_words = get_all_words()
total_words = len(all_words)
c1, c2 = st.columns(2)
c1.metric("Words saved", total_words)
c2.metric("Your notebook", "Personal vocabulary")

tab_add, tab_image, tab_library = st.tabs(
    ["✍️ Add words", "📷 Upload handwritten page", "📖 My dictionary"]
)

with tab_add:
    st.subheader("Add words manually")
    typed_words = st.text_area(
        "Enter one word per line (you can also separate words with commas)",
        placeholder="Meticulous\nResilient\nArticulate",
        height=130,
        key="typed_words",
    )
    if st.button("Generate meanings and save", type="primary", key="manual_save"):
        if not client:
            st.error("Please configure your Groq API key first.")
        else:
            words = [
                w.strip()
                for w in re.split(r"[\n,;]+", typed_words)
                if w.strip()
            ]
            # Remove duplicates while preserving order.
            words = list(dict.fromkeys(words))
            if not words:
                st.info("Please enter at least one word.")
            else:
                try:
                    with st.spinner(f"Preparing your entries for {len(words)} word(s)..."):
                        entries = generate_word_details(client, words)
                    if not entries:
                        st.error("The AI did not return usable entries. Please try again.")
                    else:
                        for entry in entries:
                            ok, message = save_word(entry)
                            if ok:
                                st.success(message)
                        missing = set(w.casefold() for w in words) - set(
                            e["word"].casefold() for e in entries
                        )
                        if missing:
                            st.warning("Could not generate entries for: " + ", ".join(sorted(missing)))
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")

with tab_image:
    st.subheader("Turn handwritten notes into vocabulary")
    st.write(
        "Upload a clear photo or scan of your handwritten vocabulary page. "
        "The AI will extract the words first so you can review and correct them."
    )
    uploaded_image = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
        key="handwriting_upload",
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded handwritten page", use_container_width=True)
        if st.button("Extract words from image", type="primary"):
            if not client:
                st.error("Please configure your Groq API key first.")
            else:
                try:
                    with st.spinner("Reading your handwriting..."):
                        extracted = extract_words_from_image(client, uploaded_image)
                    st.session_state["extracted_words"] = extracted
                    if extracted:
                        st.success(f"Found {len(extracted)} possible word(s). Review them below.")
                    else:
                        st.warning("No clear vocabulary words were detected. Try a sharper, well-lit image.")
                except Exception as exc:
                    st.error(f"Could not read this image: {exc}")

    if "extracted_words" in st.session_state:
        st.markdown("#### Review extracted words")
        st.caption("Edit the list before saving. Remove anything the AI read incorrectly.")
        edited_words = st.text_area(
            "One word per line",
            value="\n".join(st.session_state["extracted_words"]),
            height=180,
            key="edited_extracted_words",
        )
        if st.button("Generate meanings and save these words", type="primary"):
            if not client:
                st.error("Please configure your Groq API key first.")
            else:
                words = list(
                    dict.fromkeys(
                        w.strip()
                        for w in edited_words.splitlines()
                        if w.strip()
                    )
                )
                if not words:
                    st.info("There are no words to save.")
                else:
                    try:
                        with st.spinner("Creating your vocabulary entries..."):
                            entries = generate_word_details(client, words)
                        for entry in entries:
                            ok, message = save_word(entry)
                            if ok:
                                st.success(message)
                        if not entries:
                            st.error("No entries were generated. Please try again.")
                    except Exception as exc:
                        st.error(f"Something went wrong: {exc}")

with tab_library:
    st.subheader("Your saved vocabulary")
    library = get_all_words()
    if library.empty:
        st.info("Your dictionary is empty. Add your first word using the other tabs.")
    else:
        search = st.text_input("Search your words", placeholder="Search by word or meaning...")
        filtered = library
        if search.strip():
            mask = (
                library["word"].str.contains(search, case=False, na=False)
                | library["meaning"].str.contains(search, case=False, na=False)
            )
            filtered = library[mask]

        st.caption(f"Showing {len(filtered)} of {len(library)} saved words")
        for _, row in filtered.iterrows():
            with st.expander(f"**{row['word']}**  ·  {row['part_of_speech']}"):
                st.markdown(f"**Meaning:** {row['meaning']}")
                st.markdown(f"**Example 1:** {row['sentence_1']}")
                st.markdown(f"**Example 2:** {row['sentence_2']}")
                st.caption(f"Saved: {row['created_at']}")
                if st.button("Delete this word", key=f"delete_{row['id']}"):
                    delete_word(row["id"])
                    st.rerun()

        st.download_button(
            "Download my vocabulary as CSV",
            data=library.drop(columns=["id"]).to_csv(index=False).encode("utf-8-sig"),
            file_name="my_vocabulary.csv",
            mime="text/csv",
        )

st.divider()
with st.expander("⚙️ Setup and API key help"):
    st.markdown(
        """
        **1. Get a Groq API key**

        Create a key at [Groq Console](https://console.groq.com/keys).

        **2. Set your key**

        In the terminal, set the environment variable before starting the app:

        - Windows PowerShell:
          ```powershell
          $env:GROQ_API_KEY="your_api_key_here"
          ```
        - macOS/Linux:
          ```bash
          export GROQ_API_KEY="your_api_key_here"
          ```

        **3. Install packages and run**

        ```bash
        python req.py
        streamlit run app.py
        ```

        Your saved words are stored locally in `vocabulary.db` in the same folder.
        Keep that database file if you want to retain your notebook.
        """
    )

st.caption("AI-generated meanings and examples can occasionally contain errors. Check any wording you plan to use in formal work.")
