"""
Ndebele Studio — générateur d'images par IA (Stable Diffusion 1.5 + LoRA).

Lancement :  streamlit run app.py
Le thème (couleurs, widgets natifs) est défini dans .streamlit/config.toml.
"""

import os
import time
from io import BytesIO

import streamlit as st
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_PATH = "./lora-ndebele-sd15"
TRIGGER = "sks ndebele"

ASPECTS = {
    "Carré · 512 × 512": (512, 512),
    "Portrait · 512 × 768": (512, 768),
    "Paysage · 768 × 512": (768, 512),
}

EXAMPLE_PROMPTS = [
    "a peaceful village at sunset, geometric wall patterns",
    "a majestic lion, bold symmetric shapes",
    "an elephant beside acacia trees, clean lines",
    "a modern city skyline with tribal patterns",
]

# Emblème décoratif (style Ndebele) réutilisé comme état vide de l'aperçu.
ART_SVG = """
<svg viewBox="0 0 400 400" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet" style="width:100%;height:auto;display:block">
  <rect width="400" height="400" fill="#FBFBF9"/>
  <rect x="10" y="10" width="380" height="380" fill="none" stroke="#111827" stroke-width="6"/>
  <g stroke="#111827" stroke-width="4" stroke-linejoin="round">
    <polygon points="30,40 120,40 75,95" fill="#E8543F"/>
    <polygon points="120,40 210,40 165,95" fill="#F2B705"/>
    <polygon points="210,40 300,40 255,95" fill="#2D6CDF"/>
    <polygon points="300,40 370,40 335,95" fill="#2F9E68"/>
  </g>
  <g stroke="#111827" stroke-width="4" stroke-linejoin="round">
    <polygon points="30,360 120,360 75,305" fill="#2F9E68"/>
    <polygon points="120,360 210,360 165,305" fill="#2D6CDF"/>
    <polygon points="210,360 300,360 255,305" fill="#F2B705"/>
    <polygon points="300,360 370,360 335,305" fill="#E8543F"/>
  </g>
  <g stroke="#111827" stroke-width="4" stroke-linejoin="round">
    <polygon points="200,120 285,200 200,280 115,200" fill="#E8543F"/>
    <polygon points="200,145 258,200 200,255 142,200" fill="#F2B705"/>
    <polygon points="200,168 232,200 200,232 168,200" fill="#2D6CDF"/>
  </g>
  <g stroke="#111827" stroke-width="4">
    <rect x="30" y="140" width="40" height="40" fill="#2D6CDF"/>
    <rect x="330" y="140" width="40" height="40" fill="#E8543F"/>
    <rect x="30" y="220" width="40" height="40" fill="#F2B705"/>
    <rect x="330" y="220" width="40" height="40" fill="#2F9E68"/>
  </g>
</svg>
"""

st.set_page_config(
    page_title="Ndebele Studio",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Style (CSS) — thème clair, sobre, professionnel
# -----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, textarea, input, button, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp { background: #F6F7F9; color: #0F172A; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.1rem 2.5rem 3rem 2.5rem; max-width: 100%; }

/* ---- Barre de navigation ---- */
.nav {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.5rem 0 1rem 0; border-bottom: 1px solid #E6E8EC; margin-bottom: 1.6rem;
}
.brand { display: flex; align-items: center; gap: 0.6rem; }
.brand .logo {
    width: 30px; height: 30px; border-radius: 8px;
    background: linear-gradient(135deg, #E8543F, #F2B705);
    box-shadow: 0 2px 6px rgba(232,84,63,0.30);
}
.brand .name { font-weight: 700; font-size: 1.02rem; color: #0F172A; letter-spacing: -0.01em; }
.nav .right { color: #667085; font-size: 0.85rem; font-weight: 500; }

/* ---- En-tête ---- */
.headrow { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; margin-bottom: 1.4rem; }
.title { font-weight: 700; font-size: 1.85rem; letter-spacing: -0.02em; margin: 0; color: #0F172A; }
.subtitle { color: #667085; font-size: 1rem; margin: 0.35rem 0 0 0; max-width: 560px; }

/* ---- Badge d'état ---- */
.badge {
    display: inline-flex; align-items: center; gap: 0.45rem; white-space: nowrap;
    padding: 0.34rem 0.7rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
    color: #344054; background: #FFFFFF; border: 1px solid #E6E8EC;
}
.badge .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.badge.gpu .dot { background: #12B76A; }
.badge.cpu .dot { background: #F2B705; }

/* ---- Libellés de section ---- */
.label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: #667085; margin: 0.1rem 0 0.7rem 0;
}

/* ---- Cartes ---- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF; border: 1px solid #E6E8EC; border-radius: 16px;
    box-shadow: 0 1px 3px rgba(16,24,40,0.06), 0 1px 2px rgba(16,24,40,0.04);
    padding: 1.5rem 1.7rem;
}
[data-testid="stVerticalBlockBorderWrapper"] > div:first-child { padding: 0 !important; }

/* ---- Boutons ---- */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px; font-weight: 600; padding: 0.5rem 1rem;
    background: #FFFFFF; color: #111827; border: 1px solid #D9DCE3;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #F6F7F9; border-color: #CBD0D9;
}
.stButton > button[kind="primary"] {
    background: #111827; color: #FFFFFF; border: 0; font-weight: 600;
    box-shadow: 0 1px 2px rgba(16,24,40,0.18);
}
.stButton > button[kind="primary"]:hover { background: #1F2937; }

/* ---- Champs de saisie ---- */
.stTextArea textarea, .stTextInput input {
    background: #FFFFFF !important; color: #0F172A !important;
    border: 1px solid #D9DCE3 !important; border-radius: 10px !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: #E8543F !important; box-shadow: 0 0 0 3px rgba(232,84,63,0.12) !important;
}
.stTextArea textarea::placeholder { color: #98A2B3 !important; }

/* ---- Expander (options avancées) ---- */
[data-testid="stExpander"] { border: 1px solid #E6E8EC !important; border-radius: 12px !important; background: #FFFFFF; }
[data-testid="stExpander"] summary { color: #344054; font-weight: 600; }

/* ---- Légendes & textes secondaires ---- */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #667085 !important; }
.note { font-size: 0.86rem; color: #667085; line-height: 1.5; text-align: center; }
.note code { color: #B23A24; background: #FCEDE9; padding: 0.05rem 0.35rem; border-radius: 5px; }
.meta { font-size: 0.8rem; color: #667085; margin: 0.6rem 0 0.2rem 0; }
.canvas-empty { padding: 0.5rem 1rem 0.2rem 1rem; }
.canvas-empty .frame { max-width: 340px; margin: 0.2rem auto 0.6rem auto; }

/* ---- Pied de page ---- */
.footer {
    margin-top: 2.4rem; padding-top: 1.1rem; border-top: 1px solid #E6E8EC; color: #667085;
    font-size: 0.82rem; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
}
.footer b { color: #344054; font-weight: 600; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Chargement du pipeline (mis en cache)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_pipeline():
    if not os.path.isdir(LORA_PATH):
        return None, None, f"Dossier LoRA introuvable : {LORA_PATH}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            MODEL_ID, torch_dtype=dtype, safety_checker=None
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)
        pipe.load_lora_weights(LORA_PATH)
        pipe.set_progress_bar_config(disable=True)
        if device == "cuda":
            pipe.enable_attention_slicing()
    except Exception as e:  # noqa: BLE001
        return None, None, str(e)
    return pipe, device, None


# -----------------------------------------------------------------------------
# État de session
# -----------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "prompt" not in st.session_state:
    st.session_state.prompt = EXAMPLE_PROMPTS[0]


def use_example(text: str):
    st.session_state.prompt = text


# -----------------------------------------------------------------------------
# Navigation
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="nav">
      <div class="brand"><div class="logo"></div><div class="name">Ndebele Studio</div></div>
      <div class="right">Générateur d'art par IA</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Chargement du modèle et des poids LoRA…"):
    pipe, device, load_err = load_pipeline()

if load_err:
    st.error(f"Impossible de charger le modèle : {load_err}")
    st.stop()

badge = ('<span class="badge gpu"><span class="dot"></span>GPU actif</span>' if device == "cuda"
         else '<span class="badge cpu"><span class="dot"></span>Mode CPU — génération lente</span>')

st.markdown(
    f"""
    <div class="headrow">
      <div>
        <h1 class="title">Créez des œuvres dans le style Ndebele</h1>
        <p class="subtitle">Décrivez une scène ; le modèle la réinterprète dans l'esthétique
        géométrique de l'art mural Ndebele.</p>
      </div>
      <div>{badge}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Disposition principale : composition (gauche) + aperçu (droite)
# -----------------------------------------------------------------------------
left, right = st.columns([1, 1.15], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="label">Prompt</div>', unsafe_allow_html=True)
        st.caption("Exemples — cliquez pour remplir le champ")
        ex_cols = st.columns(2)
        for i, ex in enumerate(EXAMPLE_PROMPTS):
            lbl = ex if len(ex) < 34 else ex[:31] + "…"
            ex_cols[i % 2].button(lbl, key=f"ex_{i}", on_click=use_example,
                                  args=(ex,), use_container_width=True)

        st.text_area("Prompt", key="prompt", height=110, label_visibility="collapsed",
                     placeholder="Décrivez votre scène…")

        st.markdown('<div class="label" style="margin-top:0.9rem;">Réglages</div>',
                    unsafe_allow_html=True)
        aspect = st.selectbox("Format", list(ASPECTS.keys()), index=0)
        lora_scale = st.slider("Force du style", 0.0, 1.5, 0.75, 0.05,
                               help="0 = modèle de base, 1 = style à 100 %. 0,6–0,9 rend souvent le mieux.")

        with st.expander("Options avancées"):
            num_steps = st.slider("Nombre d'étapes", 15, 50, 30, 1)
            guidance_scale = st.slider("Fidélité au prompt (CFG)", 1.0, 15.0, 7.5, 0.5)
            use_random_seed = st.checkbox("Graine aléatoire", value=True)
            if use_random_seed:
                seed = int(torch.randint(0, 1_000_000, (1,)).item())
                st.caption(f"Graine tirée : {seed}")
            else:
                seed = int(st.number_input("Graine fixe", value=42, step=1))
            auto_token = st.checkbox("Ajouter le style Ndebele automatiquement", value=True)

        generate = st.button("Générer l'image", type="primary", use_container_width=True)

with right:
    result_slot = st.container(border=True)
    with result_slot:
        st.markdown('<div class="label">Aperçu</div>', unsafe_allow_html=True)
        preview = st.empty()
        preview.markdown(
            f'<div class="canvas-empty"><div class="frame">{ART_SVG}</div>'
            '<p class="note">Exemple de style — lancez une génération pour créer la vôtre.</p></div>',
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# Génération
# -----------------------------------------------------------------------------
if generate:
    prompt = st.session_state.prompt.strip()
    if not prompt:
        st.warning("Veuillez saisir une description.")
        st.stop()
    if auto_token and TRIGGER not in prompt.lower():
        prompt = f"{prompt}, in {TRIGGER} art style"

    width, height = ASPECTS[aspect]
    with st.spinner("Génération en cours…"):
        t0 = time.time()
        generator = torch.Generator(device).manual_seed(seed)
        image = pipe(
            prompt=prompt,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            cross_attention_kwargs={"scale": lora_scale},
            generator=generator,
        ).images[0]
        elapsed = time.time() - t0

    buf = BytesIO()
    image.save(buf, format="PNG")
    png = buf.getvalue()

    st.session_state.history.insert(0, {"png": png, "prompt": prompt, "seed": seed})
    st.session_state.history = st.session_state.history[:12]

    with result_slot:
        preview.empty()
        st.image(png, use_container_width=True)
        st.markdown(
            f'<p class="meta">{width}×{height} · {num_steps} pas · '
            f'style {lora_scale:.2f} · graine {seed} · {elapsed:.1f}s</p>',
            unsafe_allow_html=True,
        )
        st.download_button("Télécharger (PNG)", data=png, file_name=f"ndebele_{seed}.png",
                           mime="image/png", use_container_width=True, key=f"dl_main_{seed}")

# -----------------------------------------------------------------------------
# Galerie d'historique (session)
# -----------------------------------------------------------------------------
if st.session_state.history:
    st.markdown('<div class="label" style="margin-top:1.8rem;">Générations récentes</div>',
                unsafe_allow_html=True)
    cols = st.columns(4)
    for idx, item in enumerate(st.session_state.history[:8]):
        with cols[idx % 4]:
            st.image(item["png"], use_container_width=True)
            short = item["prompt"] if len(item["prompt"]) < 52 else item["prompt"][:49] + "…"
            st.caption(short)
            st.download_button("Télécharger", data=item["png"], file_name=f"ndebele_{item['seed']}.png",
                               mime="image/png", key=f"dl_hist_{idx}_{item['seed']}",
                               use_container_width=True)
    if st.button("Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

# -----------------------------------------------------------------------------
# Pied de page
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="footer">'
    '<span>Ndebele Studio — projet fine-tuning Stable Diffusion</span>'
    '<span><b>Ousmane Faye</b> · <b>Rokhaya Dieng</b> · <b>Babou Gaye</b></span>'
    '</div>',
    unsafe_allow_html=True,
)