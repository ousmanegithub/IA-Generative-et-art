"""
Ndebele Art Studio — générateur d'images par IA (Stable Diffusion 1.5 + LoRA).

Lancement :  streamlit run app.py
Le thème (couleurs, widgets) est défini dans .streamlit/config.toml.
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
TRIGGER = "sks ndebele"  # token déclencheur appris pendant le fine-tuning

ASPECTS = {
    "Carré · 512×512": (512, 512),
    "Portrait · 512×768": (512, 768),
    "Paysage · 768×512": (768, 512),
}

EXAMPLE_PROMPTS = [
    "a peaceful village at sunset, vibrant geometric wall patterns",
    "a majestic lion, bold symmetric shapes and bright colors",
    "an elephant beside acacia trees, clean geometric lines",
    "a modern city skyline reimagined with tribal patterns",
]

st.set_page_config(
    page_title="Ndebele Art Studio",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Style (CSS)
# -----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, textarea, input, button {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp {
    background:
      radial-gradient(1200px 500px at 15% -10%, rgba(232,84,63,.10), transparent 60%),
      radial-gradient(1000px 500px at 100% 0%, rgba(51,161,253,.10), transparent 55%),
      #0E1117;
}
/* Masquer le chrome Streamlit pour un rendu application */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px;}

/* En-tête */
.hero {margin: 0 0 1.2rem 0;}
.hero .bar {
    height: 6px; width: 100%; border-radius: 999px; margin-bottom: 1.1rem;
    background: linear-gradient(90deg,#E8543F,#F2B705,#33A1FD,#3DDC84,#E8543F);
    background-size: 200% 100%;
}
.hero h1 {
    font-family: 'Poppins', sans-serif; font-weight: 800; font-size: 2.35rem;
    letter-spacing:-.5px; margin: 0; color: #F3F4F8;
}
.hero h1 span {
    background: linear-gradient(90deg,#F2B705,#E8543F);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p {color:#98A0B3; font-size:1.02rem; margin:.35rem 0 0 0;}

/* Badges */
.badge {display:inline-flex; align-items:center; gap:.4rem; padding:.28rem .7rem;
    border-radius:999px; font-size:.82rem; font-weight:600; border:1px solid rgba(255,255,255,.10);}
.badge.gpu {background:rgba(61,220,132,.12); color:#5EE3A0;}
.badge.cpu {background:rgba(242,183,5,.12); color:#F2B705;}

/* Boutons */
.stButton > button {
    border-radius: 12px; font-weight: 600; border: 1px solid rgba(255,255,255,.10);
    transition: transform .05s ease, border-color .2s ease, background .2s ease;
}
.stButton > button:hover {border-color: rgba(232,84,63,.6); transform: translateY(-1px);}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg,#E8543F,#F2B705); color:#141414; border:0;
    box-shadow: 0 8px 24px rgba(232,84,63,.25);
}
.stButton > button[kind="primary"]:hover {filter: brightness(1.05);}

/* Champs de saisie */
.stTextArea textarea, .stTextInput input {
    background:#1E222E !important; color:#E7E9F0 !important;
    border:1px solid rgba(255,255,255,.10) !important; border-radius:12px !important;
}

/* Petites étiquettes de section dans la sidebar */
.side-h {font-family:'Poppins',sans-serif; font-weight:700; font-size:.95rem;
    color:#E7E9F0; margin:.2rem 0 .5rem 0;}
.note {font-size:.82rem; color:#98A0B3; line-height:1.45;}

/* Pied de page */
.footer {margin-top:2rem; padding-top:1rem; border-top:1px solid rgba(255,255,255,.08);
    color:#7F8699; font-size:.82rem; display:flex; justify-content:space-between; flex-wrap:wrap; gap:.5rem;}
.footer b {color:#B7BDD0;}
.meta {font-size:.8rem; color:#98A0B3;}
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
        # Échantillonneur rapide et de bonne qualité à faible nombre de pas.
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
# En-tête
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="bar"></div>
      <h1>Ndebele Art <span>Studio</span></h1>
      <p>Générez des œuvres inspirées de l'art mural Ndebele à partir d'une simple description.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.spinner("Chargement du modèle et des poids LoRA…"):
    pipe, device, load_err = load_pipeline()

if load_err:
    st.error(f"Impossible de charger le modèle : {load_err}")
    st.stop()

badge = ('<span class="badge gpu">● GPU actif</span>' if device == "cuda"
         else '<span class="badge cpu">● Mode CPU (génération lente)</span>')
st.markdown(badge, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Barre latérale — paramètres
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-h">⚙️ Paramètres de génération</div>', unsafe_allow_html=True)

    aspect = st.selectbox("Format", list(ASPECTS.keys()), index=0)
    lora_scale = st.slider(
        "Force du style Ndebele", 0.0, 1.5, 0.75, 0.05,
        help="0 = modèle de base, 1 = style à 100 %. Un réglage entre 0,6 et 0,9 rend souvent le mieux.",
    )
    num_steps = st.slider("Nombre d'étapes", 15, 50, 30, 1,
                          help="Plus d'étapes = plus de détails, mais plus lent.")
    guidance_scale = st.slider("Fidélité au prompt (CFG)", 1.0, 15.0, 7.5, 0.5)

    st.markdown('<div class="side-h" style="margin-top:1rem;">🎲 Reproductibilité</div>', unsafe_allow_html=True)
    use_random_seed = st.checkbox("Graine aléatoire", value=True)
    if use_random_seed:
        seed = int(torch.randint(0, 1_000_000, (1,)).item())
        st.caption(f"Graine tirée : `{seed}` (change à chaque génération)")
    else:
        seed = int(st.number_input("Graine fixe", value=42, step=1))

    auto_token = st.checkbox("Ajouter le style Ndebele automatiquement", value=True,
                             help=f"Ajoute « in {TRIGGER} art style » si absent du prompt.")

    st.divider()
    st.markdown('<div class="side-h">ℹ️ À propos</div>', unsafe_allow_html=True)
    st.markdown(
        f'<p class="note">Modèle Stable Diffusion 1.5 spécialisé par fine-tuning LoRA sur '
        f'des motifs d\'art Ndebele. Token de style : <code>{TRIGGER}</code>.</p>'
        '<p class="note">⚠️ Les images sont <b>générées par IA</b> : ce ne sont pas des œuvres '
        'd\'artisans. L\'art Ndebele porte des significations culturelles ; à utiliser avec respect.</p>',
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Zone de composition
# -----------------------------------------------------------------------------
left, right = st.columns([1.05, 1], gap="large")

with left:
    with st.container(border=True):
        st.markdown('<div class="side-h">📝 Décrivez votre scène</div>', unsafe_allow_html=True)

        st.caption("Exemples — cliquez pour remplir le champ :")
        ex_cols = st.columns(2)
        for i, ex in enumerate(EXAMPLE_PROMPTS):
            label = ex if len(ex) < 42 else ex[:39] + "…"
            ex_cols[i % 2].button(label, key=f"ex_{i}", on_click=use_example,
                                  args=(ex,), use_container_width=True)

        st.text_area("Prompt", key="prompt", height=120, label_visibility="collapsed")
        generate = st.button("✨ Générer l'image", type="primary", use_container_width=True)

with right:
    result_slot = st.container(border=True)
    with result_slot:
        st.markdown('<div class="side-h">🖼️ Résultat</div>', unsafe_allow_html=True)
        preview = st.empty()
        preview.markdown(
            '<p class="note">Votre image apparaîtra ici après la génération.</p>',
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

    st.session_state.history.insert(0, {
        "png": png, "prompt": prompt, "seed": seed,
        "meta": f"{width}×{height} · {num_steps} pas · style {lora_scale:.2f} · {elapsed:.1f}s",
    })
    st.session_state.history = st.session_state.history[:12]

    with result_slot:
        preview.empty()
        st.image(png, use_container_width=True)
        st.markdown(f'<p class="meta">{width}×{height} · {num_steps} pas · '
                    f'style {lora_scale:.2f} · graine {seed} · {elapsed:.1f}s</p>',
                    unsafe_allow_html=True)
        st.download_button("📥 Télécharger (PNG)", data=png,
                           file_name=f"ndebele_{seed}.png", mime="image/png",
                           use_container_width=True, key=f"dl_main_{seed}")

# -----------------------------------------------------------------------------
# Galerie d'historique (session)
# -----------------------------------------------------------------------------
if st.session_state.history:
    st.markdown('<div class="side-h" style="margin-top:1.6rem;">🕘 Vos générations récentes</div>',
                unsafe_allow_html=True)
    top = st.columns([1, 1, 1, 1])
    for idx, item in enumerate(st.session_state.history[:8]):
        col = top[idx % 4]
        with col:
            st.image(item["png"], use_container_width=True)
            short = item["prompt"] if len(item["prompt"]) < 60 else item["prompt"][:57] + "…"
            st.caption(short)
            st.download_button("📥", data=item["png"], file_name=f"ndebele_{item['seed']}.png",
                               mime="image/png", key=f"dl_hist_{idx}_{item['seed']}")
    if st.button("🗑️ Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

# -----------------------------------------------------------------------------
# Pied de page
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="footer">'
    '<span>Ndebele Art Studio · Projet fine-tuning Stable Diffusion</span>'
    '<span><b>Ousmane Faye</b> · <b>Rokhaya Dieng</b> · <b>Babou Gaye</b></span>'
    '</div>',
    unsafe_allow_html=True,
)
