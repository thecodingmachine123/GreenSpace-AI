import streamlit as st
import numpy as np
from PIL import Image
from transformers import pipeline

MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
VEGETATION_LABELS = {"tree", "grass", "plant", "flower", "field", "palm", "bush"}

st.set_page_config(page_title="GreenSpace AI", page_icon="🌳", layout="wide")
st.title("🌳 GreenSpace AI")
st.subheader("Analiza spațiilor verzi din Ploiești cu ajutorul inteligenței artificiale")
st.write(
    "Încarcă o imagine aeriană sau din satelit a unei zone urbane. Modelul AI va identifica "
    "vegetatia vizibilă și va estima ce proporție din imagine este acoperită de aceasta."
)

@st.cache_resource(show_spinner="Se încarcă modelul AI... La prima utilizare poate dura câteva minute.")
def load_model():
    return pipeline("image-segmentation", model=MODEL_NAME)

uploaded_file = st.file_uploader("Încarcă o imagine (JPG, JPEG sau PNG)", type=["jpg", "jpeg", "png"])
location = st.text_input("Zona analizată (ex.: Centru, Nord, Vest)", placeholder="Introdu zona din Ploiești")

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Imaginea încărcată", use_container_width=True)

    if st.button("Analizează imaginea", type="primary"):
        try:
            segmenter = load_model()
            results = segmenter(image)
            width, height = image.size
            vegetation_mask = np.zeros((height, width), dtype=bool)
            detected = []

            for item in results:
                label = str(item.get("label", "")).lower().strip()
                if label in VEGETATION_LABELS:
                    mask = item["mask"].convert("L").resize((width, height), Image.Resampling.NEAREST)
                    vegetation_mask |= np.asarray(mask) > 127
                    detected.append(label)

            vegetation_pixels = int(vegetation_mask.sum())
            total_pixels = width * height
            vegetation_percent = vegetation_pixels / total_pixels * 100
            other_percent = 100 - vegetation_percent

            overlay = np.asarray(image).copy()
            green = np.zeros_like(overlay)
            green[:, :] = [30, 190, 80]
            overlay[vegetation_mask] = (
                0.55 * overlay[vegetation_mask] + 0.45 * green[vegetation_mask]
            ).astype(np.uint8)

            st.success("Analiza a fost finalizată.")
            left, right = st.columns(2)
            with left:
                st.image(overlay, caption="Vegetația identificată de AI", use_container_width=True)
            with right:
                st.metric("Vegetație estimată", f"{vegetation_percent:.1f}%")
                st.metric("Restul imaginii", f"{other_percent:.1f}%")
                st.progress(int(round(vegetation_percent)))
                st.caption("Proporții calculate din pixelii imaginii, nu din măsurători cadastrale.")

            st.markdown("### Recomandare orientativă")
            area_name = location.strip() or "Zona analizată"
            if vegetation_percent < 15:
                recommendation = (
                    f"{area_name} are o proporție redusă de vegetație în imagine. "
                    "Ar merita investigate posibilități de plantare a arborilor, amenajare de spații verzi "
                    "sau instalare de vegetație în spațiile publice disponibile."
                )
            elif vegetation_percent < 35:
                recommendation = (
                    f"{area_name} are o acoperire vegetală moderată. "
                    "Se pot căuta spații potrivite pentru completarea aliniamentelor de arbori "
                    "și extinderea zonelor verzi existente."
                )
            else:
                recommendation = (
                    f"{area_name} prezintă o acoperire vegetală relativ ridicată în imagine. "
                    "Ar fi utilă protejarea vegetației existente și menținerea spațiilor verzi."
                )
            st.write(recommendation)
            labels_text = ", ".join(sorted(set(detected))) if detected else "Nu au fost identificate clase de vegetație recunoscute."
            st.caption(f"Clase de vegetație detectate: {labels_text}")

        except Exception as exc:
            st.error("Analiza nu a putut fi efectuată. Verifică conexiunea la internet și încearcă din nou.")
            st.exception(exc)
else:
    st.info("Încarcă o imagine pentru a începe analiza.")

with st.expander("Cum funcționează și care sunt limitele?"):
    st.write(
        "Aplicația folosește un model de segmentare semantică antrenat pe setul ADE20K. "
        "Modelul atribuie etichete unor regiuni din imagine, iar aplicația însumează pixelii "
        "clasificați drept tree, grass, plant, flower, field, palm sau bush."
    )
    st.write(
        "Rezultatul este o estimare pentru imaginea încărcată. Pentru comparații corecte, "
        "folosește imagini aeriene cu rezoluție și unghi asemănătoare. Umbrele, anotimpul, "
        "calitatea imaginii și erorile modelului pot influența rezultatul. Recomandările sunt "
        "orientative și nu înlocuiesc evaluarea specialiștilor sau verificarea terenului."
    )
