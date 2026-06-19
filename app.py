import streamlit as st
import tempfile
import os
from PIL import Image
import mlx.core as mx
from concurrent.futures import ThreadPoolExecutor

MODEL_PATH = "mlx-community/Qwen2-VL-2B-Instruct-bf16"
ADAPTER_PATH = "checkpoints/qwen2vl_coco_lora"

st.set_page_config(page_title="🔬 Scientific Image Description Demo", layout="wide")


@st.cache_resource
def get_executor():
    """Cached so Streamlit reruns always get the same thread — GPU stream stays alive."""
    ex = ThreadPoolExecutor(max_workers=1)
    ex.submit(lambda: mx.set_default_device(mx.gpu)).result()
    return ex


def _load_in_worker(use_adapter):
    mx.set_default_device(mx.gpu)
    from mlx_vlm.utils import load

    path = ADAPTER_PATH if use_adapter else None
    if path and not os.path.exists(path):
        return None, None, f"Adapter not found at {path}."
    try:
        model, processor = load(MODEL_PATH, adapter_path=path)
        mx.eval(model.parameters())
        return model, processor, None
    except Exception as e:
        return None, None, str(e)


@st.cache_resource
def load_model_resource(use_adapter=True):
    return get_executor().submit(_load_in_worker, use_adapter).result()


def _generate_in_worker(model, processor, temp_path, rep_penalty, temp):
    mx.set_default_device(mx.gpu)
    from mlx_vlm.generate import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    prompt_text = (
        "Decision Task: Analyze the image quality and content.\n"
        "Instruction: If the image is blurry, out of focus, or corrupted, output 'unanswerable'. "
        "If the image is clear, provide a scientific report of what you see.\n\n"
        "Image Content Analysis: "
    )

    config = model.config.__dict__
    try:
        formatted_prompt = apply_chat_template(processor, config, prompt_text, num_images=1)
    except Exception:
        formatted_prompt = prompt_text

    mx.synchronize()
    mx.clear_cache()
    mx.eval(model.parameters())

    output = generate(
        model=model,
        processor=processor,
        prompt=formatted_prompt,
        image=temp_path,
        max_tokens=256,
        verbose=False,
        repetition_penalty=rep_penalty,
        temperature=temp,
    )
    return getattr(output, "text", str(output)).strip()


# --- UI ---

st.title("🔬 Scientific Image Description Demo")
st.markdown("Upload an image and have the model generate a description. Toggle between the base conversational model and the COCO-fine-tuned model.")

col_settings_1, col_settings_2, col_settings_3 = st.columns([1, 1, 1])
with col_settings_1:
    use_ft = st.toggle("Use Fine-tuned Model", value=True)
with col_settings_2:
    rep_penalty = st.slider("Repetition Penalty", min_value=1.0, max_value=2.0, value=1.0, step=0.05,
                            help="Increase if text loops.")
with col_settings_3:
    temp = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1,
                     help="Lower is more deterministic. Set to 0.0 to strictly enforce 'unanswerable' instructions.")

uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    display_col, result_col = st.columns([1, 1])

    img = Image.open(uploaded_file)
    with display_col:
        st.image(img, caption="Uploaded Image", use_container_width=True)

    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, "temp_img.jpg")
    img.convert("RGB").save(temp_path)

    with result_col:
        if st.button("Generate Description", type="primary"):
            with st.spinner("Preparing model..."):
                model, processor, error = load_model_resource(use_ft)

                if error:
                    st.error(error)
                    if "Adapter not found" in error:
                        st.info("Please run training first or uncheck 'Use Fine-tuned Model'.")
                    st.stop()

            with st.spinner("Generating description..."):
                try:
                    caption = get_executor().submit(
                        _generate_in_worker, model, processor, temp_path, rep_penalty, temp
                    ).result()

                    lower_cap = caption.lower()
                    fuzzy_keywords = [
                        "blurry", "unclear", "out of focus", "low quality", "too dark",
                        "corrupted", "cannot see", "hard to distinguish", "difficult to identify",
                        "limited visibility", "obscured", "pixelated"
                    ]
                    if any(kw in lower_cap for kw in fuzzy_keywords) and len(caption.split()) > 1:
                        caption = "unanswerable"

                    st.session_state.last_caption = caption
                except Exception as e:
                    st.error(f"Error during generation: {e}")

        if "last_caption" in st.session_state:
            st.divider()
            st.subheader("Generated Description")
            if "unanswerable" in st.session_state.last_caption.lower():
                st.warning(f"⚠️ **{st.session_state.last_caption}**")
            else:
                st.write(st.session_state.last_caption)
