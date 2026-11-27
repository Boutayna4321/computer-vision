import os
import sys
import gradio as gr
from PIL import Image
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from inference import load_model, predict, overlay_image, cutout_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, 'resultats')
model = load_model()


def segment(pil):
    if pil is None:
        return None, None
    mask = predict(model, pil)
    ov = (np.clip(overlay_image(pil, mask), 0, 1) * 255).astype('uint8')
    cut = (np.clip(cutout_image(pil, mask), 0, 1) * 255).astype('uint8')
    return Image.fromarray(ov), Image.fromarray(cut)


examples_dir = os.path.join(RESULT_DIR, 'examples')
os.makedirs(examples_dir, exist_ok=True)
example_files = sorted([os.path.join(examples_dir, f) for f in os.listdir(examples_dir) if f.endswith('.jpg')]) or None

demo = gr.Interface(
    fn=segment,
    inputs=gr.Image(type="pil", label="Photo (chat / chien) - ou utilisez la webcam"),
    outputs=[
        gr.Image(type="pil", label="Overlay du masque (rose)"),
        gr.Image(type="pil", label="Animal isole sur fond blanc"),
    ],
    title="U-Net - Segmentation d'animaux domestiques",
    description=("Reseau U-Net (encodeur/decodeur + connexions de saut) entraîne sur le dataset "
                 "Oxford-IIIT Pet. Il isole automatiquement la silhouette de l'animal sur n'importe "
                 "quel fond. Test IoU ~ 0.74, entraîne sur CPU."),
    examples=example_files,
    flagging_mode="never",
    cache_examples=False,
)

if __name__ == '__main__':
    demo.launch()
