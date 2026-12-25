# Moroccan Doors AI — Application Gradio autonome
# Lancer dans un environnement ayant accès au dossier du projet : python app.py
import os, json, time, uuid
from pathlib import Path
from datetime import datetime, timezone
import torch, gradio as gr
from PIL import Image

BASE=Path(os.environ.get("MOROCCAN_DOORS_PROJECT", "/content/drive/MyDrive/Projet5_LoRA_Portes"))
config=json.loads((BASE/"results/evaluation/configuration_finale.json").read_text(encoding="utf-8"))
MODEL_ID=config["base_model"]
LORA_PATH=Path(config["lora_weights"])
if not LORA_PATH.is_file():
    LORA_PATH=BASE/"models/lora_rank8_steps300/pytorch_lora_weights.safetensors"
assert LORA_PATH.is_file(), f"Poids LoRA manquants : {LORA_PATH}"
DEMO_DIR=BASE/"results/demo_gradio"
DEMO_DIR.mkdir(parents=True,exist_ok=True)
EXEMPLES={}
for i in range(1,6):
    nom=f"baseline_porte_{i:03d}"
    p=BASE/"results/baseline"/(nom+".json")
    a=BASE/"results/baseline"/(nom+".png")
    b=BASE/"results/lora/experiences/rank8"/f"r8_step300_scale0p5_prompt{i:03d}.png"
    assert p.is_file() and a.is_file() and b.is_file()
    EXEMPLES[i]={"params":json.loads(p.read_text(encoding="utf-8")),"avant":a,"apres":b}
PIPE=None

def exemple(numero):
    e=EXEMPLES[int(numero)]
    with Image.open(e["avant"]) as im: a=im.convert("RGB").copy()
    with Image.open(e["apres"]) as im: b=im.convert("RGB").copy()
    p=e["params"]
    return a,b,p["prompt"],f"Seed : {p['seed']} | Steps : {p['steps']} | CFG : {p['guidance_scale']} | LoRA scale : 0.5"

def charger():
    global PIPE
    if not torch.cuda.is_available():
        raise gr.Error("GPU CUDA indisponible")
    if PIPE is None:
        from diffusers import StableDiffusionPipeline
        PIPE=StableDiffusionPipeline.from_pretrained(MODEL_ID,torch_dtype=torch.float16,variant="fp16",use_safetensors=True).to("cuda")
        PIPE.vae.enable_slicing()
        PIPE.load_lora_weights(str(LORA_PATH.parent),weight_name=LORA_PATH.name,adapter_name="portes_marocaines")
    return PIPE

def generer(prompt, negative, seed, steps, cfg, scale):
    prompt=str(prompt or "").strip()
    if not prompt: raise gr.Error("Prompt vide")
    seed,steps=int(seed),int(steps)
    cfg,scale=float(cfg),float(scale)
    if not (0<=seed<2**32 and 1<=steps<=50 and 1<=cfg<=15 and 0<=scale<=1.5):
        raise gr.Error("Paramètres invalides")
    pipe=charger()
    def faire(intensite):
        pipe.set_adapters(["portes_marocaines"],adapter_weights=[intensite])
        g=torch.Generator(device="cuda").manual_seed(seed)
        start=time.perf_counter()
        with torch.inference_mode():
            im=pipe(prompt=prompt,negative_prompt=str(negative or ""),width=512,height=512,num_inference_steps=steps,guidance_scale=cfg,generator=g).images[0]
        return im,round(time.perf_counter()-start,3)
    a,ta=faire(0.0)
    b,tb=faire(scale)
    d=DEMO_DIR/(datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    d.mkdir(parents=True,exist_ok=False)
    a.save(d/"sans_lora.png")
    b.save(d/"avec_lora.png")
    (d/"parametres.json").write_text(json.dumps({"prompt":prompt,"negative_prompt":negative,"seed":seed,"steps":steps,"cfg":cfg,"lora_scale":scale,"rank":8,"training_steps":300,"temps_sans_lora_s":ta,"temps_avec_lora_s":tb},indent=2,ensure_ascii=False),encoding="utf-8")
    return a,b,f"Sans LoRA : {ta:.2f}s | Avec LoRA : {tb:.2f}s | Sauvegardé : `{d}`"

with gr.Blocks() as demo:
    gr.Markdown("# Moroccan Doors AI\n### Stable Diffusion 1.5 + LoRA")
    gr.Markdown("**GPU :** "+("disponible" if torch.cuda.is_available() else "indisponible — galerie seule"))
    with gr.Tab("Galerie"):
        choix=gr.Dropdown(choices=[(f"Exemple {i}",i) for i in range(1,6)],value=1,label="Exemple")
        with gr.Row():
            a=gr.Image(label="Sans LoRA",interactive=False)
            b=gr.Image(label="Avec LoRA",interactive=False)
        p=gr.Textbox(label="Prompt",interactive=False)
        inf=gr.Markdown()
        demo.load(exemple,inputs=choix,outputs=[a,b,p,inf])
        choix.change(exemple,inputs=choix,outputs=[a,b,p,inf])
    with gr.Tab("Génération"):
        prompt=gr.Textbox(label="Prompt",lines=3,value="A photorealistic traditional Moroccan cedar wood door, intricate hand-carved geometric ornaments, blue zellige tiles, warm daylight")
        negative=gr.Textbox(label="Negative prompt",value="blurry, distorted, cartoon, watermark, text")
        with gr.Row():
            seed=gr.Number(label="Seed",value=42,precision=0)
            steps=gr.Slider(10,50,value=30,step=5,label="Steps")
        with gr.Row():
            cfg=gr.Slider(1,15,value=7.5,step=0.5,label="CFG")
            scale=gr.Slider(0,1.5,value=0.5,step=0.05,label="LoRA scale")
        btn=gr.Button("Générer et comparer",variant="primary",interactive=torch.cuda.is_available())
        with gr.Row():
            av=gr.Image(label="Sans LoRA",interactive=False)
            ap=gr.Image(label="Avec LoRA",interactive=False)
        info=gr.Markdown()
        btn.click(generer,inputs=[prompt,negative,seed,steps,cfg,scale],outputs=[av,ap,info],concurrency_limit=1)
    with gr.Tab("À propos"):
        gr.Markdown("Dataset : 20 images, 15 Train / 5 Test. LoRA rang 8, 300 étapes, scale 0.5. Évaluation visuelle assistée 3.90/5 vs baseline 3.65/5 ; baseline meilleur CLIPScore.")
if __name__=="__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE","false").lower()=="true",show_error=True,theme=gr.themes.Soft())
