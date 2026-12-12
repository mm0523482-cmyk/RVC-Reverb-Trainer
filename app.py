import os
import shutil
import subprocess
import gradio as gr
from reverb_separator import extract_wet_vocal

APPLIO_DIR = "Applio"

def setup_rvc_engine():
    """تجهيز محرك RVC v2 (Applio) الفعلي في الخلفية إذا لم يكن مثبتاً"""
    if not os.path.exists(APPLIO_DIR):
        subprocess.run(["git", "clone", "https://github.com", APPLIO_DIR], check=True)
        subprocess.run(["pip", "install", "-r", f"{APPLIO_DIR}/requirements.txt"], check=True)

def step1_extract_reverb_vocal(song_file):
    if song_file is None:
        return None, "⚠️ يرجى رفع ملف الأغنية (3 دقائق) أولاً."
    try:
        wet_path = extract_wet_vocal(song_file)
        return wet_path, "✅ تم عزل الصوت بنجاح مع الحفاظ الكامل على الصدى والفلاتر الأصلية!"
    except Exception as e:
        return None, f"❌ خطأ أثناء العزل: {str(e)}"

def step2_train_single_song(wet_vocal_path, model_name, epochs, batch_size):
    if not wet_vocal_path or not os.path.exists(wet_vocal_path):
        return "⚠️ يرجى تنفيذ الخطوة 1 (عزل الصوت بالصدى) أولاً."
    try:
        setup_rvc_engine()
        dataset_dir = os.path.join(APPLIO_DIR, "assets", "datasets", model_name)
        os.makedirs(dataset_dir, exist_ok=True)
        shutil.copy(wet_vocal_path, os.path.join(dataset_dir, "wet_vocal_48k.wav"))

        # 1. معالجة البيانات الصوتية (Preprocess) بدقة 48kHz
        subprocess.run([
            "python", f"{APPLIO_DIR}/core.py", "preprocess",
            "--model_name", model_name,
            "--dataset_path", dataset_dir,
            "--sample_rate", "48000",
            "--cpu_cores", "2"
        ], check=True)

        # 2. استخراج النغمة والصدى بدقة RMVPE
        subprocess.run([
            "python", f"{APPLIO_DIR}/core.py", "extract",
            "--model_name", model_name,
            "--f0_method", "rmvpe",
            "--sample_rate", "48000",
            "--cpu_cores", "2"
        ], check=True)

        # 3. التدريب الفعلي (200 Epoch للحفاظ على الصدى والفلاتر)
        subprocess.run([
            "python", f"{APPLIO_DIR}/core.py", "train",
            "--model_name", model_name,
            "--total_epoch", str(int(epochs)),
            "--save_every_epoch", "50",
            "--batch_size", str(int(batch_size)),
            "--sample_rate", "48000",
            "--vocoder", "HiFi-GAN"
        ], check=True)

        return f"🎉 اكتمل التدريب ({int(epochs)} Epoch)! تم حفظ النموذج '{model_name}' بنجاح."
    except Exception as e:
        return f"❌ حدث خطأ أثناء التدريب: {str(e)}"

def step3_convert_voice(source_vocal, pth_file, index_file, pitch_shift, index_rate):
    if not source_vocal or not pth_file:
        return None, "⚠️ يرجى رفع الصوت وملف النموذج (.pth)."
    try:
        setup_rvc_engine()
        out_path = "converted_with_reverb.wav"
        cmd = [
            "python", f"{APPLIO_DIR}/core.py", "infer",
            "--input_path", source_vocal,
            "--output_path", out_path,
            "--pth_path", pth_file,
            "--pitch", str(int(pitch_shift)),
            "--index_rate", str(index_rate),
            "--volume_envelope", "0.25",
            "--protect", "0.33",
            "--f0_method", "rmvpe"
        ]
        if index_file:
            cmd.extend(["--index_path", index_file])
        subprocess.run(cmd, check=True)
        return out_path, "✅ تم التحويل مع الحفاظ على الصدى والفلاتر!"
    except Exception as e:
        return None, f"❌ خطأ في التحويل: {str(e)}"

with gr.Blocks(theme=gr.themes.Soft(), title="RVC Reverb & Filter Preserving Studio") as demo:
    gr.Markdown("# 🎙️ استوديو تدريب الصوت مع الحفاظ على الصدى والفلاتر (RVC 48k)")
    
    with gr.Tab("1️⃣ عزل الصوت مع الصدى (Wet Vocal)"):
        song_in = gr.Audio(label="ارفع الأغنية (3 دقائق)", type="filepath")
        btn_sep = gr.Button("🚀 عزل الصوت مع الحفاظ على الصدى والفلاتر", variant="primary")
        wet_out = gr.Audio(label="الصوت المعزول بالصدى (جاهز للتدريب)", type="filepath")
        sep_status = gr.Textbox(label="الحالة")
        btn_sep.click(step1_extract_reverb_vocal, inputs=[song_in], outputs=[wet_out, sep_status])

    with gr.Tab("2️⃣ تدريب الأغنية الواحدة (Single-Song Training)"):
        m_name = gr.Textbox(label="اسم النموذج (بالإنجليزية)", value="My_Reverb_Voice")
        ep_slider = gr.Slider(50, 400, value=200, step=10, label="عدد الدورات (Epochs) - المثالي لـ 3 دقائق: 200")
        bs_slider = gr.Slider(2, 12, value=6, step=1, label="حجم الدفعة (Batch Size)")
        btn_train = gr.Button("🔥 بدء التدريب الفعلي (48kHz + RMVPE)", variant="primary")
        train_status = gr.Textbox(label="تقرير التدريب")
        btn_train.click(step2_train_single_song, inputs=[wet_out, m_name, ep_slider, bs_slider], outputs=[train_status])

    with gr.Tab("3️⃣ تحويل الصوت إلى فنان آخر"):
        conv_in = gr.Audio(label="الصوت المراد تحويله", type="filepath")
        pth_in = gr.File(label="ملف النموذج المدرب (.pth)")
        idx_in = gr.File(label="ملف الفهرس (.index)")
        pitch_sl = gr.Slider(-12, 12, value=0, step=1, label="طبقة الصوت (Pitch)")
        idx_sl = gr.Slider(0.0, 1.0, value=0.70, step=0.05, label="نسبة الحفاظ على الصدى والبصمة (Index Rate)")
        btn_conv = gr.Button("✨ تحويل الصوت الآن", variant="primary")
        conv_out = gr.Audio(label="النتيجة النهائية بالصدى الأصلي", type="filepath")
        conv_status = gr.Textbox(label="الحالة")
        btn_conv.click(step3_convert_voice, inputs=[conv_in, pth_in, idx_in, pitch_sl, idx_sl], outputs=[conv_out, conv_status])

demo.launch(share=True)
      
