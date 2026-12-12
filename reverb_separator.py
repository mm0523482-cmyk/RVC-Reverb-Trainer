import os
import subprocess
from audio_separator.separator import Separator

def extract_wet_vocal(input_audio_path, output_dir="separated_wet"):
    os.makedirs(output_dir, exist_ok=True)
    separator = Separator(
        output_dir=output_dir,
        output_format="WAV",
        sample_rate=48000,
        normalization_threshold=0.95
    )
    model_name = "vocals_mel_band_roformer.ckpt"
    separator.load_model(model_filename=model_name)
    output_files = separator.separate(input_audio_path)
    
    wet_vocal_path = None
    for f in output_files:
        full_path = os.path.join(output_dir, os.path.basename(f))
        if "vocal" in f.lower():
            wet_vocal_path = full_path
            break
            
    if not wet_vocal_path and output_files:
        wet_vocal_path = os.path.join(output_dir, os.path.basename(output_files[0]))
        
    final_clean_path = os.path.join(output_dir, "wet_vocal_48k.wav")
    subprocess.run([
        "ffmpeg", "-y", "-i", wet_vocal_path,
        "-ar", "48000", "-ac", "2", final_clean_path
    ], check=True)
    
    return final_clean_path
  
