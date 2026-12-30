# Kararlar ve Oturum Özeti — 01-peft_study_starter

## [2026-12-30] Çalışma Alanı ve Repo Hijyeni
- **Karar:** `FineTuning` ve `Lora-Dora` not defterleri tek çatıya toplanacak; `git symbolic-ref HEAD refs/heads/main` sonrası `src/run_experiment.py` değişikliği takip edilecek, izlenmeyen `AGENTS.md` ve `paper/*.docx` taslakları ayrı tutulacak.
- **Çıktı / Dosya:** `src/run_experiment.py`, `DECISIONS.md`
- **Sonraki Adım:** İzlenmeyen taslakların `.gitignore` veya ayrı taslak klasörü kararını netleştirip ilk temiz commit'i almak.

## [2026-11-26] PEFT Deney Hattı (Seed42)
- **Karar:** Zero-Shot, QLoRA, LoRA, DoRA ve Full Fine-Tuning karşılaştırması `Qwen/Qwen2.5-7B-Instruct` ve `meta-llama/Llama-3.1-8B-Instruct` üzerinde (ESGBERT ve FOLIO) yürütülecek.
- **Çıktı / Dosya:** `PEFT_Phase1_Seed42_Runner.ipynb` (Colab Pro A100 Yüksek RAM koşusu)
- **Sonraki Adım:** Tamamlanan seed42 metriklerini tablo haline getirip makale taslağıyla eşleştirmek.