import subprocess
import sys  # Додайте цей імпорт
from datasets import get_dataset_config_names


def download_all_languages(limit_per_lang=10):
    dataset_name = "HuggingFaceFW/finepdfs"

    print(f"Отримуємо список усіх мов з {dataset_name}...")
    try:
        all_langs = get_dataset_config_names(dataset_name)
        print(f"Знайдено мов: {len(all_langs)}")
    except Exception as e:
        print(f"Помилка: {e}")
        return

    # Використовуємо sys.executable, щоб точно запустити python з вашого .venv
    python_exe = sys.executable
    for lang in all_langs:
        print(f"\n{'=' * 50}\nЗАВАНТАЖЕННЯ МОВИ: {lang}\n{'=' * 50}")

        command = [
            python_exe, "main.py",
            "--lang", lang,
            "--format", "txt",
            "--no-ocr",
            "--per-document",
            "--max-docs", str(limit_per_lang),
            "--workers", "8",
            "--min-tokens", "1000"
        ]

        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError:
            print(f"Помилка завантаження {lang}. Пропускаємо...")
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    download_all_languages(limit_per_lang=100)