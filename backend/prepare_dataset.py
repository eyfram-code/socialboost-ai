
import json
from pathlib import Path

SOURCE = Path("dataset/examples.jsonl")
DESTINATION = Path("dataset/training.jsonl")

def prepare_dataset():
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {SOURCE}"
        )

    examples = []

    with SOURCE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            item = json.loads(line)

            required = ["instruction", "input", "output"]

            for field in required:
                if not isinstance(item.get(field), str) or not item[field].strip():
                    raise ValueError(
                        f"Champ {field} manquant à la ligne {line_number}"
                    )

            examples.append({
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Tu es SocialBoost Brain, "
                            "un assistant spécialisé en marketing "
                            "et création de contenu."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            item["instruction"] + "\n"
                            + item["input"]
                        )
                    },
                    {
                        "role": "assistant",
                        "content": item["output"]
                    }
                ]
            })

    DESTINATION.parent.mkdir(parents=True, exist_ok=True)

    with DESTINATION.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(
                json.dumps(example, ensure_ascii=False) + "\n"
            )

    print(f"SocialBoost Brain : {len(examples)} exemples préparés.")
    print(f"Fichier créé : {DESTINATION}")

if __name__ == "__main__":
    prepare_dataset()
