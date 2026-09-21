"""One-off helper: download & cache the NLLB-200 MT model with retries,
since this sandbox's network to huggingface.co is intermittently flaky.

Downloads individual files via hf_hub_download (which resumes partial
downloads and avoids the repo-tree/chat-template metadata calls that
AutoTokenizer/AutoModel.from_pretrained issue and that were failing here),
then verifies the model loads fully offline from the local cache.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import MT_MODEL_NAME  # noqa: E402

FILES = [
    "config.json", "generation_config.json", "pytorch_model.bin",
    "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json",
]


def download_with_retries(filename: str, max_attempts: int = 10) -> bool:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    for attempt in range(1, max_attempts + 1):
        try:
            hf_hub_download(repo_id=MT_MODEL_NAME, filename=filename)
            print(f"  {filename}: OK", flush=True)
            return True
        except EntryNotFoundError:
            print(f"  {filename}: not in repo, skipping", flush=True)
            return True
        except Exception as e:
            wait = min(30, 3 * attempt)
            print(f"  {filename}: [attempt {attempt}] {type(e).__name__} -- retry in {wait}s",
                  flush=True)
            time.sleep(wait)
    print(f"  {filename}: GAVE UP after {max_attempts} attempts", flush=True)
    return False


def main():
    print(f"Downloading files for {MT_MODEL_NAME} ...", flush=True)
    ok = True
    for fn in FILES:
        ok = download_with_retries(fn) and ok

    if not ok:
        print("One or more files failed -- run again to resume.", flush=True)
        return 1

    print("Verifying offline load ...", flush=True)
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MT_MODEL_NAME)
    AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL_NAME)
    print("DONE: model verified loadable from local cache.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
