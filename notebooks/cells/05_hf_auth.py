# --- 1c. Hugging Face authentication (optional) -------------------------------
# The LTX repos used here are public and ungated, so anonymous access works; a token only
# speeds up the multi-GB downloads. On Kaggle prefer Add-ons -> Secrets -> HF_TOKEN.
import os
from huggingface_hub import login

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
if HF_TOKEN:
    try:
        login(token=HF_TOKEN, add_to_git_credential=False)
        print("Hugging Face: logged in")
    except Exception as e:  # noqa: BLE001
        print(f"Hugging Face login skipped ({e}); continuing anonymously")
else:
    print("Hugging Face: no HF_TOKEN -> anonymous access (fine, just slower)")
