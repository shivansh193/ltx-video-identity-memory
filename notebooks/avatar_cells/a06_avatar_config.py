# --- Avatar knobs (extends the memory-study config above) ---------------------------------------------------------
# RUN_PARTS can be injected before this cell (scripts/kaggle_run.py does that): any of {"clips", "chains", "facemem", "gated", "naive", "idents", "adapt", "long", "adaptfr"}.
AV_RUN = set(globals().get("RUN_PARTS", {"clips", "chains", "facemem", "gated", "naive", "idents", "adapt", "long", "adaptfr"} if SMOKE_TEST else {"clips", "chains"}))
AV_IMAGES = ["portrait", "cat"]       # real avatar-like stills (skimage's astronaut portrait, chelsea the cat), loaded in a08
AV_SEEDS = [42, 123]
AV_CLIP_SECONDS = 3.0
AV_THRESH = 0.05                      # change-mask threshold on the (quantile over time of the) colour difference, 0-1
AV_CHAIN_IMAGES = ["portrait", "cat"]
AV_CHAIN_SEGMENTS, AV_CHAIN_SEG_SECONDS = 4, 3.0
AV_MOTION_FLOOR = 0.7
# Face + memory part ("facemem"): one identity (the portrait), 4 seeds as 4 units, 2 chains from different seed offsets. NOT independent people.
AV_FACE_IMAGE, AV_FACE_SEEDS, AV_FACE_CHAIN_OFFSETS = "portrait", [42, 123, 7, 2024], [0, 100]
# Tracked + gated chains (part "gated"): best-of-AV_GATE_N per segment, 3 chain units (seed offsets) -- same identity again, so not 3 people.
AV_GATE_N, AV_GATED_OFFSETS = 3, [0, 100, 200]

# New identities (part "idents"): people the method was NOT developed on. Public-domain NASA portraits stored in assets/identities/ (see ATTRIBUTION.md).
# Each runs the same four chains (naive, base, fixed, gated_tracked) at AV_IDENT_OFFSETS; pre-registered D1 / D2 judge them. The notebook fetches the image
# from the public repo (internet on Kaggle), falling back to Wikimedia Commons.
AV_IDENT_NAMES, AV_IDENT_OFFSETS = ["cockrell", "jemison"], [0, 100, 200]
AV_IDENT_CROP_TOP = {"cockrell": 0.0, "jemison": 0.12}
AV_IDENT_URLS = {
    "cockrell": ["https://raw.githubusercontent.com/shivansh193/ltx-video-identity-memory/main/assets/identities/cockrell.jpg",
                 "https://commons.wikimedia.org/wiki/Special:FilePath/Kenneth_Cockrell_-_Official_portrait_of_astronaut_candidate.jpg?width=960"],
    "jemison": ["https://raw.githubusercontent.com/shivansh193/ltx-video-identity-memory/main/assets/identities/jemison.jpg",
                "https://commons.wikimedia.org/wiki/Special:FilePath/Mae_Jemison_-_Official_portrait_of_1987_astronaut_candidate.jpg?width=960"],
}

# Adaptive memory / restart baseline / long chains (parts "adapt" and "long"): three identities (the original portrait and the two replication people),
# 3 chains each for "adapt"; one 24 s chain each for "long".
AV_ADAPT_IDENTS, AV_ADAPT_OFFSETS = ["portrait", "cockrell", "jemison"], [0, 100, 200]
AV_LONG_SEGMENTS, AV_LONG_OFFSET = 8, 0

# The prompt MUST describe what is in the image. Run 1 used prompts that described a different scene than frame 0 (a woman in front of
# a flag for a toy astronaut on the moon); the model rebuilt the whole picture to match the text, the change mask covered the frame,
# and there was nothing left to pin. Describe the still, ask for small motion of the subject only, and ask for a still camera.
AV_PROMPTS = {
    "portrait": "A studio portrait of a woman astronaut in an orange NASA flight suit, a US flag on the left and a space shuttle model "
                "behind her. She smiles gently, blinks, and turns her head very slightly. Static camera, the studio background, the "
                "flag and the shuttle model stay perfectly still, photorealistic",
    "cat": "A close-up of a tabby cat's face with green eyes. The cat blinks slowly and its whiskers and ears twitch slightly. "
           "Static camera, the blurred background stays perfectly still, photorealistic",
    "cockrell": "A studio portrait of a man in a blue NASA flight suit with short light brown hair, an American flag behind him on the left. He "
                "smiles faintly, blinks, and turns his head very slightly. Static camera, the studio background and the flag stay perfectly still, photorealistic",
    "jemison": "A studio portrait of a smiling woman with short dark hair in a blue flight suit, an American flag behind her on the left. She smiles, "
               "blinks, and turns her head very slightly. Static camera, the studio background and the flag stay perfectly still, photorealistic",
    "idA": "A studio portrait of a person, small head motion, static camera, the background stays perfectly still",
    "idB": "A studio portrait of a person, small head motion, static camera, the background stays perfectly still",
    "scene": "A small toy scene, one object moves slightly, static camera, the background stays perfectly still",
}
AV_CROP_TOP = {"portrait": 0.0, "cat": 0.5, "scene": 0.5}      # 0 = keep the top of the picture (the head), 0.5 = centre

if QUICK:
    AV_CHAIN_SEGMENTS = 3
if SMOKE_TEST:
    AV_IMAGES, AV_SEEDS, AV_CLIP_SECONDS = ["portrait", "cat", "scene"], [42], 2.0
    AV_CHAIN_IMAGES, AV_CHAIN_SEGMENTS, AV_CHAIN_SEG_SECONDS = ["portrait", "cat"], 2, 2.0
    AV_FACE_IMAGE, AV_FACE_SEEDS = "portrait", [42, 123, 7]
    AV_GATE_N = 2
    AV_IDENT_NAMES, AV_IDENT_OFFSETS = ["idA", "idB"], [0, 100]
    AV_ADAPT_IDENTS, AV_ADAPT_OFFSETS, AV_LONG_SEGMENTS = ["portrait", "idA"], [0, 100], 3

SEC_PER_CLIP, SEC_PER_PIN, SEC_PER_CHAIN_SEG = 25, 40, 28        # estimates for a T4; never timed
print("parts:", sorted(AV_RUN), "| images:", AV_IMAGES, "| seeds:", AV_SEEDS, "| chain images:", AV_CHAIN_IMAGES)
