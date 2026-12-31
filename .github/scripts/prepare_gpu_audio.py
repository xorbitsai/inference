"""Stage the auxiliary models and NLTK data needed by the T4 audio tests."""

import hashlib
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

# Pin the inputs used by FunASR 1.2.7. Hugging Face serves the same weights
# as ModelScope, but lacks the punctuation dictionary and has a different
# VAD normalization file. Keep the original ModelScope versions of both.
HF = "https://huggingface.co/funasr"
MS = "https://www.modelscope.cn/models/iic"
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages"

# Each entry maps a local directory and an immutable source to its file digests.
SOURCES = (
    (
        "ct-punc",
        f"{HF}/ct-punc/resolve/6c19dbbd303e3cc2a1ae4a9075976b6521476ed3",
        {
            "config.yaml": "c5ffb25cd063ed366cb26283908dca05a08ecfef8e90bef1d498ef9ffacd7552",
            "configuration.json": "7043245e6264cea789404e498a6f55a330a18585a4690d35dfe71741e6982237",
            "model.pt": "7176cae922a872e130e6b88aef9a1153581711baf79c9124c7c95be383cd6f81",
            "tokens.json": "89951fe0669380ed33298ee048c4a2b0ebcaaf6ee8f332d85c281c41d0f38392",
        },
    ),
    (
        "ct-punc",
        f"{MS}/punc_ct-transformer_cn-en-common-vocab471067-large/resolve/75c802e0576ae6c83337c2866c73778775dd129d",
        {
            "jieba_usr_dict": "059aa2af152734d5fd011a4d69cbab171f62347074db0db5157c17b5649010f5",
        },
    ),
    (
        "fsmn-vad",
        f"{HF}/fsmn-vad/resolve/2c4818994a011a6b339a00d246b2c40ca5fcb84c",
        {
            "config.yaml": "486861ca26ddb79081663b6179cb204c6bfae71c52f04aafc48a9e9d8dde1e93",
            "configuration.json": "7bce8867e37d55c3dd8f672695ced18077a2be199ea529a5d432d5350fc0acba",
            "model.pt": "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5",
        },
    ),
    (
        "fsmn-vad",
        f"{MS}/speech_fsmn_vad_zh-cn-16k-common-pytorch/resolve/25f6f166b917e3062ab09c9f7c9fce5e3f708360",
        {
            "am.mvn": "6820fef9687708c4fc3fab2530179c8fcea6262daa25514380056cd8f6eb1754",
        },
    ),
    (
        "campplus",
        f"{HF}/campplus/resolve/4fabf087b172c8d3c2e461a824025321bfab0240",
        {
            "campplus_cn_common.bin": "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8",
            "config.yaml": "17342041bd5b22f6fd7e32f6e7a267b0bf65f018c0a721bada6547e3d28fbfc9",
            "configuration.json": "6f7acaf1e81ca121f4a3c71b6ddb66beec24350a3ef330e2c846f17829176a8f",
        },
    ),
    (
        "nltk_data/taggers",
        f"{NLTK}/taggers",
        {
            "averaged_perceptron_tagger.zip": "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9",
            "averaged_perceptron_tagger_eng.zip": "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
        },
    ),
    (
        "nltk_data/corpora",
        f"{NLTK}/corpora",
        {
            "cmudict.zip": "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6",
        },
    ),
)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, path: Path, expected: str) -> None:
    if path.is_file() and digest(path) == expected:
        return
    print(f"Fetching {path.name} from {url}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "240",
                "--retry",
                "2",
                "--retry-all-errors",
                "-o",
                str(partial),
                url,
            ],
            check=True,
        )
        if digest(partial) != expected:
            raise ValueError(f"SHA256 mismatch for {path}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def prepare(root: Path) -> None:
    for directory, base, files in SOURCES:
        target = root / directory
        target.mkdir(parents=True, exist_ok=True)
        for name, expected in files.items():
            path = target / name
            fetch(f"{base}/{name}", path, expected)
            if path.suffix == ".zip":
                with ZipFile(path) as archive:
                    archive.extractall(target)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
